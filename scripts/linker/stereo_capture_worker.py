#!/usr/bin/env python3
"""Receive raw stereo in a separate ROS process and publish bounded shared slots."""

from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import threading
import time
import traceback
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from core.linker.stereo_source import RosStereoSource
from core.linker.stereo_transport import StereoSlot


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--parent-pid", type=int, required=True)
    args = parser.parse_args()
    stop = threading.Event()
    source = None
    slots = {}
    try:
        if sys.platform == "linux":
            import ctypes

            libc = ctypes.CDLL(None, use_errno=True)
            if libc.prctl(1, signal.SIGTERM, 0, 0, 0) != 0:
                raise OSError(ctypes.get_errno(), "Cannot bind receiver lifetime to parent")
        signal.signal(signal.SIGTERM, lambda *_: stop.set())
        signal.signal(signal.SIGINT, lambda *_: stop.set())
        if os.getppid() != args.parent_pid:
            raise RuntimeError("Stereo receiver parent has exited")
        cfg = json.loads((args.workspace / "config.json").read_text())
        routing = cfg.pop("routing")
        period = 1 / float(cfg.pop("receiver_hz"))
        source = RosStereoSource(SimpleNamespace(**cfg), routing)
        for view, route in routing.items():
            slots[view] = StereoSlot(args.workspace / f"{view}.bin", tuple(route["sensor_size_wh"]))
        source.connect()
        print(json.dumps({"ready": True, "protocol": 1}), flush=True)
        previous, next_due, last_error = {}, {}, {}
        while not stop.is_set():
            for view, slot in slots.items():
                if time.monotonic() < next_due.get(view, 0):
                    continue
                try:
                    pair, _ = source.peek(view, previous.get(view))
                    if pair is not None and slot.write(pair):
                        previous[view] = max(pair["metadata"]["source_stamp_ns"])
                        next_due[view] = time.monotonic() + period
                except (ValueError, RuntimeError) as exc:
                    if last_error.get(view) != str(exc):
                        print(f"{view}: {exc}", file=sys.stderr, flush=True)
                        last_error[view] = str(exc)
                    next_due[view] = time.monotonic() + period
            stop.wait(0.01)
    except Exception as exc:
        traceback.print_exc(file=sys.stderr)
        print(json.dumps({"error": f"{type(exc).__name__}: {exc}"}), flush=True)
        return 1
    finally:
        if source is not None:
            source.close()
        for slot in slots.values():
            slot.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
