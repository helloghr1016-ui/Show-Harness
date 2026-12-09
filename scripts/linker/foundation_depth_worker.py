#!/usr/bin/env python3
"""Private JSON/NPZ worker. Run in Luban's environment, never import Show-Harness core."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.util
import json
import os
import signal
import sys
import traceback
from pathlib import Path


def send(value):
    print(json.dumps(value, allow_nan=False), flush=True)


def infer_pair(module, model, args, left, right):
    import numpy as np

    if (
        left.shape != right.shape
        or left.ndim != 3
        or left.shape[2] != 3
        or left.dtype != np.uint8
        or right.dtype != np.uint8
    ):
        raise ValueError("FoundationStereo requires equal-sized RGB uint8 images")
    # Luban returns disparity in the supplied image's pixels (not padded/model pixels).
    # Input is already rectified and scaled with the corresponding intrinsic matrix.
    dl, shape_l = module.run_stereo_pytorch(model, args, left, right, max_edge=0)
    # Swapping eyes alone produces negative disparity, outside the model's convention.
    # Mirror both exchanged images to obtain positive disparity, then restore right pixels/sign.
    mirrored, shape_r = module.run_stereo_pytorch(
        model, args, np.ascontiguousarray(right[:, ::-1]), np.ascontiguousarray(left[:, ::-1]), max_edge=0
    )
    if tuple(shape_l) != left.shape[:2] or tuple(shape_r) != left.shape[:2]:
        raise ValueError("FoundationStereo returned an unexpected pixel coordinate system")
    dl, mirrored = np.asarray(dl, np.float32), np.asarray(mirrored, np.float32)
    if dl.shape != left.shape[:2] or mirrored.shape != left.shape[:2]:
        raise ValueError("FoundationStereo returned an unexpected disparity shape")
    return dl, np.ascontiguousarray(-mirrored[:, ::-1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("module", "source", "checkpoint", "workspace"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--iters", type=int, default=16)
    parser.add_argument("--parent-pid", type=int, required=True)
    args = parser.parse_args()
    root = Path(args.workspace)
    try:
        # The controller previously encountered native crashes. Do not leave its
        # CUDA worker alive if the parent exits without running normal cleanup.
        if sys.platform == "linux":
            import ctypes

            libc = ctypes.CDLL(None, use_errno=True)
            if libc.prctl(1, signal.SIGTERM, 0, 0, 0) != 0:  # PR_SET_PDEATHSIG
                raise OSError(ctypes.get_errno(), "Cannot bind stereo worker lifetime to parent")
        if os.getppid() != args.parent_pid:
            raise RuntimeError("Stereo worker parent has exited")
        with contextlib.redirect_stdout(sys.stderr):
            import numpy as np

            spec = importlib.util.spec_from_file_location("luban_stereo_depth", args.module)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            model, model_args = module.load_stereo_pytorch(
                args.checkpoint, args.source, valid_iters=args.iters, hiera=False
            )
        send(
            {
                "ready": True,
                "protocol": 1,
                "info": {
                    "backend": "foundation_stereo",
                    "valid_iters": args.iters,
                    "module_sha256": hashlib.sha256(Path(args.module).read_bytes()).hexdigest(),
                    "source": args.source,
                    "checkpoint": args.checkpoint,
                    "disparity_coordinates": "rectified_input_pixels",
                    "right_eye": "mirrored_swapped_pair",
                },
            }
        )
        for line in sys.stdin:
            request = json.loads(line)
            with contextlib.redirect_stdout(sys.stderr):
                with np.load(root / "input.npz", allow_pickle=False) as data:
                    dl, dr = infer_pair(module, model, model_args, data["left"], data["right"])
                np.savez(root / "output.npz", left=dl, right=dr)
            send({"sequence": request["sequence"]})
    except Exception as exc:
        traceback.print_exc(file=sys.stderr)
        send({"error": f"{type(exc).__name__}: {exc}"})
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
