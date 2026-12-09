"""Isolated raw stereo reception; the robot process never subscribes to raw images."""

from __future__ import annotations

import collections
import importlib.util
import json
import os
import selectors
import struct
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

from core.linker.stereo_transport import StereoSlot


def image_stamp_ns(raw) -> int | None:
    """Header stamp from a serialized ``sensor_msgs/Image`` without deserializing.

    ``raw=True`` subscriptions deliver the CDR stream including its 4-byte
    encapsulation header. Only the header stamp is needed while pairing; the
    full message is built later for the few frames a capture actually uses.
    """
    if not isinstance(raw, (bytes, bytearray)) or len(raw) < 12:
        return None
    offset, endian = 0, "<"
    if raw[0] == 0 and raw[2:4] == b"\x00\x00":
        if raw[1] in (1, 3):  # CDR_LE / PL_CDR_LE
            offset = 4
        elif raw[1] == 0:  # CDR_BE
            offset, endian = 4, ">"
        else:
            return None
    sec, nsec = struct.unpack_from(endian + "iI", raw, offset)
    stamp = sec * 1_000_000_000 + nsec
    return stamp or None


def frame_message(value):
    """Deserialize raw CDR bytes once, for a frame that will actually be used."""
    if isinstance(value, (bytes, bytearray)):
        from rclpy.serialization import deserialize_message
        from sensor_msgs.msg import Image

        return deserialize_message(bytes(value), Image)
    return value


def decode_rgb(message):
    """Respect ROS image row padding; refuse unsupported encodings."""
    channels = {"rgb8": 3, "bgr8": 3, "mono8": 1}.get(message.encoding.lower())
    if channels is None:
        raise ValueError(f"Unsupported stereo encoding {message.encoding}")
    h, w, stride = int(message.height), int(message.width), int(message.step)
    if h <= 0 or w <= 0 or stride < w * channels or len(message.data) != stride * h:
        raise ValueError("Invalid stereo image dimensions or row stride")
    pixels = np.frombuffer(message.data, np.uint8).reshape(h, stride)[:, : w * channels]
    pixels = pixels.reshape(h, w, channels)
    if channels == 1:
        pixels = np.repeat(pixels, 3, axis=2)
    elif message.encoding.lower() == "bgr8":
        pixels = pixels[:, :, ::-1]
    return np.ascontiguousarray(pixels)


def image_transport_profile() -> Path | None:
    """The project's raw-image Fast DDS profile, when the installed package ships it."""
    try:
        spec = importlib.util.find_spec("linker_lerobot")
    except (ImportError, ValueError):
        return None
    if spec is None or not spec.origin:
        return None
    package = Path(spec.origin).resolve().parent
    # 5184x1600 stereo frames are ~12 MB per eye. The 32 MiB camera profile is
    # sized for them; the 4 MiB generic image profile cannot hold one frame's
    # fragments and loses the head pair under load.
    for profile in (
        package / "cameras" / "decxin_udp.xml",
        package / "ros2" / "udp_images.xml",
    ):
        if profile.is_file():
            return profile
    return None


def receiver_environment() -> dict[str, str]:
    """Environment for the isolated stereo receiver process.

    Raw stereo frames are ~12 MB each. On this workstation the system Fast DDS
    participant cannot open its shared-memory ports, so it falls back to UDP
    with default socket buffers; whole frames are dropped and the front pair
    ages past ``max_age_s`` mid-run even though the camera keeps publishing at
    30 Hz. The project ships a UDPv4 profile with 4 MiB socket buffers for
    exactly this stream, so the receiver requests it unless the operator has
    already configured a DDS profile of their own.
    """
    environment = dict(os.environ)
    environment.update(
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        RCUTILS_LOGGING_USE_STDOUT="0",
    )
    if any(
        environment.get(key)
        for key in (
            "FASTRTPS_DEFAULT_PROFILES_FILE",
            "FASTDDS_DEFAULT_PROFILES_FILE",
            "FASTDDS_BUILTIN_TRANSPORTS",
        )
    ):
        return environment
    profile = image_transport_profile()
    if profile is not None:
        environment["FASTRTPS_DEFAULT_PROFILES_FILE"] = str(profile)
        environment["FASTDDS_DEFAULT_PROFILES_FILE"] = str(profile)
    return environment


def pair_rejection(samples, *, now, max_age_s, max_skew_s, previous_stamp=None):
    if any(sample is None for sample in samples):
        return "waiting for both stereo eyes"
    stamps = [sample.source_stamp_ns for sample in samples]
    if any(stamp is None or stamp <= 0 for stamp in stamps):
        return "stereo source header timestamps are missing"
    if any(not 0 <= now - sample.recv_monotonic <= max_age_s for sample in samples):
        return "stereo frames are stale"
    if abs(stamps[0] - stamps[1]) > max_skew_s * 1e9:
        return "stereo eyes are not synchronized"
    if previous_stamp is not None and min(stamps) <= previous_stamp:
        return "stereo frame pair has already been used or timestamps moved backwards"
    return None


class _EyeFrame(NamedTuple):
    value: Any
    source_stamp_ns: int | None
    recv_monotonic: float

    def metadata(self, source: str) -> dict:
        """The diagnostics recorder expects the LatestCache.Sample shape."""
        return {
            "sample_id": f"{source}:stereo",
            "source": source,
            "seq": 0,
            "source_stamp_ns": self.source_stamp_ns,
            "receive_time_ns": None,
            "receive_monotonic_ns": int(self.recv_monotonic * 1e9),
            "clock_domain": (
                "ros_header_unverified" if self.source_stamp_ns is not None else "unavailable"
            ),
        }


class StereoEyeCache:
    """Latest sample plus a short history, so pairing survives a dropped eye frame.

    Both eyes publish the same capture stamp back-to-back, but each eye's frames
    are delivered independently. A latest-only cache then often holds two
    different captures and reports "waiting for a synchronized stereo pair" even
    though a synchronized pair arrived a frame earlier.
    """

    def __init__(self, name: str = "", history: int = 4) -> None:
        self.name = name
        self._lock = threading.Lock()
        self._samples: collections.deque[_EyeFrame] = collections.deque(maxlen=max(1, history))

    def put(self, value, stamp_ns=None, *, received_ns=None, received_monotonic=None):
        sample = _EyeFrame(
            value,
            stamp_ns,
            time.monotonic() if received_monotonic is None else received_monotonic,
        )
        with self._lock:
            self._samples.append(sample)
        return sample

    def get(self) -> _EyeFrame | None:
        with self._lock:
            return self._samples[-1] if self._samples else None

    def recent(self) -> list[_EyeFrame]:
        with self._lock:
            return list(self._samples)


def synchronized_pair(caches, *, max_age_s, max_skew_s, previous_stamp=None):
    """Newest frame pair present in both eye histories, or the reason it is unusable."""
    if all(hasattr(cache, "recent") for cache in caches):
        rights = {
            sample.source_stamp_ns: sample
            for sample in caches[1].recent()
            if sample.source_stamp_ns is not None
        }
        for sample in reversed(caches[0].recent()):
            other = rights.get(sample.source_stamp_ns)
            if other is None:
                continue
            # This is the newest stamp both eyes hold. Older common stamps only
            # get staler and can never pass ``previous_stamp`` when it fails.
            reason = pair_rejection(
                [sample, other],
                now=time.monotonic(),
                max_age_s=max_age_s,
                max_skew_s=max_skew_s,
                previous_stamp=previous_stamp,
            )
            return (None if reason else [sample, other]), reason
    samples = [cache.get() for cache in caches]
    reason = pair_rejection(
        samples,
        now=time.monotonic(),
        max_age_s=max_age_s,
        max_skew_s=max_skew_s,
        previous_stamp=previous_stamp,
    )
    return (None if reason else samples), reason


class RosStereoSource:
    """Raw ROS reader used only inside the isolated receiver process."""

    def __init__(self, config, routing):
        self.config, self.routing = config, routing
        self.context = None
        self.caches = {}
        self.previous = {}

    def connect(self):
        from linker_lerobot.ros2.context import Ros2Context
        from sensor_msgs.msg import Image

        self.context = Ros2Context.acquire(
            node_name="showharness_stereo_receiver", executor_threads=2, install_signal_handlers=False
        )
        try:
            for view, route in self.routing.items():
                self.caches[view] = []
                for eye in ("left", "right"):
                    topic = f"/{route['source']}/{eye}_color/image_raw"
                    cache = StereoEyeCache(topic)
                    self.caches[view].append(
                        self.context.subscribe(
                            Image, topic, cache,
                            # The decxin driver publishes these raw topics with
                            # rclcpp::QoS(10).reliable(); a best-effort reader
                            # loses a whole 12 MB frame on one dropped fragment.
                            qos=self.context.image_qos(topic, "reliable", depth=1),
                            # Keep the serialized bytes in the cache; 6 full-rate
                            # streams must not build a Python Image per frame.
                            raw=True,
                            stamp_from_raw=image_stamp_ns,
                        )
                    )
        except BaseException:
            self.close()
            raise

    def close(self):
        if self.context is not None:
            for pair in self.caches.values():
                for cache in pair:
                    self.context.unsubscribe(cache)
            self.context.release()
            self.context = None
        self.caches.clear()

    def _decode_pair(self, view, samples):
        images = tuple(decode_rgb(frame_message(sample.value)) for sample in samples)
        if any(time.monotonic() - s.recv_monotonic > self.config.max_age_s for s in samples):
            raise ValueError("stereo frames expired during decoding")
        stamps = [s.source_stamp_ns for s in samples]
        return {
            "images": images,
            "metadata": {
                "source_stamp_ns": stamps,
                "received_monotonic_s": [s.recv_monotonic for s in samples],
                "skew_s": abs(stamps[0] - stamps[1]) / 1e9,
                "age_at_capture_s": [time.monotonic() - s.recv_monotonic for s in samples],
                "sources": [cache.name for cache in self.caches[view]],
                "eyes": ["left", "right"],
                "source_rotation_degrees": 0,
            },
        }

    def peek(self, view, previous_stamp=None):
        """Read a preview pair without waiting or consuming a controller capture."""
        caches = self.caches.get(view)
        if caches is None:
            return None, "stereo source disconnected"
        samples, reason = synchronized_pair(
            caches,
            max_age_s=self.config.max_age_s,
            max_skew_s=self.config.max_pair_skew_s,
            previous_stamp=previous_stamp,
        )
        if reason:
            return None, reason
        try:
            return self._decode_pair(view, samples), None
        except ValueError as exc:
            return None, str(exc)

    def capture(self, views=None):
        caches_by_view = self.caches
        if views is not None:
            views = tuple(views)
            missing = [view for view in views if view not in self.caches]
            if missing:
                raise ValueError(f"unknown stereo views: {missing}")
            caches_by_view = {view: self.caches[view] for view in views}
        deadline = time.monotonic() + self.config.capture_timeout_s
        accepted, errors = {}, {}
        while time.monotonic() < deadline:
            for view, caches in caches_by_view.items():
                samples, reason = synchronized_pair(
                    caches,
                    max_age_s=self.config.max_age_s,
                    max_skew_s=self.config.max_pair_skew_s,
                    previous_stamp=self.previous.get(view),
                )
                if reason:
                    errors[view] = reason
                    continue
                accepted[view] = samples
                errors.pop(view, None)
            if len(accepted) == len(caches_by_view):
                break
            time.sleep(0.01)
        pairs = {}
        for view, samples in accepted.items():
            reason = pair_rejection(
                samples,
                now=time.monotonic(),
                max_age_s=self.config.max_age_s,
                max_skew_s=self.config.max_pair_skew_s,
            )
            if reason:
                errors[view] = reason
                continue
            try:
                pair = self._decode_pair(view, samples)
            except ValueError as exc:
                errors[view] = str(exc)
                continue
            self.previous[view] = max(pair["metadata"]["source_stamp_ns"])
            errors.pop(view, None)
            pairs[view] = pair
        return pairs, errors


def _log_tail(log, limit: int = 2000) -> str:
    """Last bytes of one receiver log, for a startup failure report."""
    if log is None:
        return ""
    try:
        log.seek(0, os.SEEK_END)
        log.seek(max(0, log.tell() - limit))
        return log.read().decode("utf-8", errors="replace")
    except (OSError, ValueError):
        return ""


class StereoSource:
    """Parent-side stereo reader: fixed memory slots, bounded waits, no ROS imports.

    The front view gets its own receiver process. It carries the largest frames
    and every control decision depends on it, while the wrist views only add
    context. One shared receiver deserialized all six full-resolution streams on
    a single rclpy spin thread and starved the head pair under load; each process
    now owns its subscriptions and lockstep-free spin thread.
    """

    def __init__(self, config: Any, routing: dict) -> None:
        self.config, self.routing = config, routing
        # Front (or only) receiver, kept as an attribute for the public contract.
        self.process = self.workspace = self.log = None
        self.processes: dict[str, subprocess.Popen] = {}
        self.workspaces: dict[str, tempfile.TemporaryDirectory] = {}
        self.logs: dict[str, Any] = {}
        self.view_group: dict[str, str] = {}
        self.groups: dict[str, tuple[str, ...]] = {}
        self.slots = {}
        self.previous = {}
        self.info = {"transport": "isolated_process_mmap", "receiver_hz": 5.0}
        self._startup_detail = ""

    def receiver_groups(self) -> dict[str, tuple[str, ...]]:
        """Split views so the heavy, decision-critical front has its own receiver."""
        views = tuple(self.routing)
        if not views:
            return {}
        if len(views) < 2 or "agentview" not in views:
            return {views[0]: views}
        return {"agentview": ("agentview",), "aux": tuple(v for v in views if v != "agentview")}

    def connect(self) -> None:
        if self.processes:
            return
        self._startup_detail = ""
        try:
            for group, views in self.receiver_groups().items():
                self._start_group(group, views)
        except BaseException as exc:
            detail = self._startup_detail
            self.close()
            if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                raise
            raise RuntimeError(f"Unable to start isolated stereo receiver: {exc}\n{detail}") from exc

    def _start_group(self, group: str, views: tuple[str, ...]) -> None:
        workspace = tempfile.TemporaryDirectory(prefix=f"showharness-stereo-{group}-")
        root = Path(workspace.name)
        routing = {view: self.routing[view] for view in views}
        slots: dict[str, Any] = {}
        log = process = None
        try:
            for view, route in routing.items():
                slots[view] = StereoSlot(
                    root / f"{view}.bin", tuple(route["sensor_size_wh"]), create=True
                )
            (root / "config.json").write_text(
                json.dumps(
                    {
                        "routing": routing,
                        "max_age_s": self.config.max_age_s,
                        "max_pair_skew_s": self.config.max_pair_skew_s,
                        "receiver_hz": self.info["receiver_hz"],
                    }
                )
            )
            log = open(root / "receiver.log", "w+b")
            environment = receiver_environment()
            script = Path(__file__).resolve().parents[2] / "scripts/linker/stereo_capture_worker.py"
            process = subprocess.Popen(
                [sys.executable, str(script), "--workspace", str(root), "--parent-pid", str(os.getpid())],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=log,
                env=environment,
                cwd=root,
                bufsize=0,
            )
            with selectors.DefaultSelector() as selector:
                selector.register(process.stdout, selectors.EVENT_READ)
                if not selector.select(15):
                    raise RuntimeError(f"Stereo receiver {group} startup timed out after 15 s")
            response = json.loads(process.stdout.readline())
            if response.get("ready") is not True or response.get("protocol") != 1:
                raise RuntimeError(f"Stereo receiver {group} startup failed: {response}")
        except BaseException:
            self._startup_detail = _log_tail(log)
            for slot in slots.values():
                slot.close()
            if process is not None:
                try:
                    if process.poll() is None:
                        process.kill()
                    process.wait(timeout=3)
                except (OSError, subprocess.TimeoutExpired):
                    pass
                process.stdout.close()
            if log is not None:
                log.close()
            workspace.cleanup()
            raise
        self.processes[group] = process
        self.workspaces[group] = workspace
        self.logs[group] = log
        self.groups[group] = tuple(views)
        for view, slot in slots.items():
            self.view_group[view] = group
            self.slots[view] = slot
        self.info.setdefault("groups", {})[group] = {"pid": process.pid, "views": list(views)}
        if self.process is None:
            self.process, self.workspace, self.log = process, workspace, log
            self.info["pid"] = process.pid

    def close(self) -> None:
        for process in self.processes.values():
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=3)
            process.stdout.close()
        self.processes.clear()
        for slot in self.slots.values():
            slot.close()
        self.slots.clear()
        for log in self.logs.values():
            log.close()
        self.logs.clear()
        for workspace in self.workspaces.values():
            workspace.cleanup()
        self.workspaces.clear()
        self.view_group.clear()
        self.groups.clear()
        self.process = self.workspace = self.log = None

    def _process_for(self, view: str):
        """The receiver that owns this view (legacy manual setups fall back to ``process``)."""
        group = self.view_group.get(view)
        if group is not None:
            return self.processes.get(group)
        return self.process

    def peek(self, view: str, previous_stamp: int | None = None) -> tuple[dict | None, str | None]:
        process = self._process_for(view)
        if process is None or process.poll() is not None:
            return None, "isolated stereo receiver is not running"
        slot = self.slots.get(view)
        if slot is None:
            return None, "stereo camera is not configured"
        pair, error = slot.read(
            max_age_s=self.config.max_age_s,
            max_skew_s=self.config.max_pair_skew_s,
            previous_stamp=previous_stamp,
        )
        if process.poll() is not None:
            return None, "isolated stereo receiver exited"
        if pair is not None:
            source = self.routing[view]["source"]
            pair["metadata"]["sources"] = [f"/{source}/{eye}_color/image_raw" for eye in ("left", "right")]
        return pair, error

    def capture(self, views=None) -> tuple[dict, dict]:
        if views is not None:
            views = tuple(views)
            missing = [view for view in views if view not in self.routing]
            if missing:
                raise ValueError(f"unknown stereo views: {missing}")
            selected = views
        else:
            selected = tuple(self.routing)
        deadline = time.monotonic() + self.config.capture_timeout_s
        pairs, errors = {}, {}
        while time.monotonic() < deadline:
            for view in selected:
                cached = pairs.get(view)
                if (
                    cached
                    and time.monotonic() - min(cached["metadata"]["received_monotonic_s"])
                    < self.config.max_age_s / 2
                ):
                    continue
                pair, error = self.peek(view, self.previous.get(view))
                if pair is not None:
                    pairs[view] = pair
                    errors.pop(view, None)
                else:
                    errors[view] = error
            if len(pairs) == len(selected):
                break
            time.sleep(0.01)
        for view, pair in list(pairs.items()):
            process = self._process_for(view)
            if process is None or process.poll() is not None:
                errors[view] = "isolated stereo receiver exited"
                del pairs[view]
                continue
            # A pair that was fresh when read may age while the loop waits for a
            # slower peer view. The freshness contract still applies at the end:
            # never return an over-age pair as a successful capture.
            age = time.monotonic() - min(pair["metadata"]["received_monotonic_s"])
            if age > self.config.max_age_s:
                errors[view] = "stereo frames expired while waiting for other cameras"
                del pairs[view]
                continue
            self.previous[view] = max(pair["metadata"]["source_stamp_ns"])
            errors.pop(view, None)
        return pairs, errors
