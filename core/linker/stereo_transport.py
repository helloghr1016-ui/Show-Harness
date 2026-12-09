"""Bounded shared image slots for a separate, read-only stereo receiver process."""

from __future__ import annotations

import fcntl
import mmap
import struct
import threading
import time
from pathlib import Path

import numpy as np

_HEADER = struct.Struct("<8sQqqdd")
_MAGIC = b"LSTR0001"
_OFFSET = 128


class StereoSlot:
    """One fixed-size camera pair. Nonblocking locks prevent torn or queued reads."""

    def __init__(self, path: Path, size_wh: tuple[int, int], *, create: bool = False) -> None:
        w, h = size_wh
        if not (0 < w <= 8192 and 0 < h <= 8192):
            raise ValueError("Invalid stereo slot dimensions")
        self.shape = (2, h, w, 3)
        self.length = _OFFSET + 2 * h * w * 3
        self.file = open(path, "w+b" if create else "r+b")
        if create:
            self.file.truncate(self.length)
        if self.file.seek(0, 2) != self.length:
            self.file.close()
            raise ValueError("Stereo slot size differs from calibration")
        self.map = mmap.mmap(self.file.fileno(), self.length)
        self.images = np.ndarray(self.shape, dtype=np.uint8, buffer=self.map, offset=_OFFSET)
        self.lock = threading.Lock()
        self.sequence = 0

    def write(self, pair: dict) -> bool:
        """Publish a complete pair, or drop it if a reader currently owns the slot."""
        images, metadata = pair["images"], pair["metadata"]
        if len(images) != 2 or any(i.dtype != np.uint8 or i.shape != self.shape[1:] for i in images):
            raise ValueError("Source image dimensions differ from calibrated sensor dimensions")
        if not self.lock.acquire(blocking=False):
            return False
        try:
            try:
                fcntl.flock(self.file, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return False
            try:
                for eye in range(2):
                    self.images[eye] = images[eye]
                self.sequence += 1
                self.map[: _HEADER.size] = _HEADER.pack(
                    _MAGIC, self.sequence, *metadata["source_stamp_ns"], *metadata["received_monotonic_s"]
                )
                return True
            finally:
                fcntl.flock(self.file, fcntl.LOCK_UN)
        finally:
            self.lock.release()

    def read(
        self, *, max_age_s: float, max_skew_s: float, previous_stamp: int | None = None
    ) -> tuple[dict | None, str | None]:
        """Copy a fresh complete pair; checks run before and after copying pixels."""
        if not self.lock.acquire(blocking=False):
            return None, "stereo slot is being read"
        try:
            try:
                fcntl.flock(self.file, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                return None, "stereo slot is being updated"
            try:
                magic, sequence, left, right, recv_left, recv_right = _HEADER.unpack(self.map[: _HEADER.size])
                if magic != _MAGIC or sequence == 0:
                    return None, "waiting for a synchronized stereo pair"
                stamps, received = [left, right], [recv_left, recv_right]
                if min(stamps) <= 0 or abs(left - right) > max_skew_s * 1e9:
                    return None, "invalid or unsynchronized stereo timestamps"
                now = time.monotonic()
                if any(not np.isfinite(t) or not 0 <= now - t <= max_age_s for t in received):
                    return None, "stereo frames are stale"
                if previous_stamp is not None and min(stamps) <= previous_stamp:
                    return None, "stereo frame pair has already been used or timestamps moved backwards"
                images = tuple(self.images[i].copy() for i in range(2))
                ages = [time.monotonic() - t for t in received]
                if max(ages) > max_age_s:
                    return None, "stereo frames expired during copying"
                return {
                    "images": images,
                    "metadata": {
                        "source_stamp_ns": stamps,
                        "received_monotonic_s": received,
                        "skew_s": abs(left - right) / 1e9,
                        "age_at_capture_s": ages,
                        "eyes": ["left", "right"],
                        "source_rotation_degrees": 0,
                        "transport": "isolated_process_mmap",
                    },
                }, None
            finally:
                fcntl.flock(self.file, fcntl.LOCK_UN)
        finally:
            self.lock.release()

    def close(self) -> None:
        del self.images
        self.map.close()
        self.file.close()
