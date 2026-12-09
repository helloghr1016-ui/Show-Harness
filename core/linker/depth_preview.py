"""Continuous, read-only depth previews sharing the controller's stereo model."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

import cv2
import numpy as np

VIEWS = ("wrist_left", "agentview", "wrist_right")


class DepthInferenceGate:
    """Serialize matchers; queued control measurements take priority over previews."""

    def __init__(self) -> None:
        self.condition = threading.Condition()
        self.busy = False
        self.waiting = 0

    @contextmanager
    def use(self, *, background: bool = False) -> Iterator[bool]:
        acquired = False
        with self.condition:
            if background:
                if not self.busy and not self.waiting:
                    self.busy = acquired = True
            else:
                self.waiting += 1
                try:
                    self.condition.wait_for(lambda: not self.busy)
                    self.busy = acquired = True
                finally:
                    self.waiting -= 1
        try:
            yield acquired
        finally:
            if acquired:
                with self.condition:
                    self.busy = False
                    self.condition.notify_all()


def colorize_depth(depth: np.ndarray, near: float, far: float) -> np.ndarray:
    """RGB fixed metric scale: warm near, cool far, black for unavailable pixels."""
    valid = np.isfinite(depth) & (depth >= near) & (depth <= far)
    level = 1 - (np.where(valid, depth, far) - near) / (far - near)
    index = np.rint(np.clip(level, 0, 1) * 255).astype(np.uint8)
    rgb = cv2.cvtColor(cv2.applyColorMap(index, cv2.COLORMAP_TURBO), cv2.COLOR_BGR2RGB)
    rgb[~valid] = 0
    return rgb


def preview_frame(depths: list[np.ndarray], route: dict, metadata: dict, config: Any) -> dict:
    """Use the selected physical eye and mounting rotation, in rectified pixels."""
    depth = depths[route["eye"]]
    if route["rotate_180"]:
        depth = depth[::-1, ::-1]
    depth = np.ascontiguousarray(depth).copy()
    return {
        "depth_m": depth,
        "rgb": colorize_depth(depth, config.min_depth_m, config.max_depth_m),
        "received_monotonic_s": min(metadata["received_monotonic_s"]),
        "source_stamp_ns": list(metadata["source_stamp_ns"]),
        "valid_fraction": float(np.isfinite(depth).mean()),
        "eye": "L" if route["eye"] == 0 else "R",
        "error": None,
    }


def measurement_preview(record: dict, frames: dict[str, np.ndarray], captured_at: float) -> dict:
    """Annotate only the exact policy images used to select these surface points."""
    images = {view: np.array(frame, copy=True) for view, frame in frames.items()}
    for side, points in record.get("grounding", {}).items():
        if side not in ("left", "right") or not isinstance(points, dict):
            continue
        for name in ("front_target", "front_fingers", "wrist_target", "wrist_fingers"):
            point = points.get(name) or {}
            if point.get("visible") is not True:
                continue
            uv = np.asarray(point.get("uv"), dtype=float)
            if uv.shape != (2,) or not np.isfinite(uv).all() or np.any(uv < 0) or np.any(uv > 1):
                continue
            view = "agentview" if name.startswith("front_") else "wrist_" + side
            frame = images[view]
            x, y = np.rint(uv * [frame.shape[1] - 1, frame.shape[0] - 1]).astype(int)
            valid = record.get("sides", {}).get(side, {}).get(name, {}).get("valid", False)
            color = (80, 255, 100) if name.endswith("target") else (255, 200, 60)
            label = side[0].upper() + ("T" if name.endswith("target") else "F")
            if valid:
                cv2.circle(frame, (x, y), 4, color, 1, cv2.LINE_AA)
            else:
                cv2.drawMarker(frame, (x, y), (255, 255, 255), cv2.MARKER_TILTED_CROSS, 8, 1)
                label += "?"
            cv2.putText(
                frame,
                label,
                (max(0, min(x + 5, frame.shape[1] - 30)), max(12, y - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                color,
                1,
                cv2.LINE_AA,
            )
    return {"images": images, "record": record, "captured_at": captured_at}


class DepthPreview:
    """One background loop; the UI reads cached results without invoking inference."""

    def __init__(self, provider: Any, is_active: Callable[[], bool]) -> None:
        self.provider = provider
        self.is_active = is_active
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.views = {}
        self.measurement = None
        self.measurement_sequence = 0
        self.previous = {}
        self.thread = threading.Thread(target=self._run, name="depth-preview", daemon=True)

    def start(self) -> None:
        self.thread.start()

    def close(self) -> None:
        self.stop.set()
        if self.thread.is_alive():
            # The shared model already enforces a bounded inference timeout.
            self.thread.join(self.provider.config.foundation_timeout_s + 5)
            if self.thread.is_alive():
                raise RuntimeError("Depth preview did not stop before source shutdown")

    def snapshot(self) -> dict:
        with self.lock:
            return {
                "views": dict(self.views),
                "measurement": self.measurement,
                "near_m": self.provider.config.min_depth_m,
                "far_m": self.provider.config.max_depth_m,
                "stale_s": max(2.0, 2 / self.provider.config.preview_fps),
                "method": self.provider.config.matcher,
            }

    def publish_measurement(self, record: dict, frames: dict[str, np.ndarray], captured_at: float) -> None:
        result = measurement_preview(record, frames, captured_at)
        with self.lock:
            self.measurement_sequence += 1
            result["sequence"] = self.measurement_sequence
            self.measurement = result

    def _error(self, view, reason):
        with self.lock:
            self.views[view] = {**self.views.get(view, {}), "error": str(reason)}

    def _update(self, view):
        provider = self.provider
        with provider.inference_gate.use(background=True) as acquired:
            if not acquired or self.stop.is_set():
                return
            if provider.source is None:
                self._error(view, "stereo source disconnected")
                return
            pair, error = provider.source.peek(view, self.previous.get(view))
            if pair is None:
                self._error(view, error)
                return
            depths = provider.matchers[view].compute(pair["images"])
        self.previous[view] = max(pair["metadata"]["source_stamp_ns"])
        result = preview_frame(depths, provider.routing[view], pair["metadata"], provider.config)
        with self.lock:
            self.views[view] = result

    def _run(self):
        while not self.stop.is_set() and self.is_active():
            started = time.monotonic()
            for view in ("agentview", "wrist_left", "wrist_right"):
                if self.stop.is_set() or not self.is_active():
                    return
                try:
                    self._update(view)
                except Exception as exc:  # Display errors must not crash the rollout.
                    self._error(view, exc)
            self.stop.wait(max(0.05, 1 / self.provider.config.preview_fps - (time.monotonic() - started)))
