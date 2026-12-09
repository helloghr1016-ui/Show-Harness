"""Measured motion audit fields; absent feedback stays absent, never becomes a setpoint."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation


def _vector(value: Any, length: int) -> list[float] | None:
    try:
        vector = np.asarray(value, dtype=float).reshape(-1)
        if vector.size == length and np.all(np.isfinite(vector)):
            return vector.tolist()
    except (ValueError, TypeError):
        pass
    return None


def motion_record(obs: dict, result: Any, controller: Any, frame: str | None = None) -> dict:
    """Add full xyz+xyzw poses and world deltas without further device reads."""
    before = _vector(getattr(result, "pre_pose", None), 7)
    after = _vector(getattr(result, "post_pose", None), 7)
    requested_frame = frame or getattr(controller, "motion_frame", None)
    # This release validates base execution. Do not label an unobserved legacy heading
    # fallback as a known effective frame.
    record = {
        "observed_pose": _vector(obs.get("ee_pose"), 7),
        "pre_pose": before,
        "post_pose": after,
        "target_pose": _vector(getattr(result, "target_pose", None), 7),
        "pose_sample": obs.get("pose_sample"),
        "requested_motion_frame": requested_frame,
        "effective_motion_frame": "base" if requested_frame == "base" else None,
        "intended_delta_m": _vector(getattr(result, "intended_delta_m", None), 3),
        "intended_rotation_vector_rad": _vector(getattr(result, "intended_rotation_vector_rad", None), 3),
    }
    if before is not None and after is not None:
        record["actual_delta_m"] = (np.array(after[:3]) - before[:3]).tolist()
        if np.linalg.norm(before[3:]) > 1e-8 and np.linalg.norm(after[3:]) > 1e-8:
            rotation = Rotation.from_quat(after[3:]) * Rotation.from_quat(before[3:]).inv()
            record["actual_rotation_vector_rad"] = rotation.as_rotvec().tolist()
    return record
