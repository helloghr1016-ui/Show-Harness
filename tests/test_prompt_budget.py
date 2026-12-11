"""Keep dynamic state compact; long prose rules belong in code, not the prompt."""

from __future__ import annotations

import numpy as np

from core.linker.grasp_recovery import VisualGraspConfig, VisualGraspRecovery
from core.vlm.depth_evidence import carry_offset_context, depth_context


def test_carry_offset_context_fits_a_short_state_line():
    measured = {"front_target": {"valid": True, "world_point_m": [0.44, -0.10, -0.45]}}
    text = carry_offset_context(
        measured,
        [0.40, -0.30, -0.30],
        "MOVE",
        eef_quat=[0.0, 0.0, 0.0, 1.0],
        fruit_offset_tcp=np.array([0.0, 0.07, 0.0]),
    )
    assert "CALIBRATED CARRY OFFSET" in text
    assert "reduce_with=MV_FWD/MV_LEFT" in text
    assert "STILL cannot produce a new alignment measurement" in text
    assert len(text) < 800


def test_visual_grasp_context_fits_a_short_state_line():
    recovery = VisualGraspRecovery(VisualGraspConfig())
    recovery.closed = True
    recovery.close_completed = True
    recovery.probed = True
    recovery.verified = True
    recovery.ever_held = True
    recovery.check_state = "HELD"
    recovery.probe_steps = 3
    recovery.probe_lift_used_m = 0.06
    text = recovery.context()
    assert "VISUAL GRASP" in text
    assert "Repeated STILL" not in text
    assert len(text) < 800


def test_depth_context_drops_capture_receipts_from_the_prompt():
    measured = {
        "front_target": {
            "valid": True,
            "world_point_m": [0.37, -0.05, -0.45],
            "surface_spread_m": 0.002,
            "one_pixel_depth_error_m": 0.006,
            "valid_fraction": 1.0,
            "capture": {"source_stamp_ns": [1, 2], "received_monotonic_s": [3, 4]},
            "calibration_digest": "deadbeef",
            "policy_uv": [0.5, 0.5],
            "raw_uv": [1.0, 1.0],
        },
        "front_fingers": {"valid": False, "reason": "contact surface not visibly localized"},
        "target_minus_fingers_world_m": [0.0, 0.0, 0.01],
        "height_uncertainty_estimate_m": 0.005,
    }
    text = depth_context(
        {"sides": {"right": measured}}, "right", eef_pos=[0.34, -0.28, -0.11], motion="MOVE"
    )
    assert "front_target" in text
    assert "height_uncertainty_estimate_m" in text
    assert "deadbeef" not in text
    assert "source_stamp_ns" not in text
    assert "policy_uv" not in text
    assert len(text) < 1800
