"""Temporal evidence, not a controller success claim, gates grasp retention."""

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from core.record.episode_logger import EpisodeLogger
from core.record.images import frame_fingerprint, save_png
from core.vlm.grasp_verifier import verify_grasp


def sample_check(side="right", **changes):
    frames = [np.full((8, 8, 3), value, np.uint8) for value in range(6)]
    return {
        "side": side,
        "step": 17,
        "motion": "GRASP",
        "target": "durian",
        "before_close": {"step": 15, "front": frames[0], "wrist": frames[1]},
        "before_move": {"step": 16, "front": frames[2], "wrist": frames[3]},
        "actual_delta_m": [0, 0, 0.01],
        "probed": True,
        "ever_held": False,
        **changes,
    }, frames


def client_with(**changes):
    evidence = {
        "object_motion": "FOLLOWED",
        "finger_relation": "ENCLOSED",
        "support": "AIRBORNE",
        "retry_adjustment": "UNKNOWN",
        "upward_clearance": "UNCLEAR",
        "reason": "scripted before/after evidence",
        **changes,
    }
    return Mock(complete_json=Mock(return_value=SimpleNamespace(raw_text="mock", payload={"json": evidence})))


@pytest.mark.parametrize("side", ["left", "right"])
def test_six_image_wire_order_and_historical_pixels_are_auditable(side, tmp_path):
    check, frames = sample_check(side)
    client = client_with()
    result = verify_grasp(client, check, *frames[-2:])
    assert result["state"] == "HELD"
    args, kwargs = client.complete_json.call_args
    for actual, expected in zip([args[1], *kwargs["wrist_image"]], frames):
        np.testing.assert_array_equal(actual, expected)
    assert [m["camera"] for m in result["media"]] == ["agentview", f"wrist_{side}"] * 3
    assert [m["t_offset"] for m in result["media"]] == [-2, -2, -1, -1, 0, 0]
    assert [m["sha1"] for m in result["media"]] == [frame_fingerprint(f)["sha1"] for f in frames]
    # Verify the independent request against the same composite-wrist PNG layout as a rollout.
    logger = EpisodeLogger.__new__(EpisodeLogger)
    logger.run_dir = tmp_path
    logger.agentview_dir, logger.wrist_dir = tmp_path / "images/agentview", tmp_path / "images/wrist"
    logger._logged_steps = {15, 16, 17}
    other = np.full_like(frames[0], 200)
    for step, front, wrist in zip((15, 16, 17), frames[::2], frames[1::2]):
        save_png(logger.agentview_dir / f"{step:04d}.png", front)
        save_png(
            logger.wrist_dir / f"{step:04d}.png",
            np.concatenate([wrist, other] if side == "left" else [other, wrist], axis=1),
        )
    logger.save_grasp_check(17, side, result)
    log = (tmp_path / "grasp_checks" / f"0017_{side}.txt").read_text()
    assert log.count("[verified]") == 6
    assert "MISMATCH" not in log


@pytest.mark.parametrize(
    "changes,expected",
    [
        (
            {
                "object_motion": "STAYED",
                "finger_relation": "SEPARATE",
                "support": "SUPPORTED",
                "retry_adjustment": "REALIGN",
            },
            "EMPTY",
        ),
        ({"object_motion": "STAYED"}, "UNKNOWN"),
        ({"object_motion": "UNCLEAR"}, "UNKNOWN"),
        ({"finger_relation": "UNCLEAR"}, "UNKNOWN"),
        ({"support": "UNCLEAR"}, "UNKNOWN"),
        ({"finger_relation": "SEPARATE"}, "UNKNOWN"),
        ({"retry_adjustment": "INVALID"}, "UNKNOWN"),
    ],
)
def test_only_consistent_evidence_can_report_held_or_empty(changes, expected):
    check, frames = sample_check()
    result = verify_grasp(client_with(**changes), check, *frames[-2:])
    assert result["state"] == expected


@pytest.mark.parametrize("delta", [None, [0, 0, 0], [0, 0, 0.001], [0, 0, float("nan")]])
def test_claimed_following_without_measured_arm_motion_cannot_verify(delta):
    check, frames = sample_check(actual_delta_m=delta)
    assert verify_grasp(client_with(), check, *frames[-2:])["state"] == "UNKNOWN"


def test_measured_rotation_can_be_checked_without_translation():
    check, frames = sample_check(actual_delta_m=[0, 0, 0], actual_rotation_rad=0.08)
    assert verify_grasp(client_with(), check, *frames[-2:])["state"] == "HELD"


def test_blocked_move_with_no_measured_motion_carries_the_previous_held_check():
    """A guard-stopped step says nothing about retention; the prior check stands."""
    check, frames = sample_check(
        actual_delta_m=None,
        last_move_blocked=True,
        previous_state="HELD",
    )
    result = verify_grasp(client_with(), check, *frames[-2:])
    assert result["state"] == "HELD"
    assert result.get("carried") is True
    assert "blocked" in result["reason"].lower()
    assert "HELD" in result["reason"]


@pytest.mark.parametrize(
    "changes",
    [
        {"support": "SUPPORTED"},
        {"finger_relation": "SEPARATE"},
        {"finger_relation": "SEPARATE", "support": "SUPPORTED", "object_motion": "STAYED"},
    ],
)
def test_blocked_move_does_not_carry_held_past_contradictory_visual_evidence(changes):
    check, frames = sample_check(
        actual_delta_m=None,
        last_move_blocked=True,
        previous_state="HELD",
    )
    result = verify_grasp(client_with(**changes), check, *frames[-2:])
    assert result["state"] in ("UNKNOWN", "EMPTY")
    assert not result.get("carried")


def test_repeated_frames_cannot_prove_a_measured_lift():
    check, frames = sample_check()
    client = client_with()
    result = verify_grasp(client, check, *frames[2:4])
    assert result["state"] == "UNKNOWN"
    client.complete_json.assert_not_called()


@pytest.mark.parametrize("missing", ["before_close", "front", "wrist"])
def test_missing_temporal_frame_holds_without_request(missing):
    check, frames = sample_check()
    if missing == "before_close":
        check[missing] = None
    else:
        check["before_close"][missing] = None
    client = client_with()
    assert verify_grasp(client, check, *frames[-2:])["state"] == "UNKNOWN"
    client.complete_json.assert_not_called()


@pytest.mark.parametrize(
    "stage,ever_held,expected",
    [
        ("GRASP", True, "UNKNOWN"),
        ("LIFT", True, "UNKNOWN"),
        ("MOVE", True, "UNKNOWN"),
        ("PLACE", False, "UNKNOWN"),
        ("PLACE", True, "SUPPORTED"),
        ("RELEASE", True, "SUPPORTED"),
    ],
)
def test_setting_down_a_previously_carried_object_is_not_mistaken_for_empty_grasp(stage, ever_held, expected):
    check, frames = sample_check(motion=stage, ever_held=ever_held)
    client = client_with(support="SUPPORTED", object_motion="STAYED")
    assert verify_grasp(client, check, *frames[-2:])["state"] == expected


def test_preprobe_contact_only_allows_the_probe_not_a_held_verdict():
    check, frames = sample_check(probed=False, actual_delta_m=None, before_move=None)
    client = client_with(support="SUPPORTED", object_motion="STAYED")
    assert verify_grasp(client, check, *frames[-2:])["state"] == "CONTACT"


def test_model_failure_or_malformed_result_cannot_verify():
    check, frames = sample_check()
    for value in [RuntimeError("mock outage"), {"state": "HELD"}, None]:
        client = client_with()
        if isinstance(value, Exception):
            client.complete_json.side_effect = value
        else:
            client.complete_json.return_value.payload = {"json": value}
        assert verify_grasp(client, check, *frames[-2:])["state"] == "UNKNOWN"


def test_following_enclosed_object_with_hidden_support_and_clear_upward_path_can_probe_again():
    check, frames = sample_check()
    result = verify_grasp(client_with(support="UNCLEAR", upward_clearance="CLEAR"), check, *frames[-2:])
    assert result["state"] == "PROBE_READY"
    assert "10 mm" in result["prompt"]


def test_exhausted_probe_budget_promotes_repeated_enclosed_following_to_held():
    client = client_with(support="UNCLEAR", upward_clearance="CLEAR")
    check, frames = sample_check(probe_budget_exhausted=False)
    assert verify_grasp(client, check, *frames[-2:])["state"] == "PROBE_READY"
    check, frames = sample_check(probe_budget_exhausted=True)
    assert verify_grasp(client, check, *frames[-2:])["state"] == "HELD"


def test_exhausted_budget_accepts_a_horizontal_carry_as_held():
    """During MOVE the last measured motion is lateral; following is still retention."""
    check, frames = sample_check(
        probe_budget_exhausted=True, motion="MOVE", actual_delta_m=[0.02, 0.0, 0.0],
    )
    result = verify_grasp(
        client_with(support="UNCLEAR", upward_clearance="CLEAR"), check, *frames[-2:],
    )
    assert result["state"] == "HELD"


@pytest.mark.parametrize(
    "changes",
    [
        {"upward_clearance": "UNCLEAR"},
        {"upward_clearance": "BLOCKED"},
        {"object_motion": "UNCLEAR"},
        {"object_motion": "STAYED"},
        {"finger_relation": "UNCLEAR"},
        {"finger_relation": "SEPARATE"},
        {"support": "SUPPORTED"},
    ],
)
def test_extra_probe_needs_all_partial_evidence_and_clearance(changes):
    check, frames = sample_check()
    evidence = {"support": "UNCLEAR", "upward_clearance": "CLEAR", **changes}
    assert verify_grasp(client_with(**evidence), check, *frames[-2:])["state"] == "UNKNOWN"


@pytest.mark.parametrize(
    "changes",
    [
        {"ever_held": True},
        {"motion": "LIFT"},
        {"motion": "MOVE"},
        {"motion": "PLACE"},
        {"actual_delta_m": [0.01, 0, 0]},
        {"actual_delta_m": [0, 0, -0.01]},
        {"actual_delta_m": [0, 0, 0], "actual_rotation_rad": 0.08},
    ],
)
def test_extra_probe_requires_upward_progress_during_initial_grasp(changes):
    check, frames = sample_check(**changes)
    client = client_with(support="UNCLEAR", upward_clearance="CLEAR")
    assert verify_grasp(client, check, *frames[-2:])["state"] == "UNKNOWN"


def test_missing_clearance_field_cannot_authorize_an_extra_probe():
    check, frames = sample_check()
    client = client_with(support="UNCLEAR", upward_clearance="CLEAR")
    del client.complete_json.return_value.payload["json"]["upward_clearance"]
    assert verify_grasp(client, check, *frames[-2:])["state"] == "UNKNOWN"
