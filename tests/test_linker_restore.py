"""Initial-pose restore must hand a fresh, target-aligned rig back to the runner."""

import json
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from core.linker.dual_session import (
    DualLinkerSession,
    DualLinkerSessionConfig,
    RestoreHandoverError,
)
from core.linker.linker_interface import LinkerRig, LinkerRigConfig


def _session():
    cfg = DualLinkerSessionConfig(
        rig=LinkerRigConfig(preset_path="unused", active_sides=["left", "right"]),
    )
    return DualLinkerSession(cfg)


def _fake_rig(tmp_path, pause):
    calls = []

    def record(kind):
        def side_effect(side, value):
            calls.append((kind, side, pause.is_set(), tuple(value)))

        return side_effect

    rig = SimpleNamespace(
        config=SimpleNamespace(control_hz=50.0),
        robot=SimpleNamespace(config=SimpleNamespace()),
        _command_pause=pause,
        _stop=threading.Event(),
        set_arm_joints=Mock(side_effect=record("arm")),
        set_hand_target=Mock(side_effect=record("hand")),
        wait_feedback_ready=Mock(
            side_effect=lambda sides: calls.append(
                ("wait_feedback", tuple(sides), pause.is_set())
            )
        ),
        wait_recovery_ready=Mock(
            side_effect=lambda sides: calls.append(
                ("wait_recovery", tuple(sides), pause.is_set())
            )
        ),
    )
    return rig, calls


def _write_poses(station: Path, measured=None):
    measured = measured or {}
    for side in ("left", "right"):
        payload = {"measured": measured.get(side, {"arm": [0.1, 0.2], "hand": [0.3]})}
        (station / f"{side}_initial_pose.json").write_text(json.dumps(payload), encoding="utf-8")


def test_restore_syncs_targets_while_paused_then_waits_for_feedback(tmp_path):
    session = _session()
    pause = threading.Event()
    rig, calls = _fake_rig(tmp_path, pause)
    session.rig = rig
    session.config.station_dir = str(tmp_path)
    _write_poses(
        tmp_path,
        {
            "left": {"arm": [0.11, 0.22], "hand": [0.31]},
            "right": {"arm": [-0.1, 0.2], "hand": [0.4]},
        },
    )

    with patch(
        "core.linker.poses.side_pose_path",
        side_effect=lambda station, side: Path(station) / f"{side}_initial_pose.json",
    ), patch(
        "linker_lerobot.recording.initial_pose.SessionPoseDevice"
    ) as device_cls, patch(
        "linker_lerobot.scripts.right_initial_pose.validate_pose"
    ) as validate, patch(
        "linker_lerobot.scripts.right_initial_pose.restore_pose"
    ) as restore:
        validate.side_effect = lambda payload, side: payload
        restore.side_effect = lambda device, pose, **kwargs: pose["measured"]
        device_cls.return_value.__enter__.return_value = Mock()
        session.restore_initial_pose()

    # Both arm and hand targets are overwritten with the restored measurement,
    # then both readiness waits run, all before the JTC stream resumes.
    assert calls[:4] == [
        ("arm", "left", True, (0.11, 0.22)),
        ("hand", "left", True, (0.31,)),
        ("arm", "right", True, (-0.1, 0.2)),
        ("hand", "right", True, (0.4,)),
    ]
    assert calls[4:] == [
        ("wait_feedback", ("left", "right"), True),
        ("wait_recovery", ("left", "right"), True),
    ]
    assert not pause.is_set()
    assert restore.call_count == 2


def test_restore_failure_keeps_finished_side_aligned_and_clears_pause(tmp_path):
    session = _session()
    pause = threading.Event()
    rig, calls = _fake_rig(tmp_path, pause)
    session.rig = rig
    session.config.station_dir = str(tmp_path)
    _write_poses(
        tmp_path,
        {"left": {"arm": [0.11, 0.22], "hand": [0.31]}},
    )

    attempts = {"count": 0}

    def fail_second(device, pose, **kwargs):
        attempts["count"] += 1
        if attempts["count"] == 2:
            raise RuntimeError("right restore failed")
        return pose["measured"]

    with patch(
        "core.linker.poses.side_pose_path",
        side_effect=lambda station, side: Path(station) / f"{side}_initial_pose.json",
    ), patch(
        "linker_lerobot.recording.initial_pose.SessionPoseDevice"
    ) as device_cls, patch(
        "linker_lerobot.scripts.right_initial_pose.validate_pose"
    ) as validate, patch(
        "linker_lerobot.scripts.right_initial_pose.restore_pose", side_effect=fail_second
    ):
        validate.side_effect = lambda payload, side: payload
        device_cls.return_value.__enter__.return_value = Mock()
        with pytest.raises(RestoreHandoverError, match="right restore failed"):
            session.restore_initial_pose()

    assert ("arm", "left", True, (0.11, 0.22)) in calls
    assert ("hand", "left", True, (0.31,)) in calls
    assert not any(call[0].startswith("wait") for call in calls)
    assert not pause.is_set()


def test_missing_pose_file_is_not_a_handover_failure(tmp_path):
    """A pose-file problem never touched the hardware, so the JTC fallback may still run."""
    session = _session()
    session.rig, _calls = _fake_rig(tmp_path, threading.Event())
    session.config.station_dir = str(tmp_path)
    _write_poses(tmp_path, {})
    (tmp_path / "left_initial_pose.json").unlink()

    with patch(
        "core.linker.poses.side_pose_path",
        side_effect=lambda station, side: Path(station) / f"{side}_initial_pose.json",
    ):
        with pytest.raises(FileNotFoundError):
            session.restore_initial_pose()


class _Backend:
    def __init__(self, ages):
        self.ages = list(ages)

    def read_state(self):
        age = self.ages.pop(0) if len(self.ages) > 1 else self.ages[0]
        return SimpleNamespace(age_s=age)


def test_wait_feedback_ready_polls_until_both_arm_and_hand_are_fresh():
    rig = SimpleNamespace(
        config=SimpleNamespace(active_sides=("left", "right")),
        robot=SimpleNamespace(
            config=SimpleNamespace(stale_timeout_s=0.5),
            arms={"left": _Backend([1.5, 1.0, 0.1]), "right": _Backend([0.1])},
            hands={"left": _Backend([0.1]), "right": _Backend([0.2])},
        ),
    )
    LinkerRig.wait_feedback_ready(rig, sides=("left", "right"), timeout_s=1.0)
    assert rig.robot.arms["left"].ages == [0.1]


def test_wait_feedback_ready_raises_when_feedback_never_recovers():
    rig = SimpleNamespace(
        config=SimpleNamespace(active_sides=("left", "right")),
        robot=SimpleNamespace(
            config=SimpleNamespace(stale_timeout_s=0.5),
            arms={"left": _Backend([1.5]), "right": _Backend([0.1])},
            hands={"left": _Backend([0.1]), "right": _Backend([0.1])},
        ),
    )
    with pytest.raises(RuntimeError, match="feedback did not become fresh"):
        LinkerRig.wait_feedback_ready(rig, sides=("left", "right"), timeout_s=0.05)
