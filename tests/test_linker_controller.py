"""Linker controller: MV_* through the arm view, gesture words, GRASP and the guards.

Runs against a fake per-arm view (no linker_lerobot, no ROS, no hardware).
"""
from __future__ import annotations

import argparse
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import yaml
from scipy.spatial.transform import Rotation as R

from core.config import load_yaml
from core.launch import make_controller, make_gesture_plugin
from interpreters.linker_atomic_controller import LinkerAtomicController
from interpreters.real_atomic_controller import AtomicStepResult
from plugins.gesture import GesturePlugin

REPO = Path(__file__).resolve().parents[1]
PRIMITIVES = load_yaml(REPO / "configs" / "primitives_linker.yaml")

GESTURES = {
    "HAND_PINCH": {"primitive": "pinch", "closes": True, "hint": "cloth corner"},
    "HAND_OPEN": {"primitive": "open", "closes": False, "timeout_s": 2.0},
}


class FakeArmView:
    """Duck-typed LinkerArmView: a setpoint is reached at once unless IK rejects it."""

    def __init__(self, z: float = 0.34, reject_ik: bool = False) -> None:
        self.pose = np.array([0.47, 0.22, z, 0.0, 0.0, 0.0, 1.0])
        self.reject_ik = reject_ik
        self.hand_closed = None
        self.last_ik_ok = True
        self.gestures: list[tuple[str, object]] = []
        self.grips: list[bool] = []
        self.wait_calls = 0
        self.invalidated = 0
        # FK hand-guard hooks: None = unguarded, so the scalar z_floor_m alone applies.
        self.z_floor_for_value: float | None = None
        self.hand_change_floor_value: float | None = None
        self.z_floor_pose: np.ndarray | None = None
        self.hand_change_pose: np.ndarray | None = None
        self.pose_at_gesture: np.ndarray | None = None
        self.pose_at_grip: np.ndarray | None = None
        self.preflight_reject = False
        self.reject_after: int | None = None
        self.follow_commands = True
        self.commands: list[np.ndarray] = []
        self.grasp_primitive = "pinch"
        self.release_primitive = "open"

    def get_ee_pose(self) -> np.ndarray:
        return self.pose.copy()

    def update_desired_ee_pose(self, pose: np.ndarray) -> None:
        self.commands.append(np.asarray(pose).copy())
        self.last_ik_ok = not self.reject_ik and (
            self.reject_after is None or len(self.commands) <= self.reject_after
        )
        if self.last_ik_ok and self.follow_commands:
            self.pose = np.asarray(pose, dtype=float).copy()

    def preview_ee_target(self, pose: np.ndarray) -> bool:
        return not self.preflight_reject

    def wait_reached(self, tolerance_rad: float, timeout_s: float) -> bool:
        self.wait_calls += 1
        return True

    def invalidate_commanded_pose(self) -> None:
        self.invalidated += 1
        self.last_ik_ok = True

    def get_gripper_position(self) -> np.ndarray:
        return np.array([0.02 if self.hand_closed else 0.08])

    def control_gripper(self, close: bool) -> None:
        self.grips.append(bool(close))
        self.hand_closed = bool(close)
        self.pose_at_grip = self.pose[:3].copy()

    def execute_gesture(self, primitive: str, timeout_s=None) -> bool:
        self.gestures.append((primitive, timeout_s))
        self.pose_at_gesture = self.pose[:3].copy()
        return True

    def z_floor_for(self, pose7: np.ndarray) -> float | None:
        self.z_floor_pose = np.asarray(pose7, dtype=float).copy()
        return None if self.z_floor_for_value is None else float(self.z_floor_for_value)

    def hand_change_floor(self, primitive: str, pose7: np.ndarray) -> float | None:
        self.hand_change_pose = np.asarray(pose7, dtype=float).copy()
        return None if self.hand_change_floor_value is None else float(self.hand_change_floor_value)


def _cfg(**overrides) -> dict:
    cfg = {
        "hardware": "linker",
        "plugins": {"gesture": True, "smooth": False, "recovery": False},
        "gestures": GESTURES,
        "enable_z_floor": True,
        "z_floor_m": 0.30,
        "fine_step_m": 0.02,
        "robot": {"settle_steps": 1, "settle_dt_s": 0.0},
        "linker": {"reach_tolerance_rad": 0.01, "reach_timeout_s": 1.0},
    }
    cfg.update(overrides)
    return cfg


def _args(mock_robot: bool = True) -> argparse.Namespace:
    return argparse.Namespace(mock_robot=mock_robot, no_z_floor=False, z_floor=False, z_floor_m=None)


def _controller(arm: FakeArmView, **cfg_overrides) -> LinkerAtomicController:
    controller = make_controller(
        _cfg(**cfg_overrides), PRIMITIVES, SimpleNamespace(robot=arm), _args(), hardware="linker"
    )
    controller.verbose = False
    controller.sync_from_robot()
    return controller


class LinkerControllerTests(unittest.TestCase):
    def test_make_controller_builds_the_linker_controller(self) -> None:
        controller = _controller(FakeArmView())
        self.assertIsInstance(controller, LinkerAtomicController)
        self.assertIsNone(controller.grasp_min_width_m)
        self.assertEqual(controller.reach_timeout_s, 1.0)

    def test_move_steps_along_the_base_axes_and_waits_for_arrival(self) -> None:
        robot = FakeArmView()
        controller = _controller(robot)
        start = robot.get_ee_pose()
        controller.step("MV_UP")
        np.testing.assert_allclose(robot.pose[:3] - start[:3], [0.0, 0.0, 0.02], atol=1e-6)
        controller.step("MV_LEFT")
        np.testing.assert_allclose(robot.pose[:3] - start[:3], [0.0, 0.02, 0.02], atol=1e-6)
        self.assertGreater(robot.wait_calls, 0)

    def test_z_floor_stops_descent(self) -> None:
        robot = FakeArmView(z=0.31)
        controller = _controller(robot)
        controller.step("MV_DOWN")
        self.assertAlmostEqual(robot.pose[2], 0.30, places=6)

    def test_gesture_words_run_their_primitive_and_track_the_hand(self) -> None:
        robot = FakeArmView()
        controller = _controller(robot)
        start = robot.get_ee_pose()
        result = controller.step("HAND_PINCH")
        self.assertEqual(result.kind, "gesture")
        self.assertEqual(robot.gestures, [("pinch", None)])
        self.assertTrue(result.gripper_closed)
        np.testing.assert_allclose(robot.pose, start)  # the arm did not move
        controller.sync_from_robot()  # a resync keeps the hand state
        self.assertTrue(controller.gripper_closed)
        result = controller.step("HAND_OPEN")
        self.assertEqual(robot.gestures[-1], ("open", 2.0))
        self.assertFalse(result.gripper_closed)
        controller.sync_from_robot()
        self.assertFalse(controller.gripper_closed)

    def test_grasp_and_release_stay_in_the_vocabulary(self) -> None:
        robot = FakeArmView()
        controller = _controller(robot)
        self.assertTrue(controller.step("GRASP").gripper_closed)
        self.assertFalse(controller.step("RELEASE").gripper_closed)
        self.assertEqual(robot.grips, [True, False])

    def test_rejected_ik_resyncs_the_setpoint(self) -> None:
        robot = FakeArmView(reject_ik=True)
        controller = _controller(robot)
        result = controller.step("MV_FWD")
        self.assertTrue(result.motion_blocked)
        self.assertGreater(robot.invalidated, 0)
        np.testing.assert_allclose(controller.target_pose[:3], robot.pose[:3])

    def test_repeated_unreachable_forward_is_rejected_before_any_substep(self) -> None:
        robot = FakeArmView()
        robot.preflight_reject = True
        controller = _controller(robot, plugins={"smooth": True}, smooth_dt_s=0.0)
        for _ in range(2):
            result = controller.step("MV_FWD")
            self.assertEqual(len(robot.commands), 0)
            self.assertTrue(result.motion_blocked)
            self.assertFalse(result.done)
            np.testing.assert_allclose(result.intended_delta_m, [0.02, 0.0, 0.0])
            np.testing.assert_allclose(controller.target_pose, robot.pose)
        self.assertEqual(robot.commands, [])
        self.assertEqual(robot.wait_calls, 0)

    def test_mid_ramp_rejection_cancels_remaining_substeps_and_settle(self) -> None:
        robot = FakeArmView()
        robot.reject_after = 2
        controller = _controller(robot, plugins={"smooth": True}, smooth_dt_s=0.0)
        result = controller.step("MV_FWD", continuous=True)
        self.assertEqual(len(robot.commands), 3)
        self.assertTrue(result.motion_blocked)
        self.assertEqual(robot.wait_calls, 0)
        controller.end_stream()
        self.assertEqual(len(robot.commands), 3)
        np.testing.assert_allclose(controller.target_pose, robot.pose)

    def test_non_smooth_rejection_stops_settle_recommands(self) -> None:
        robot = FakeArmView(reject_ik=True)
        controller = _controller(robot, robot={"settle_steps": 5, "settle_dt_s": 0.0})
        result = controller.step("MV_FWD")
        self.assertTrue(result.motion_blocked)
        self.assertEqual(len(robot.commands), 1)
        self.assertEqual(robot.wait_calls, 0)

    def test_no_measured_progress_blocks_and_resyncs(self) -> None:
        robot = FakeArmView()
        robot.follow_commands = False
        controller = _controller(robot)
        result = controller.step("MV_FWD")
        self.assertTrue(result.motion_blocked)
        np.testing.assert_allclose(controller.target_pose, robot.pose)

    def test_feasible_recovery_move_after_a_block_is_allowed(self) -> None:
        robot = FakeArmView()
        robot.preflight_reject = True
        controller = _controller(robot)
        self.assertTrue(controller.step("MV_FWD").motion_blocked)
        robot.preflight_reject = False
        start = robot.pose.copy()
        result = controller.step("MV_BACK")
        self.assertFalse(result.motion_blocked)
        np.testing.assert_allclose(robot.pose[:3] - start[:3], [-0.02, 0.0, 0.0])


class LinkerHandGuardTests(unittest.TestCase):
    """The pose-dependent floor and the pre-gesture lift fed by the rig's FK guard."""

    def test_fk_hand_floor_clamps_descent(self) -> None:
        robot = FakeArmView(z=0.34)
        robot.z_floor_for_value = 0.33
        controller = _controller(robot)
        result = controller.step("MV_DOWN")
        self.assertAlmostEqual(float(robot.pose[2]), 0.33, places=6)
        self.assertIn("z-floor", result.note or "")
        # The hook receives the SETPOINT pose (post-integration), not the measured one.
        self.assertIsNotNone(robot.z_floor_pose)
        self.assertAlmostEqual(float(robot.z_floor_pose[2]), 0.32, places=6)
        np.testing.assert_allclose(robot.z_floor_pose[3:], [0.0, 0.0, 0.0, 1.0], atol=1e-9)

    def test_scalar_floor_still_wins_when_higher(self) -> None:
        robot = FakeArmView(z=0.31)
        robot.z_floor_for_value = 0.20
        controller = _controller(robot)  # _cfg() scalar z_floor_m = 0.30
        controller.step("MV_DOWN")  # 0.31 - 0.02 = 0.29 -> clamped to 0.30
        self.assertAlmostEqual(float(robot.pose[2]), 0.30, places=6)

    def test_gesture_lifts_before_reshaping(self) -> None:
        robot = FakeArmView(z=0.34)
        robot.hand_change_floor_value = 0.36
        controller = _controller(robot)
        result = controller.step("HAND_PINCH")
        self.assertIsNotNone(robot.pose_at_gesture)
        self.assertGreaterEqual(float(robot.pose_at_gesture[2]), 0.36 - 1e-6)
        self.assertIn("lifted", result.note or "")
        self.assertEqual(robot.gestures, [("pinch", None)])
        # The preview hook gets the setpoint pose (position and orientation).
        self.assertIsNotNone(robot.hand_change_pose)
        np.testing.assert_allclose(robot.hand_change_pose[3:], [0.0, 0.0, 0.0, 1.0], atol=1e-9)

    def test_grasp_lifts_before_closing(self) -> None:
        robot = FakeArmView(z=0.34)
        robot.hand_change_floor_value = 0.35
        controller = _controller(robot)
        result = controller.step("GRASP")
        self.assertIsNotNone(robot.pose_at_grip)
        self.assertGreaterEqual(float(robot.pose_at_grip[2]), 0.35 - 1e-6)
        self.assertIn("lifted", result.note or "")
        self.assertEqual(robot.grips, [True])

    def test_no_lift_when_the_pose_already_clears(self) -> None:
        robot = FakeArmView(z=0.34)
        robot.hand_change_floor_value = 0.30
        controller = _controller(robot)
        result = controller.step("HAND_OPEN")
        self.assertAlmostEqual(float(robot.pose_at_gesture[2]), 0.34, places=6)
        self.assertNotIn("lifted", result.note or "")

    def test_unguarded_view_uses_the_scalar_floor_only(self) -> None:
        robot = FakeArmView(z=0.31)
        controller = _controller(robot)
        controller.step("MV_DOWN")  # 0.31 - 0.02 = 0.29 -> clamped to the scalar 0.30
        self.assertAlmostEqual(float(robot.pose[2]), 0.30, places=6)


class _ReliefRig:
    """Preview mock: only a +X roll increases the margin; only lowering restores reach."""

    def __init__(self, after_gain=0.13, sequence_ok=True):
        self.calls = []
        self.sequence_calls = []
        self.after_gain = after_gain
        self.sequence_ok = sequence_ok

    def preview_pose_margins(self, side, pose):
        self.calls.append((side, np.asarray(pose).copy()))
        rel = (R.from_quat(np.asarray(pose)[3:]) * R.from_quat([0, 0, 0, 1.0]).inv()).as_rotvec()
        gain = rel[0] > 1e-6 and abs(rel[1]) < 1e-6 and abs(rel[2]) < 1e-6
        return {
            "margin_before_rad": 0.0323,
            "joint_before": "r_joint_6",
            "margin_after_rad": self.after_gain if gain else 0.04,
            "joint_after": "r_joint_6",
            "feasible": True,
        }

    def preview_pose_sequence(self, side, poses):
        poses = [np.asarray(pose, dtype=float).copy() for pose in poses]
        self.sequence_calls.append((side, poses))
        if not self.sequence_ok or poses[0][2] >= 0.33:  # only a lowering step helps
            return {"feasible": False, "failed_index": 0, "reason": "miss"}
        return {
            "feasible": True,
            "joints": [np.zeros(7), np.zeros(7)],
            "margins": [
                {"margin_rad": 0.5, "joint": "r_joint_1"},
                {"margin_rad": 0.2, "joint": "r_joint_4"},
            ],
        }


def _relief_controller(rig=None, **overrides):
    robot = FakeArmView()
    robot.side = "right"
    robot.rig = rig if rig is not None else _ReliefRig()
    cfg = {
        "plugins": {"gesture": True, "smooth": False, "recovery": False, "rotation": True},
        "rotate_step_deg": 5.0,
    }
    cfg.update(overrides)
    return _controller(robot, **cfg)


BLOCKED_REASON = (
    "right: IK orientation error 2.58 deg exceeds 2.01 deg; motion blocked. "
    "Joint-limit constrained IK (clipped during this solve): r_joint_6 lower limit "
    "-0.9599 rad, measured -0.9276 rad, remaining 0.0323 rad, IK candidate -0.9599 rad."
)
REACH_REASON = (
    "right: IK position error 2.1 mm exceeds 2.0 mm; motion blocked. "
    "No joint-limit clipping reported by this IK solve; cause unconfirmed."
)


class LinkerJointLimitReliefTests(unittest.TestCase):
    def test_clipped_joint_block_names_a_previewed_relief_rotation(self) -> None:
        rig = _ReliefRig()
        controller = _relief_controller(rig)
        result = AtomicStepResult(token="MV_UP", kind="move")
        controller.mark_motion_blocked(result, BLOCKED_REASON)
        self.assertIn("rotation relief preview", result.note)
        self.assertIn("RT_ROLL_LEFT 5 deg", result.note)
        self.assertIn("1.9 deg (r_joint_6) to 7.4 deg", result.note)
        self.assertIn("still passes the full execution guard", result.note)
        self.assertTrue(rig.calls)
        self.assertTrue(all(side == "right" for side, _ in rig.calls))

    def test_relief_is_only_for_the_blocked_side(self) -> None:
        rig = _ReliefRig()
        controller = _relief_controller(rig)
        result = AtomicStepResult(token="MV_UP", kind="move")
        controller.mark_motion_blocked(result, BLOCKED_REASON.replace("right:", "left:", 1))
        self.assertNotIn("rotation relief preview", result.note)
        self.assertEqual(rig.calls, [])

    def test_no_relief_without_the_rotation_plugin(self) -> None:
        robot = FakeArmView()
        robot.side = "right"
        robot.rig = _ReliefRig()
        controller = _controller(robot)
        result = AtomicStepResult(token="MV_UP", kind="move")
        controller.mark_motion_blocked(result, BLOCKED_REASON)
        self.assertNotIn("rotation relief preview", result.note)

    def test_a_turn_that_does_not_improve_the_margin_says_so(self) -> None:
        controller = _relief_controller(_ReliefRig(after_gain=0.04))
        result = AtomicStepResult(token="MV_UP", kind="move")
        controller.mark_motion_blocked(result, BLOCKED_REASON)
        self.assertIn("no single-step turn that increases", result.note)
        self.assertNotIn("RT_ROLL_LEFT", result.note)

    def test_reach_residual_block_names_an_adjustment_that_restores_the_step(self) -> None:
        rig = _ReliefRig()
        controller = _relief_controller(rig)
        result = AtomicStepResult(token="MV_LEFT", kind="move")
        result.intended_delta_m = np.array([0.0, 0.02, 0.0])
        controller.mark_motion_blocked(result, REACH_REASON)
        self.assertIn("reach relief preview", result.note)
        self.assertIn("MV_DOWN 20 mm then the same MV_LEFT is reachable", result.note)
        self.assertIn("tightest margin 11.5 deg", result.note)
        self.assertTrue(rig.sequence_calls)

    def test_reach_relief_says_so_when_no_adjustment_helps(self) -> None:
        controller = _relief_controller(_ReliefRig(sequence_ok=False))
        result = AtomicStepResult(token="MV_LEFT", kind="move")
        result.intended_delta_m = np.array([0.0, 0.02, 0.0])
        controller.mark_motion_blocked(result, REACH_REASON)
        self.assertIn("no single small adjustment", result.note)


class LinkerLaunchGuardTests(unittest.TestCase):
    def test_real_run_without_a_measured_floor_refuses(self) -> None:
        with self.assertRaises(ValueError):
            make_controller(
                _cfg(z_floor_m=None), PRIMITIVES, SimpleNamespace(robot=FakeArmView()),
                _args(mock_robot=False), hardware="linker",
            )

    def test_gestures_need_the_linker_backend(self) -> None:
        with self.assertRaises(ValueError):
            make_gesture_plugin(_cfg(), "piper")
        self.assertEqual(make_gesture_plugin(_cfg(plugins={}), "piper").action_tokens(), ())

    def test_shipped_linker_config_gestures_parse(self) -> None:
        raw = yaml.safe_load((REPO / "configs" / "robot_linker.yaml").read_text())
        plugin = GesturePlugin.from_config(raw)
        self.assertIn("HAND_PINCH", plugin.action_tokens())
        self.assertTrue(raw["plugins"]["gesture"])


if __name__ == "__main__":
    unittest.main()
