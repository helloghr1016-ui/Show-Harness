"""Offline cancellation regressions for repeated unreachable Cartesian commands."""
from __future__ import annotations

import math
import threading
import unittest
from collections import deque
from types import SimpleNamespace
from unittest import mock

import numpy as np

from core.linker.linker_interface import (
    LinkerArmView,
    LinkerRig,
    LinkerRigConfig,
    MotionBlockedError,
    apply_joint_limit_margin,
)


class _Backend:
    def __init__(self, q):
        self.state = SimpleNamespace(q=np.asarray(q, dtype=float), age_s=0.01)
        self.joint_names = [f"joint_{i}" for i in range(len(q))]

    def read_state(self):
        return self.state


class _Model:
    def fk(self, q):
        return np.asarray(q[:3]), np.array([0.0, 0.0, 0.0, 1.0])


class _Solver:
    def __init__(self, x_limit=float("inf")):
        self.x_limit = x_limit
        self.calls = []
        self.offset = 0.0
        self.gain = 1.0
        self.invalid = None
        self.lower = np.full(7, -np.inf)
        self.upper = np.full(7, np.inf)
        self.last_limit_clamps = {}

    def solve(self, seed, pos, quat):
        self.calls.append(np.asarray(seed).copy())
        q = np.asarray(seed).copy()
        seed_pos = np.asarray(seed, dtype=float)[:3]
        q[:3] = seed_pos + self.gain * (np.asarray(pos, dtype=float) - seed_pos)
        self.upper[0] = self.x_limit
        self.last_limit_clamps = {0: ["upper"]} if q[0] > self.x_limit else {}
        q[0] = min(q[0], self.x_limit) + self.offset
        if self.invalid is not None:
            q[0] = self.invalid
        return q


class _Runner:
    def __init__(self):
        self.stop_count = 0
        self.select_count = 0

    def stop(self):
        self.stop_count += 1

    def select(self, *args, **kwargs):
        self.select_count += 1
        raise AssertionError("a blocked hand must not select a new primitive")


def _rig():
    rig = LinkerRig(LinkerRigConfig(preset_path="unused.json", verbose=False))
    rig.sides = ("left", "right")
    measured = [0.1, 0.0, 0.3, 0.0, 0.0, 0.0, 0.0]
    rig.robot = SimpleNamespace(
        config=SimpleNamespace(stale_timeout_s=1.0),
        arms={side: _Backend(measured) for side in rig.sides},
        hands={side: _Backend([0.1] * 6) for side in rig.sides},
        _fk={side: _Model() for side in rig.sides},
    )
    rig._arm_target = {side: np.asarray(measured) for side in rig.sides}
    rig._hand_target = {side: np.zeros(6) for side in rig.sides}
    rig._ik = {"left": _Solver(), "right": _Solver(x_limit=0.1)}
    rig._runners = {side: _Runner() for side in rig.sides}
    rig._active = {side: threading.Event() for side in rig.sides}
    rig.views = {side: LinkerArmView(rig, side) for side in rig.sides}
    return rig


def _pose(x):
    return np.array([x, 0.0, 0.3, 0.0, 0.0, 0.0, 1.0])


class LinkerMotionGuardTests(unittest.TestCase):
    def test_diagnostics_preserve_bounded_validation_snapshots_after_fault(self):
        rig = _rig()
        history = [{"reason": "queued", "restarts": i} for i in range(40)]
        history[-1] = {
            "reason": "timeout", "scope": "validation_chain", "timeout_kind": "no_progress",
            "requests": [{"done": False, "response_wait_ms": None}],
            "executor_gap_ms": 112.0,
        }
        rig.robot.validation_history = deque(history)
        rig.robot.last_validation = history[-1]
        rig._fault = "SafetyUnavailableError: validation deadline exceeded"
        snapshot = rig.motion_diagnostics()
        self.assertEqual(len(snapshot["validation_history"]), 32)
        self.assertEqual(snapshot["last_validation"], history[-1])
        self.assertEqual(snapshot["fault"], rig._fault)
        history[-1]["requests"][0]["done"] = True
        rig.robot.validation_history.clear()
        self.assertFalse(snapshot["last_validation"]["requests"][0]["done"])
        self.assertFalse(snapshot["validation_history"][-1]["requests"][0]["done"])

    def assert_holding_measured(self, rig):
        for side in rig.sides:
            np.testing.assert_allclose(rig.arm_target(side), rig.arm_q(side))
            np.testing.assert_allclose(rig._hand_target[side], rig.hand_q(side))

    def test_command_pause_stops_and_resumes_the_command_stream(self):
        rig = _rig()
        self.assertFalse(rig._command_pause.is_set())
        with rig.command_pause():
            self.assertTrue(rig._command_pause.is_set())
        self.assertFalse(rig._command_pause.is_set())
        rig._command_pause.set()
        with rig.command_pause():
            self.assertTrue(rig._command_pause.is_set())
        self.assertTrue(rig._command_pause.is_set())
        rig._command_pause.clear()

    def test_sdk_handover_waits_for_recovery_readiness(self):
        rig = _rig()
        client = SimpleNamespace(
            safety_ready=True, control_ready=False, fault=False, detail="recovering"
        )
        rig.robot.recovery_clients = {"right": client}
        with self.assertRaisesRegex(RuntimeError, "did not become ready"):
            rig.wait_recovery_ready(("right",), timeout_s=0.01)
        client.control_ready = True
        rig.wait_recovery_ready(("right",), timeout_s=0.01)
        client.fault = True
        client.detail = "RCI fault latched"
        with self.assertRaisesRegex(RuntimeError, "reports a fault"):
            rig.wait_recovery_ready(("right",), timeout_s=0.01)

    def test_recovery_readiness_wait_is_noop_without_recovery_clients(self):
        rig = _rig()
        rig.wait_recovery_ready(("right",), timeout_s=0.01)

    def test_unreachable_approximation_holds_both_arms_and_stops_hands(self):
        rig = _rig()
        finished = list(rig._active.values())
        with rig.motion_batch():
            self.assertTrue(rig.set_ee_target("left", _pose(0.12)))
            self.assertFalse(rig.set_ee_target("right", _pose(0.12)))
            self.assertIn("right: IK position error 20.0 mm exceeds 2.0 mm", rig.motion_block_reason)
            self.assert_holding_measured(rig)
            self.assertTrue(all(event.is_set() for event in finished))
            self.assertTrue(all(event is None for event in rig._active.values()))
            self.assertTrue(all(runner.stop_count == 1 for runner in rig._runners.values()))

    def test_small_fk_error_is_accepted(self):
        rig = _rig()
        rig._ik["left"].offset = -0.001
        with rig.motion_batch():
            self.assertTrue(rig.set_ee_target("left", _pose(0.12)))
            self.assertAlmostEqual(rig.arm_target("left")[0], 0.119)
            self.assertIsNone(rig.motion_block_reason)

    def test_position_match_does_not_hide_unreachable_rotation(self):
        rig = _rig()
        target = _pose(0.1)
        angle = np.deg2rad(5)
        target[5:] = [np.sin(angle / 2), np.cos(angle / 2)]
        with rig.motion_batch():
            self.assertFalse(rig.preview_ee_target("right", target))
            self.assertIn("IK orientation error 5.00 deg", rig.motion_block_reason)
            self.assert_holding_measured(rig)

    def test_quaternion_sign_does_not_change_orientation_error(self):
        rig = _rig()
        target = _pose(0.1)
        target[3:] *= -1
        with rig.motion_batch():
            self.assertTrue(rig.preview_ee_target("right", target))

    def test_limit_clipping_reports_measured_joint_and_bound(self):
        rig = _rig()
        with rig.motion_batch():
            self.assertFalse(rig.preview_ee_target("right", _pose(0.12)))
            reason = rig.motion_block_reason
            self.assertIn("Joint-limit constrained IK", reason)
            self.assertIn("joint_0 upper limit 0.1000 rad", reason)
            self.assertIn("measured 0.1000 rad, remaining 0.0000 rad", reason)
            self.assertIn("IK candidate 0.1000 rad", reason)
            self.assert_holding_measured(rig)

    def test_residual_without_clipping_does_not_claim_joint_limit(self):
        rig = _rig()
        rig._ik["left"].offset = -0.003
        with rig.motion_batch():
            self.assertFalse(rig.preview_ee_target("left", _pose(0.12)))
            self.assertIn("cause unconfirmed", rig.motion_block_reason)
            self.assertNotIn("Joint-limit constrained IK", rig.motion_block_reason)

    def test_candidate_clipping_does_not_claim_measured_joint_is_at_limit(self):
        rig = _rig()
        rig.robot.arms["right"].state.q[0] = 0.09
        with rig.motion_batch():
            self.assertFalse(rig.preview_ee_target("right", _pose(0.12)))
            self.assertIn("measured 0.0900 rad, remaining 0.0100 rad", rig.motion_block_reason)

    def test_nonfinite_solution_is_rejected_before_any_candidate_write(self):
        for value in (float("nan"), float("inf")):
            with self.subTest(value=value):
                rig = _rig()
                rig._ik["left"].invalid = value
                with rig.motion_batch():
                    self.assertFalse(rig.set_ee_target("left", _pose(0.12)))
                    self.assertIn("non-finite IK solution", rig.motion_block_reason)
                    self.assert_holding_measured(rig)

    def test_nonfinite_pose_and_large_joint_jump_are_rejected(self):
        for x, reason in ((float("nan"), "non-finite Cartesian"), (0.6, "IK jump")):
            with self.subTest(x=x):
                rig = _rig()
                with rig.motion_batch():
                    self.assertFalse(rig.set_ee_target("left", _pose(x)))
                    self.assertIn(reason, rig.motion_block_reason)
                    self.assert_holding_measured(rig)

    def test_endpoint_ik_allows_a_large_movej_without_the_streaming_jump_guard(self):
        rig = _rig()
        with rig.motion_batch():
            joints = rig.solve_ee_joints("left", _pose(0.6), check_jump=False)
        self.assertIsNotNone(joints)
        self.assertIsNone(rig.motion_block_reason)
        np.testing.assert_allclose(joints[0], 0.6)

    def test_endpoint_ik_keeps_the_jump_guard_by_default(self):
        rig = _rig()
        with rig.motion_batch():
            self.assertIsNone(rig.solve_ee_joints("left", _pose(0.6)))
        self.assertIn("IK jump", rig.motion_block_reason)

    def test_nonfinite_forward_kinematics_is_rejected(self):
        rig = _rig()
        rig.robot._fk["left"] = SimpleNamespace(
            fk=lambda q: (q[:3], np.array([0.0, 0.0, float("nan"), 1.0]))
        )
        with rig.motion_batch():
            self.assertFalse(rig.set_ee_target("left", _pose(0.12)))
            self.assertIn("non-finite IK forward kinematics", rig.motion_block_reason)
            self.assert_holding_measured(rig)

    def test_one_ik_step_short_is_refined_instead_of_rejected(self):
        """A reachable setpoint must not be refused for a sub-2 mm first-step residual."""
        rig = _rig()
        rig._ik["left"].gain = 0.5
        with rig.motion_batch():
            self.assertTrue(rig.set_ee_target("left", _pose(0.12)))
        self.assertGreater(len(rig._ik["left"].calls), 1)
        self.assertIsNone(rig.motion_block_reason)

    def test_preview_refines_like_streaming_instead_of_rejecting_a_reachable_step(self):
        """The preflight must not be stricter than the setpoints it authorizes."""
        rig = _rig()
        rig._ik["left"].gain = 0.5
        with rig.motion_batch():
            self.assertTrue(rig.preview_ee_target("left", _pose(0.12)))
        self.assertGreater(len(rig._ik["left"].calls), 1)
        self.assertIsNone(rig.motion_block_reason)

    def test_preview_uses_measured_seed_and_does_not_write_candidate(self):
        rig = _rig()
        rig._arm_target["left"][0] = 0.15
        before = rig.arm_target("left")
        with rig.motion_batch():
            self.assertTrue(rig.views["left"].preview_ee_target(_pose(0.12)))
            np.testing.assert_allclose(rig._ik["left"].calls[-1], rig.arm_q("left"))
            np.testing.assert_allclose(rig.arm_target("left"), before)

    def test_repeated_front_move_rejects_before_new_forward_target(self):
        rig = _rig()
        for _ in range(2):
            with rig.motion_batch():
                self.assertFalse(rig.preview_ee_target("right", _pose(0.12)))
                calls = len(rig._ik["right"].calls)
                self.assertFalse(rig.set_ee_target("right", _pose(0.12)))
                self.assertEqual(len(rig._ik["right"].calls), calls)
                self.assert_holding_measured(rig)

    def test_concurrent_other_arm_cannot_override_hold_with_any_command(self):
        rig = _rig()
        cancelled = threading.Event()
        entered = threading.Event()
        result = []

        def command_other_arm():
            with rig.views["left"].motion_batch():
                entered.set()
                if not cancelled.wait(2):
                    return
                result.append(rig.set_ee_target("left", _pose(0.12)))
                result.append(rig.set_arm_joints("left", np.ones(7)))
                result.append(rig.run_gesture("left", "open"))

        with rig.motion_batch():
            worker = threading.Thread(target=command_other_arm)
            worker.start()
            self.assertTrue(entered.wait(2))
            self.assertFalse(rig.set_ee_target("right", _pose(0.12)))
            cancelled.set()
            worker.join(timeout=2)
            self.assertFalse(worker.is_alive())
            self.assertEqual(result, [False, False, False])
            self.assert_holding_measured(rig)

    def test_new_nested_scope_does_not_clear_cancellation(self):
        rig = _rig()
        with rig.motion_batch():
            self.assertFalse(rig.preview_ee_target("right", _pose(0.12)))
            reason = rig.motion_block_reason
            with rig.views["left"].motion_batch():
                self.assertFalse(rig.set_ee_target("left", _pose(0.12)))
                rig.views["left"].invalidate_commanded_pose()
                self.assertEqual(rig.motion_block_reason, reason)
        self.assertEqual(rig.motion_block_reason, reason)
        with rig.motion_batch():
            self.assertTrue(rig.set_ee_target("right", _pose(0.08)))
            self.assertAlmostEqual(rig.arm_target("right")[0], 0.08)
            self.assertIsNone(rig.motion_block_reason)

    def test_batch_exception_holds_both_arms_and_preserves_exception(self):
        rig = _rig()
        original = RuntimeError("driver safety validation failed")
        with self.assertRaises(RuntimeError) as raised:
            with rig.motion_batch():
                self.assertTrue(rig.set_ee_target("left", _pose(0.12)))
                rig._fault = "original driver fault"
                raise original
        self.assertIs(raised.exception, original)
        self.assertEqual(rig._fault, "original driver fault")
        self.assert_holding_measured(rig)
        self.assertEqual(rig._motion_batch_depth, 0)

    def test_bad_hold_feedback_faults_instead_of_continuing_old_target(self):
        rig = _rig()
        rig.robot.arms["left"].state.age_s = 100.0
        with self.assertRaisesRegex(RuntimeError, "missing or stale feedback"):
            with rig.motion_batch():
                rig.abort_motion("blocked", side="right")
        self.assertTrue(rig._fault.startswith("right: blocked"), rig._fault)
        self.assertIn("motion hold failed", rig._fault)
        self.assertIn("left arm", rig._fault)
        with self.assertRaisesRegex(RuntimeError, "rig faulted"):
            rig.set_ee_target("right", _pose(0.08))

    def test_hold_failure_does_not_mask_primary_motion_fault(self):
        rig = _rig()
        rig.robot.arms["left"].state.age_s = 100.0
        original = RuntimeError("right SDK arm move failed; fault latched")
        with self.assertRaises(RuntimeError) as raised:
            with rig.motion_batch():
                raise original
        self.assertIs(raised.exception, original)
        self.assertTrue(
            rig._fault.startswith(
                "motion execution failed (RuntimeError: right SDK arm move failed; fault latched)"
            ),
            rig._fault,
        )
        self.assertIn("motion hold failed", rig._fault)
        self.assertIn("left arm", rig._fault)
        self.assertIn("left arm", rig.motion_diagnostics()["hold_failure"])

    def test_invalid_measured_joints_fault_without_publishing_invalid_hold(self):
        for kind, invalid_q in (
            ("arms", np.full(7, float("nan"))),
            ("hands", np.full(6, float("nan"))),
            ("arms", np.zeros((7, 1))),
            ("hands", np.zeros(5)),
        ):
            with self.subTest(kind=kind, shape=invalid_q.shape):
                rig = _rig()
                rig._arm_target["left"][0] = 0.15
                old_arms = {s: q.copy() for s, q in rig._arm_target.items()}
                old_hands = {s: q.copy() for s, q in rig._hand_target.items()}
                getattr(rig.robot, kind)["right"].state.q = invalid_q
                with self.assertRaisesRegex(RuntimeError, "joint feedback"):
                    with rig.motion_batch():
                        rig.abort_motion("blocked", side="right")
                self.assertTrue(rig._fault.startswith("right: blocked"), rig._fault)
                self.assertIn("motion hold failed", rig._fault)
                for side in rig.sides:
                    np.testing.assert_array_equal(rig.arm_target(side), old_arms[side])
                    np.testing.assert_array_equal(rig._hand_target[side], old_hands[side])
                with self.assertRaisesRegex(RuntimeError, "rig faulted"):
                    rig.set_arm_joints("left", np.zeros(7))

    def test_explicit_joint_move_after_cancelled_batch_can_recover(self):
        rig = _rig()
        with rig.motion_batch():
            self.assertFalse(rig.preview_ee_target("right", _pose(0.12)))
        goal = rig.arm_q("right")
        goal[0] = 0.08
        set_target = rig.set_arm_joints

        def follow_command(side, q):
            accepted = set_target(side, q)
            if accepted:
                rig.robot.arms[side].state.q = np.asarray(q).copy()
            return accepted

        with (
            mock.patch.object(rig, "set_arm_joints", side_effect=follow_command),
            mock.patch("core.linker.linker_interface.time.monotonic", side_effect=[0.0, 0.0, 0.5]),
            mock.patch("core.linker.linker_interface.time.sleep"),
        ):
            rig.go_joints({"right": goal}, speed_rad_s=100.0)
        np.testing.assert_allclose(rig.arm_target("right"), goal)
        self.assertIsNone(rig.motion_block_reason)

    def test_nested_joint_move_preserves_cancellation_and_reports_failure(self):
        rig = _rig()
        with rig.motion_batch():
            rig.abort_motion("cannot advance", side="right")
            with self.assertRaisesRegex(RuntimeError, "joint motion blocked: right: cannot advance"):
                rig.go_joints({"left": np.ones(7)})
            self.assertEqual(rig.motion_block_reason, "right: cannot advance")
            self.assert_holding_measured(rig)

    def test_joint_move_reports_cancellation_during_open_hand(self):
        rig = _rig()

        def cancel_gestures(names):
            rig.abort_motion("peer cancelled", side="left")
            return {side: False for side in names}

        with (
            mock.patch.object(rig, "run_gestures", side_effect=cancel_gestures),
            mock.patch("core.linker.linker_interface.time.monotonic", side_effect=[0.0, 0.0, 0.5]),
            mock.patch("core.linker.linker_interface.time.sleep"),
        ):
            with self.assertRaisesRegex(RuntimeError, "joint motion blocked: left: peer cancelled"):
                rig.go_joints({"right": rig.arm_q("right")}, open_hand=True)
        self.assert_holding_measured(rig)

    def test_unfinished_gripper_or_gesture_does_not_report_hand_closed(self):
        for command in ("control_gripper", "execute_gesture"):
            with self.subTest(command=command):
                rig = _rig()
                view = rig.views["right"]
                view.hand_closed = False
                with mock.patch.object(rig, "run_gesture", return_value=False):
                    with self.assertRaisesRegex(
                        MotionBlockedError, "right: hand gesture .* did not complete"
                    ):
                        if command == "control_gripper":
                            view.control_gripper(True)
                        else:
                            view.execute_gesture("pinch")
                self.assertIs(view.hand_closed, False)
                self.assert_holding_measured(rig)

    def test_joint_move_reports_unfinished_open_hand_without_existing_cancel(self):
        rig = _rig()
        with (
            mock.patch.object(rig, "run_gestures", return_value={"right": False}),
            mock.patch("core.linker.linker_interface.time.monotonic", side_effect=[0.0, 0.0, 0.5]),
            mock.patch("core.linker.linker_interface.time.sleep"),
        ):
            with self.assertRaisesRegex(MotionBlockedError, "right: hand gesture 'open' did not complete"):
                rig.go_joints({"right": rig.arm_q("right")}, open_hand=True)
        self.assert_holding_measured(rig)

    def test_gripper_driver_failure_is_not_converted_to_recoverable_block(self):
        rig = _rig()
        view = rig.views["right"]
        view.hand_closed = False
        original = RuntimeError("driver safety fault")
        with mock.patch.object(rig, "run_gesture", side_effect=original):
            with self.assertRaises(RuntimeError) as raised:
                view.control_gripper(True)
        self.assertIs(raised.exception, original)
        self.assertNotIsInstance(raised.exception, MotionBlockedError)
        self.assertIs(view.hand_closed, False)

    def test_floor_guard_still_checks_hold_and_faults_on_violation(self):
        rig = _rig()
        rig._hand_kin["right"] = SimpleNamespace(lowest_z=lambda pose, q: -0.01)
        rig._hand_table["right"] = 0.0
        with rig.motion_batch():
            rig.abort_motion("blocked", side="right")
            rig._hand_guard_tick()
            self.assertIn("hand floor violation", rig._fault)
            self.assert_holding_measured(rig)


class LinkerHandFeedbackTests(unittest.TestCase):
    def test_actual_runner_settlement_distinguishes_timeout_from_completion(self):
        for settlement, feasible, accepted, action_status, command in (
            ("settled", True, True, "completed", "CLOSED"),
            ("settle_timeout", True, True, "unsettled", "UNKNOWN"),
            ("settle_timeout", False, False, "blocked", "UNKNOWN"),
        ):
            with self.subTest(settlement=settlement, feasible=feasible):
                rig = _rig()
                view = rig.views["right"]
                rig._runners["right"] = SimpleNamespace(
                    select=mock.Mock(return_value=True),
                    stop=mock.Mock(),
                    status=SimpleNamespace(feasible=feasible, settle_status=settlement),
                )
                finished = mock.Mock()
                finished.wait.return_value = True
                with mock.patch("core.linker.linker_interface.threading.Event", return_value=finished):
                    self.assertIs(rig.run_gesture("right", "pinch"), accepted)
                    self.assertEqual(rig.gesture_settle_status("right"), settlement)
                    if accepted:
                        view.control_gripper(True)
                        self.assertIs(view.hand_closed, True)
                    else:
                        with self.assertRaises(MotionBlockedError):
                            view.control_gripper(True)
                feedback = view.hand_feedback()
                self.assertEqual(feedback["hand_action_status"], action_status)
                self.assertEqual(feedback["gripper_command_name"], command)
                self.assertEqual(feedback["hand_primitive"], "pinch")
                self.assertEqual(feedback["object_grasp_state"], "unverified")

    def test_rejected_attempt_clears_previous_rig_settlement_result(self):
        rig = _rig()
        rig._gesture_settle_status["right"] = "settled"
        with rig.motion_batch():
            rig.abort_motion("peer blocked", side="left")
            self.assertFalse(rig.run_gesture("right", "pinch"))
            self.assertIsNone(rig.gesture_settle_status("right"))

    def test_boolean_success_without_settlement_report_is_unknown(self):
        rig = _rig()
        view = rig.views["right"]
        with mock.patch.object(rig, "run_gesture", return_value=True):
            view.control_gripper(True)
        self.assertIs(view.hand_closed, True)
        self.assertEqual(view.hand_feedback()["hand_action_status"], "unknown")
        self.assertEqual(view.hand_feedback()["gripper_command_name"], "UNKNOWN")

    def test_initial_feedback_is_unknown_and_does_not_use_pseudo_width(self):
        rig = _rig()
        view = rig.views["right"]
        with mock.patch.object(rig, "finger_flexion", side_effect=AssertionError("no width inference")):
            self.assertEqual(
                view.hand_feedback(),
                {
                    "gripper_state_source": "hand_gesture",
                    "gripper_command_name": "UNKNOWN",
                    "hand_primitive": None,
                    "hand_action_status": "unknown",
                    "object_grasp_state": "unverified",
                },
            )

    def test_custom_grasp_and_release_report_completed_commands_not_object_state(self):
        rig = _rig()
        rig.config.grasp_gesture = "named_pose:grasp_durian"
        rig.config.release_gesture = "named_pose:release"
        view = rig.views["right"]
        with (
            mock.patch.object(rig, "run_gesture", return_value=True) as run,
            mock.patch.object(rig, "gesture_settle_status", return_value="settled"),
            mock.patch.object(rig, "finger_flexion", side_effect=AssertionError("no width inference")),
        ):
            for close, primitive, command in (
                (True, "named_pose:grasp_durian", "CLOSED"),
                (False, "named_pose:release", "OPEN"),
            ):
                view.control_gripper(close)
                run.assert_called_with("right", primitive, timeout_s=None)
                feedback = view.hand_feedback()
                self.assertEqual(feedback["gripper_command_name"], command)
                self.assertEqual(feedback["hand_primitive"], primitive)
                self.assertEqual(feedback["hand_action_status"], "completed")
                self.assertEqual(feedback["object_grasp_state"], "unverified")
                self.assertEqual(view.hand_feedback(), feedback)

    def test_explicit_gesture_uses_config_or_waits_for_controller_semantics(self):
        rig = _rig()
        rig.config.grasp_gesture = "named_pose:grasp_durian"
        view = rig.views["right"]
        with (
            mock.patch.object(rig, "run_gesture", return_value=True),
            mock.patch.object(rig, "gesture_settle_status", return_value="settled"),
        ):
            view.execute_gesture("named_pose:grasp_durian")
            self.assertEqual(view.hand_feedback()["gripper_command_name"], "CLOSED")
            view.execute_gesture("open")
            self.assertEqual(view.hand_feedback()["gripper_command_name"], "OPEN")
            view.execute_gesture("named_pose:custom")
            self.assertIsNone(view.hand_closed)
            self.assertEqual(view.hand_feedback()["gripper_command_name"], "UNKNOWN")
            self.assertEqual(view.hand_feedback()["hand_action_status"], "completed")
            view.hand_closed = True  # The controller's configured gesture closes the hand.
            self.assertEqual(view.hand_feedback()["gripper_command_name"], "CLOSED")
            self.assertEqual(view.hand_feedback()["object_grasp_state"], "unverified")

    def test_failed_attempt_invalidates_old_success_without_changing_hand_closed(self):
        for outcome in (False, MotionBlockedError("peer cancelled"), RuntimeError("driver fault")):
            with self.subTest(outcome=outcome):
                rig = _rig()
                view = rig.views["right"]
                with (
                    mock.patch.object(rig, "run_gesture", return_value=True),
                    mock.patch.object(rig, "gesture_settle_status", return_value="settled"),
                ):
                    view.control_gripper(True)
                options = {"return_value": False} if outcome is False else {"side_effect": outcome}
                with mock.patch.object(rig, "run_gesture", **options):
                    with self.assertRaises(RuntimeError) as raised:
                        view.control_gripper(False)
                if outcome is not False:
                    self.assertIs(raised.exception, outcome)
                feedback = view.hand_feedback()
                self.assertIs(view.hand_closed, True)
                self.assertEqual(feedback["gripper_command_name"], "UNKNOWN")
                self.assertEqual(feedback["hand_primitive"], "open")
                expected_status = "error" if type(outcome) is RuntimeError else "blocked"
                self.assertEqual(feedback["hand_action_status"], expected_status)
                self.assertEqual(feedback["object_grasp_state"], "unverified")

    def test_gesture_failure_records_attempted_primitive_and_retry_can_complete(self):
        rig = _rig()
        view = rig.views["right"]
        with rig.motion_batch():
            with mock.patch.object(rig, "run_gesture", return_value=False):
                with self.assertRaises(MotionBlockedError):
                    view.execute_gesture("named_pose:custom")
        self.assertEqual(view.hand_feedback()["hand_primitive"], "named_pose:custom")
        self.assertEqual(view.hand_feedback()["gripper_command_name"], "UNKNOWN")
        self.assertEqual(view.hand_feedback()["hand_action_status"], "blocked")
        with rig.motion_batch():
            with (
                mock.patch.object(rig, "run_gesture", return_value=True),
                mock.patch.object(rig, "gesture_settle_status", return_value="settled"),
            ):
                view.control_gripper(False)
        self.assertEqual(view.hand_feedback()["gripper_command_name"], "OPEN")
        self.assertEqual(view.hand_feedback()["hand_action_status"], "completed")


class JointLimitNoteTests(unittest.TestCase):
    @staticmethod
    def _rig(q):
        return SimpleNamespace(
            _ik={"right": SimpleNamespace(
                lower=np.array([-1.0472, -1.0472]),
                upper=np.array([1.0472, 1.0472]),
            )},
            robot=SimpleNamespace(
                arms={"right": SimpleNamespace(joint_names=["r_joint_1", "r_joint_6"])}
            ),
            arm_q=lambda side: np.asarray(q, dtype=float),
        )

    def test_note_names_the_joint_closest_to_its_limit(self):
        note = LinkerRig.joint_limit_note(self._rig([0.0, -0.95993]), "right")
        self.assertIn("r_joint_6", note)
        self.assertIn("lower limit", note)
        self.assertIn("5.0 deg", note)
        self.assertIn("unwind", note)

    def test_note_is_empty_away_from_every_limit(self):
        self.assertEqual(LinkerRig.joint_limit_note(self._rig([0.0, 0.0]), "right"), "")

    def test_ik_limits_are_inset_by_the_backend_joint_limit_margin(self):
        solver = SimpleNamespace(
            lower=np.array([-1.0472, -1.0472]), upper=np.array([1.0472, 1.0472]),
        )
        apply_joint_limit_margin(solver, 0.0872664626)
        np.testing.assert_allclose(
            solver.lower, [-0.9599335, -0.9599335], atol=1e-6
        )
        np.testing.assert_allclose(
            solver.upper, [0.9599335, 0.9599335], atol=1e-6
        )


class _QuatModel:
    def __init__(self):
        self.quat = np.array([0.0, 0.0, 0.0, 1.0])

    def fk(self, q):
        return np.asarray(q[:3], dtype=float), self.quat.copy()


class _QuatSolver:
    """Index 6 follows the target yaw; FK reports the requested orientation."""

    def __init__(self, model):
        self.model = model
        self.lower = np.full(7, -1.0)
        self.upper = np.full(7, 1.0)
        self.lower[6] = -0.96
        self.upper[6] = 0.96
        self.last_limit_clamps = {}
        self.seeds = []

    def solve(self, seed, pos, quat):
        self.seeds.append(np.asarray(seed, dtype=float).copy())
        q = np.asarray(seed, dtype=float).copy()
        q[6] = float(np.clip(seed[6] + quat[2], self.lower[6], self.upper[6]))
        self.model.quat = np.asarray(quat, dtype=float).copy()
        return q


class PreviewPoseMarginsTests(unittest.TestCase):
    @staticmethod
    def _rig():
        rig = _rig()
        measured = np.array([0.1, 0.0, 0.3, 0.0, 0.0, 0.0, -0.93])
        rig.robot.arms["right"] = _Backend(measured)
        rig._arm_target["right"] = measured.copy()
        model = _QuatModel()
        rig.robot._fk["right"] = model
        solver = _QuatSolver(model)
        rig._ik["right"] = solver
        return rig, solver, measured

    @staticmethod
    def _yaw_candidate():
        half = math.radians(2.5)
        return np.array([0.1, 0.0, 0.3, 0.0, 0.0, math.sin(half), math.cos(half)])

    def test_preview_reports_the_margins_a_turn_would_gain_without_moving(self):
        rig, solver, measured = self._rig()
        result = rig.preview_pose_margins("right", self._yaw_candidate())
        self.assertIsNotNone(result)
        self.assertTrue(result["feasible"])
        self.assertEqual(result["joint_before"], "joint_6")
        self.assertAlmostEqual(result["margin_before_rad"], 0.03, places=6)
        self.assertAlmostEqual(result["margin_after_rad"], 0.0736, places=3)
        np.testing.assert_allclose(solver.seeds[-1], measured)
        np.testing.assert_allclose(rig.arm_target("right"), measured)
        self.assertIsNone(rig.motion_block_reason)

    def test_preview_is_callable_while_the_rig_holds_a_blocked_target(self):
        rig, _, _ = self._rig()
        rig._motion_block_reason = "right: blocked"
        result = rig.preview_pose_margins("right", self._yaw_candidate())
        self.assertIsNotNone(result)
        self.assertTrue(result["feasible"])
        self.assertEqual(rig.motion_block_reason, "right: blocked")

    def test_preview_rejects_a_malformed_candidate(self):
        rig, _, _ = self._rig()
        self.assertIsNone(rig.preview_pose_margins("right", np.array([0.1, 0.0, 0.3])))

    @staticmethod
    def _yaw_pose(degrees):
        half = math.radians(degrees / 2.0)
        return np.array([0.1, 0.0, 0.3, 0.0, 0.0, math.sin(half), math.cos(half)])

    def test_preview_sequence_solves_each_step_from_the_previous_solution(self):
        rig, solver, measured = self._rig()
        result = rig.preview_pose_sequence("right", [self._yaw_pose(5), self._yaw_pose(10)])
        self.assertTrue(result["feasible"])
        self.assertEqual(len(result["joints"]), 2)
        self.assertEqual(len(result["margins"]), 2)
        np.testing.assert_allclose(solver.seeds[-2], measured)
        np.testing.assert_allclose(solver.seeds[-1], result["joints"][0])
        np.testing.assert_allclose(rig.arm_target("right"), measured)

    def test_preview_sequence_reports_a_jump_while_the_rig_is_blocked(self):
        rig, _, _ = self._rig()
        rig._motion_block_reason = "right: blocked"
        result = rig.preview_pose_sequence("right", [self._yaw_pose(5), self._yaw_pose(60)])
        self.assertFalse(result["feasible"])
        self.assertEqual(result["failed_index"], 1)
        self.assertIn("jump", result["reason"])
        self.assertEqual(rig.motion_block_reason, "right: blocked")


class SdkMoveArmTests(unittest.TestCase):
    class _Device:
        def __init__(self, *, fail=False):
            self.fail = fail
            self.moves = []

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def move_arm(self, target, velocity_scale, acceleration_scale, timeout_s):
            if self.fail:
                raise RuntimeError("ServoJ start timeout")
            self.moves.append(
                (np.asarray(target).copy(), velocity_scale, acceleration_scale, timeout_s)
            )

    def _run(self, *, fail=False):
        rig = _rig()
        device = self._Device(fail=fail)
        seen = {}

        class _SessionPoseDevice:
            def __init__(self, owner, side=None):
                seen["side"] = side
                seen["owner"] = owner

            def __enter__(self):
                seen["paused"] = rig._command_pause.is_set()
                return device

            def __exit__(self, *args):
                return False

        with mock.patch(
            "linker_lerobot.recording.initial_pose.SessionPoseDevice",
            _SessionPoseDevice,
        ):
            try:
                rig.sdk_move_arm("right", np.full(7, 0.2), timeout_s=12.0)
            except RuntimeError as exc:
                return rig, device, seen, exc
        return rig, device, seen, None

    def test_sdk_move_pauses_the_stream_then_resyncs_the_target(self):
        rig, device, seen, error = self._run()
        self.assertIsNone(error)
        self.assertTrue(seen["paused"])
        self.assertEqual(seen["side"], "right")
        self.assertEqual(len(device.moves), 1)
        np.testing.assert_allclose(device.moves[0][0], np.full(7, 0.2))
        self.assertEqual(device.moves[0][3], 12.0)
        np.testing.assert_allclose(rig.arm_target("right"), rig.arm_q("right"))
        self.assertFalse(rig._command_pause.is_set())

    def test_sdk_move_failure_reports_explicit_recovery_and_resumes(self):
        rig, device, seen, error = self._run(fail=True)
        self.assertIsNotNone(error)
        self.assertIn("explicit recovery", str(error))
        self.assertFalse(rig._command_pause.is_set())


if __name__ == "__main__":
    unittest.main()
