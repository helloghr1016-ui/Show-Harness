"""Exercise the real rig, controllers and dual execution with mock joint feedback."""
from __future__ import annotations

import unittest
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation as R

from core.runners.dual import DualEpisodeRunner, _ArmState
from tests.test_linker_controller import _controller
from tests.test_linker_motion_guard import _rig


def _runner():
    rig = _rig()
    events = []
    set_target, abort = rig.set_ee_target, rig.abort_motion

    def command(side, pose):
        with rig._lock:
            accepted = set_target(side, pose)
            if accepted:
                target = rig.arm_target(side)
                events.append(("command", side, target.copy()))
                rig.robot.arms[side].state.q = target.copy()
            return accepted

    def hold(reason, side=None):
        with rig._lock:
            first = rig.motion_block_reason is None
            abort(reason, side=side)
            if first:
                events.append(("hold", side, reason))

    rig.set_ee_target, rig.abort_motion = command, hold
    runner = DualEpisodeRunner.__new__(DualEpisodeRunner)
    runner.active_sides = rig.sides
    runner.session = SimpleNamespace(rig=rig)
    runner.arms = {}
    for side, view in rig.views.items():
        view.get_gripper_position = lambda: np.array([0.08])
        controller = _controller(view, plugins={"smooth": True}, smooth_dt_s=0.0)
        runner.arms[side] = _ArmState(controller=controller, recovery_plugin=None)
    return runner, rig, events


class DualMotionTests(unittest.TestCase):
    @staticmethod
    def enable_rotation(runner, rig):
        """Mock six pose coordinates as joints; keep the real rig validation/batching."""
        for side in rig.sides:
            solve = rig._ik[side].solve

            def solve_pose(seed, pos, quat, delegate=solve):
                q = delegate(seed, pos, quat)
                q[3:6] = R.from_quat(quat).as_rotvec()
                return q

            rig._ik[side].solve = solve_pose
            rig.robot._fk[side].fk = lambda q: (np.asarray(q[:3]), R.from_rotvec(q[3:6]).as_quat())
            runner.arms[side].controller = _controller(
                rig.views[side], plugins={"rotation": True, "smooth": True},
                rotate_step_deg=5, smooth_dt_s=0.0,
            )

    def test_unreachable_tilt_prevents_peer_translation_before_either_arm_moves(self):
        for blocked_side in ("left", "right"):
            with self.subTest(side=blocked_side):
                runner, rig, events = _runner()
                runner.arms[blocked_side].controller = _controller(
                    rig.views[blocked_side], plugins={"rotation": True, "smooth": True},
                    rotate_step_deg=5, smooth_dt_s=0.0,
                )
                tokens = {side: "RT_PITCH_FWD" if side == blocked_side else "MV_BACK" for side in rig.sides}
                results = runner._execute(tokens)
                self.assertFalse(any(event[0] == "command" for event in events))
                self.assertTrue(all(result.motion_blocked for result in results.values()))
                self.assertIn(f"{blocked_side}: IK orientation error", results[blocked_side].note)
                np.testing.assert_allclose(results[blocked_side].intended_rotation_vector_rad, [0, -np.radians(5), 0])

    def test_both_arms_tilt_and_log_measured_axes_then_clear_pending_recovery(self):
        runner, rig, events = _runner()
        self.enable_rotation(runner, rig)
        tokens = {"left": "RT_ROLL_LEFT", "right": "RT_PITCH_FWD"}
        results = runner._execute(tokens)
        self.assertTrue(all(not result.motion_blocked for result in results.values()))
        self.assertTrue(any(event[0] == "command" for event in events))
        for side, axis in (("left", [1, 0, 0]), ("right", [0, -1, 0])):
            result = results[side]
            np.testing.assert_allclose(result.post_pose[:3], result.pre_pose[:3], atol=1e-9)
            runner.arms[side].execution_note = "previous move blocked"
            runner._note_blocked_reach(runner.arms[side], result)
            self.assertEqual(runner.arms[side].execution_note, "")
            record = runner._arm_record(side, tokens[side], result, {side: {}}, False, None)
            self.assertAlmostEqual(record["requested_rotation_deg"], 5)
            self.assertAlmostEqual(record["travelled_rotation_deg"], 5)
            np.testing.assert_allclose(record["rotation_axis_world"], axis)

    def test_tilt_mid_ramp_ik_rejection_cancels_both_arms(self):
        runner, rig, events = _runner()
        self.enable_rotation(runner, rig)
        solver = rig._ik["right"]
        solve = solver.solve

        def fail_after_first_waypoint(seed, pos, quat):
            q = solve(seed, pos, quat)
            if len(solver.calls) >= 3:
                q[0] = float("nan")
            return q

        solver.solve = fail_after_first_waypoint
        results = runner._execute({"left": "RT_ROLL_LEFT", "right": "RT_PITCH_FWD"})
        hold_index = next(i for i, event in enumerate(events) if event[0] == "hold")
        self.assertTrue(any(event[0] == "command" for event in events[:hold_index]))
        self.assertFalse(any(event[0] == "command" for event in events[hold_index + 1:]))
        self.assertTrue(all(result.motion_blocked for result in results.values()))

    def test_either_arm_unreachable_prevents_both_ramps_on_repeated_forward(self):
        for blocked_side in ("left", "right"):
            with self.subTest(side=blocked_side):
                runner, rig, events = _runner()
                for side in rig.sides:
                    rig._ik[side].x_limit = 0.1 if side == blocked_side else float("inf")
                for _ in range(2):
                    results = runner._execute({side: "MV_FWD" for side in rig.sides})
                    self.assertEqual([event for event in events if event[0] == "command"], [])
                    for side, result in results.items():
                        self.assertTrue(result.motion_blocked)
                        self.assertIn(blocked_side, result.note)
                        self.assertFalse(result.done)
                        np.testing.assert_allclose(result.intended_delta_m, [0.02, 0.0, 0.0])
                        np.testing.assert_allclose(runner.arms[side].controller.target_pose, rig.ee_pose(side))
                # The next reachable command is allowed, with fresh measured seeds.
                results = runner._execute({side: "MV_BACK" for side in rig.sides})
                self.assertTrue(all(not result.motion_blocked for result in results.values()))
                for side in rig.sides:
                    self.assertAlmostEqual(rig.ee_pose(side)[0], 0.08)

    def test_mid_ramp_rejection_leaves_no_commands_after_shared_hold(self):
        runner, rig, events = _runner()
        solver = rig._ik["right"]
        solver.x_limit = float("inf")
        solve = solver.solve

        def fail_during_ramp(seed, pos, quat):
            q = solve(seed, pos, quat)
            if len(solver.calls) >= 3:  # preflight and first substep passed
                q[0] = float("nan")
            return q

        solver.solve = fail_during_ramp
        results = runner._execute({side: "MV_FWD" for side in rig.sides})
        hold_index = next(i for i, event in enumerate(events) if event[0] == "hold")
        self.assertTrue(any(event[0] == "command" for event in events[:hold_index]))
        self.assertFalse(any(event[0] == "command" for event in events[hold_index + 1:]))
        self.assertTrue(all(result.motion_blocked for result in results.values()))
        for arm in runner.arms.values():
            arm.controller.end_stream()
        self.assertEqual(len(events), hold_index + 1)

    def test_driver_error_releases_peer_preflight_and_preserves_fault(self):
        runner, rig, events = _runner()

        def fail(*args):
            raise RuntimeError("simulated driver failure")

        rig._ik["right"].solve = fail
        with self.assertRaisesRegex(RuntimeError, "simulated driver failure"):
            runner._execute({side: "MV_FWD" for side in rig.sides})
        self.assertFalse(any(event[0] == "command" for event in events))
        self.assertEqual(rig._motion_batch_depth, 0)

    def test_cancelled_grasp_and_gesture_keep_hand_state_and_can_retry(self):
        for token in ("GRASP", "HAND_PINCH", "HAND_OPEN"):
            with self.subTest(token=token):
                runner, rig, _ = _runner()
                controller = _controller(rig.views["left"])
                rig.views["left"].hand_closed = controller.gripper_closed = token == "HAND_OPEN"
                previous = controller.gripper_closed
                calls = []

                def cancelled(side, primitive, timeout_s=None):
                    calls.append(primitive)
                    rig.abort_motion("peer blocked", side="right")
                    return False

                rig.run_gesture = cancelled
                result = controller.step(token)
                self.assertTrue(result.motion_blocked)
                self.assertEqual(controller.gripper_closed, previous)
                self.assertEqual(rig.views["left"].hand_closed, previous)

                def completed(side, primitive, timeout_s=None):
                    calls.append(primitive)
                    return True

                rig.run_gesture = completed
                self.assertFalse(controller.step(token).motion_blocked)
                self.assertEqual(len(calls), 2)
                self.assertEqual(controller.gripper_closed, not previous)
