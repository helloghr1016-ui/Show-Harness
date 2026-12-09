"""Optional world yaw/pitch/roll in the unified Linker policy, using mock hardware only."""
from __future__ import annotations

import math
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation as R

from core.action_units import ROTATE_ATOMS, TILT_ATOMS
from core.config import load_yaml
from core.runners.dual import DualEpisodeRunner, _ArmState
from core.vlm.dual_roles import DualControllerAgent
from interpreters.real_atomic_controller import quat_to_euler
from plugins.rotation import RotationPlugin
from tests.test_linker_controller import FakeArmView, _controller


ROOT = Path(__file__).resolve().parents[1]


class _Client:
    def __init__(self, tokens):
        self.tokens = tokens
        self.schema = None

    def complete_json(self, prompt, *args, schema, **kwargs):
        self.schema = schema
        return SimpleNamespace(raw_text="", payload={"json": self.tokens})

    def complete_text(self, *args, **kwargs):
        return SimpleNamespace(
            raw_text=f"FINAL: LEFT={self.tokens['left']} RIGHT={self.tokens['right']}", payload={}
        )


def _decide(tokens, *, enabled=True, cot=False):
    client = _Client(tokens)
    agent = DualControllerAgent(
        client=client,
        prompt_template=(ROOT / "prompts/controller_dual.txt").read_text(),
        common_context="",
        cot_mode=cot,
        rotation_plugins={
            "right": RotationPlugin(enabled=enabled, world_frame=True, yaw_step_rad=math.radians(5)),
        },
    )
    image = np.zeros((8, 8, 3), dtype=np.uint8)
    decision = agent.decide(
        task="Carry the held object into the tray",
        subgoals={"right": {"motion": "PLACE"}},
        gripper_states={"right": "CLOSED"}, recent_moves={}, previous_directions={},
        recovery_contexts={}, proprios={}, agentview_image=image,
        wrist_left_image=image, wrist_right_image=image,
    )
    return decision, agent, client


class DualRotationTests(unittest.TestCase):
    def test_json_and_cot_offer_and_accept_rotation_on_enabled_arm(self):
        for cot in (False, True):
            for token in ROTATE_ATOMS + TILT_ATOMS:
                with self.subTest(cot=cot, token=token):
                    tokens = {"left": "STILL", "right": token}
                    decision, agent, client = _decide(tokens, cot=cot)
                    self.assertEqual(decision.tokens, tokens)
                    self.assertIn("by 5 degrees", agent.last_prompt)
                    self.assertIn("pitch and roll have no additional accumulated-angle cap", agent.last_prompt)
                    self.assertIn("MV_UP keeps the chosen orientation", agent.last_prompt)
                    if not cot:
                        self.assertIn(token, client.schema["properties"]["right"]["enum"])
                        self.assertNotIn(token, client.schema["properties"]["left"]["enum"])

    def test_disabled_arm_cannot_rotate_in_json_cot_or_malformed_salvage(self):
        for cot in (False, True):
            for token in ROTATE_ATOMS + TILT_ATOMS:
                for tokens, enabled in (
                    ({"left": "STILL", "right": token}, False),
                    ({"left": token, "right": "STILL"}, True),
                ):
                    with self.subTest(cot=cot, tokens=tokens, enabled=enabled):
                        decision, _, _ = _decide(tokens, cot=cot, enabled=enabled)
                        self.assertEqual(decision.tokens, {"left": "STILL", "right": "STILL"})

    def test_all_axes_rotate_in_world_frame_with_fixed_tcp_and_inverse(self):
        for token, inverse, axis in (
            ("ROTATE_CCW", "ROTATE_CW", [0, 0, 1]),
            ("RT_PITCH_FWD", "RT_PITCH_BACK", [0, -1, 0]),
            ("RT_ROLL_LEFT", "RT_ROLL_RIGHT", [1, 0, 0]),
        ):
            with self.subTest(token=token):
                robot = FakeArmView()
                robot.pose[3:] = R.from_euler("xyz", [30, -25, 80], degrees=True).as_quat()
                controller = _controller(robot, plugins={"rotation": True}, rotate_step_deg=5)
                controller.gripper_closed = robot.hand_closed = True
                start = robot.pose.copy()
                result = controller.step(token)
                self.assertFalse(result.motion_blocked, result.note)
                relative = R.from_quat(robot.pose[3:]) * R.from_quat(start[3:]).inv()
                np.testing.assert_allclose(relative.as_rotvec(), np.array(axis) * math.radians(5), atol=1e-9)
                np.testing.assert_allclose(robot.pose[:3], start[:3], atol=1e-9)
                # The whole trajectory keeps the held hand closed.
                self.assertTrue(controller.gripper_closed)
                self.assertEqual(robot.grips, [])
                self.assertFalse(controller.step(inverse).motion_blocked)
                self.assertLess((R.from_quat(robot.pose[3:]) * R.from_quat(start[3:]).inv()).magnitude(), 1e-9)

    def test_pitch_and_roll_direction_names_match_downward_fingertips(self):
        for token, expected_direction in (
            ("RT_PITCH_FWD", [1, 0, 0]), ("RT_PITCH_BACK", [-1, 0, 0]),
            ("RT_ROLL_LEFT", [0, 1, 0]), ("RT_ROLL_RIGHT", [0, -1, 0]),
        ):
            with self.subTest(token=token):
                robot = FakeArmView()
                controller = _controller(robot, plugins={"rotation": True}, rotate_step_deg=5)
                self.assertFalse(controller.step(token).motion_blocked)
                tips = R.from_quat(robot.pose[3:]).apply([0, 0, -1])
                self.assertGreater(float(tips @ expected_direction), 0.08)

    def test_lift_and_translation_keep_combined_tilt(self):
        robot = FakeArmView()
        controller = _controller(robot, plugins={"rotation": True}, rotate_step_deg=5)
        controller.gripper_closed = robot.hand_closed = True
        for token in ("RT_PITCH_FWD", "RT_ROLL_LEFT", "ROTATE_CCW"):
            self.assertFalse(controller.step(token).motion_blocked)
        start = robot.pose.copy()
        for token in ("MV_LEFT", "MV_UP"):
            self.assertFalse(controller.step(token).motion_blocked)
        np.testing.assert_allclose(robot.pose[:3] - start[:3], [0, 0.02, 0.02], atol=1e-9)
        self.assertLess((R.from_quat(robot.pose[3:]) * R.from_quat(start[3:]).inv()).magnitude(), 1e-9)

    def test_pitch_roll_have_no_yaw_budget_and_do_not_consume_it(self):
        for token in TILT_ATOMS:
            with self.subTest(token=token):
                robot = FakeArmView()
                controller = _controller(robot, plugins={"rotation": True}, rotate_step_deg=5, rotate_max_accum_deg=5)
                for _ in range(14):
                    result = controller.step(token)
                    self.assertFalse(result.motion_blocked, result.note)
                self.assertFalse(controller.step("ROTATE_CCW").motion_blocked)
                self.assertTrue(controller.step("ROTATE_CCW").motion_blocked)
                self.assertFalse(controller.step("ROTATE_CW").motion_blocked)

    def test_smooth_rotation_takes_short_arc_across_euler_boundaries(self):
        for euler, token, axis in (
            ([179, 0, 0], "RT_ROLL_LEFT", [1, 0, 0]),
            ([0, 89, 0], "RT_PITCH_BACK", [0, 1, 0]),
            ([0, 0, 179], "ROTATE_CCW", [0, 0, 1]),
        ):
            with self.subTest(euler=euler):
                robot = FakeArmView()
                robot.pose[3:] = R.from_euler("xyz", euler, degrees=True).as_quat()
                start = robot.pose.copy()
                controller = _controller(robot, plugins={"rotation": True, "smooth": True}, rotate_step_deg=5, smooth_dt_s=0)
                result = controller.step(token)
                self.assertFalse(result.motion_blocked, result.note)
                self.assertGreater(len(robot.commands), 2)
                previous_angle = 0
                for pose in robot.commands:
                    np.testing.assert_allclose(pose[:3], start[:3], atol=1e-9)
                    vector = (R.from_quat(pose[3:]) * R.from_quat(start[3:]).inv()).as_rotvec()
                    angle = float(vector @ axis)
                    self.assertGreaterEqual(angle + 1e-9, previous_angle)
                    self.assertLessEqual(angle, math.radians(5) + 1e-9)
                    np.testing.assert_allclose(vector, np.asarray(axis) * angle, atol=1e-9)
                    previous_angle = angle

    def test_floor_checks_endpoint_and_interior_before_any_command_then_allows_lift_retry(self):
        for midpoint_peak in (False, True):
            with self.subTest(midpoint_peak=midpoint_peak):
                robot = FakeArmView()

                def floor(pose):
                    angle = R.from_quat(pose[3:]).as_rotvec()[0]
                    if midpoint_peak:
                        return 0.3401 - 0.4 * (1 - math.cos(angle - math.radians(2.5)))
                    return 0.33 + 0.02 * angle / math.radians(5)

                robot.z_floor_for = floor
                controller = _controller(robot, plugins={"rotation": True}, rotate_step_deg=5)
                pose = robot.pose.copy()
                result = controller.step("RT_ROLL_LEFT")
                self.assertTrue(result.motion_blocked)
                self.assertIn("rotation clearance blocked", result.note)
                self.assertEqual(robot.commands, [])
                np.testing.assert_allclose(robot.pose, pose)
                self.assertFalse(controller.step("MV_UP").motion_blocked)
                self.assertFalse(controller.step("RT_ROLL_LEFT").motion_blocked)

    def test_wrong_axis_cannot_clear_pending_block_and_feedback_records_angles(self):
        robot = FakeArmView()
        update = robot.update_desired_ee_pose

        def wrong_axis(pose):
            update(pose)
            robot.pose[3:] = R.from_euler("z", 5, degrees=True).as_quat()

        robot.update_desired_ee_pose = wrong_axis
        controller = _controller(robot, plugins={"rotation": True}, rotate_step_deg=5)
        result = controller.step("RT_PITCH_FWD")
        self.assertTrue(result.motion_blocked)
        self.assertIn("no measured rotation along requested axis", result.note)
        runner = DualEpisodeRunner.__new__(DualEpisodeRunner)
        arm = _ArmState(controller=controller, recovery_plugin=None)
        runner._note_blocked_reach(arm, result)
        self.assertIn("requested 5.00 deg, measured 0.00 deg", arm.execution_note)
        result.motion_blocked = False  # signed progress independently rejects wrong-axis motion
        self.assertFalse(runner._motion_made_progress(result))

    def test_partial_rotation_and_tcp_drift_are_reported_as_blocked(self):
        for failure in ("partial", "drift"):
            with self.subTest(failure=failure):
                robot = FakeArmView()
                update = robot.update_desired_ee_pose

                def incomplete(pose):
                    update(pose)
                    if failure == "partial":
                        robot.pose[3:] = R.from_euler("x", 1, degrees=True).as_quat()
                    else:
                        robot.pose[0] += 0.003

                robot.update_desired_ee_pose = incomplete
                controller = _controller(robot, plugins={"rotation": True}, rotate_step_deg=5)
                result = controller.step("RT_ROLL_LEFT")
                self.assertTrue(result.motion_blocked)
                self.assertIn("orientation error" if failure == "partial" else "TCP drift", result.note)

    def test_disabled_plugin_rejects_pitch_roll_without_commands(self):
        robot = FakeArmView()
        controller = _controller(robot, plugins={"rotation": False})
        self.assertTrue(controller.step("RT_PITCH_FWD").motion_blocked)
        self.assertEqual(robot.commands, [])

    def test_world_yaw_keeps_tcp_and_translation_frame_and_does_not_unrotate_on_lift(self):
        for token, sign in (("ROTATE_CCW", 1), ("ROTATE_CW", -1)):
            with self.subTest(token=token):
                robot = FakeArmView()
                controller = _controller(robot, plugins={"rotation": True}, rotate_step_deg=5)
                controller.gripper_closed = robot.hand_closed = True
                start = robot.pose.copy()
                result = controller.step(token)
                self.assertFalse(result.motion_blocked)
                np.testing.assert_allclose(robot.pose[:3], start[:3], atol=1e-9)
                expected_yaw = sign * math.radians(5)
                self.assertAlmostEqual(quat_to_euler(robot.pose[3:])[2], expected_yaw)
                controller.step("MV_LEFT")
                np.testing.assert_allclose(robot.pose[:3] - start[:3], [0, 0.02, 0], atol=1e-9)
                result = controller.step("MV_UP")
                self.assertEqual(result.kind, "move")
                self.assertGreater(robot.pose[2], start[2])
                self.assertAlmostEqual(quat_to_euler(robot.pose[3:])[2], expected_yaw)

    def test_soft_yaw_limit_reports_block_instead_of_successful_noop(self):
        robot = FakeArmView()
        controller = _controller(
            robot, plugins={"rotation": True}, rotate_step_deg=5, rotate_max_accum_deg=5
        )
        self.assertFalse(controller.step("ROTATE_CCW").motion_blocked)
        pose = robot.pose.copy()
        result = controller.step("ROTATE_CCW")
        self.assertTrue(result.motion_blocked)
        self.assertIn("accumulated yaw limit", result.note)
        np.testing.assert_allclose(robot.pose, pose)

    def test_no_measured_rotation_reports_block(self):
        robot = FakeArmView()
        robot.follow_commands = False
        controller = _controller(robot, plugins={"rotation": True}, rotate_step_deg=5)
        result = controller.step("ROTATE_CCW")
        self.assertTrue(result.motion_blocked)
        self.assertIn("no measured rotation", result.note)
        np.testing.assert_allclose(controller.target_pose, robot.pose)

    def test_yaw_accounting_does_not_hide_driver_fault_when_feedback_also_fails(self):
        robot = FakeArmView()
        controller = _controller(robot, plugins={"rotation": True}, rotate_step_deg=5)

        def unavailable():
            raise RuntimeError("feedback lost")

        def fail(pose):
            robot.get_ee_pose = unavailable
            raise RuntimeError("original command failure")

        robot.update_desired_ee_pose = fail
        with self.assertRaisesRegex(RuntimeError, "original command failure"):
            controller.step("ROTATE_CCW")

    def test_legacy_rotation_plugin_still_compensates_and_realigns(self):
        plugin = RotationPlugin(enabled=True)
        self.assertEqual(plugin.action_tokens(), ROTATE_ATOMS)
        np.testing.assert_allclose(plugin.compensate_move([1, 0, 0], math.pi / 2), [0, 1, 0], atol=1e-9)
        self.assertAlmostEqual(plugin.realign_delta_yaw(0.1), -0.1)

    def test_pick_place_config_enables_small_world_rotation(self):
        cfg = load_yaml(ROOT / "configs/robot_linker_pick_place.yaml")
        self.assertTrue(cfg["plugins"]["rotation"])
        self.assertEqual(cfg["rotate_step_deg"], 5.0)
        self.assertEqual(cfg["rotate_max_accum_deg"], 30.0)


if __name__ == "__main__":
    unittest.main()
