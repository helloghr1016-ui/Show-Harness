"""A completed Linker hand pose is command feedback, not proof of object retention."""
from __future__ import annotations

import threading
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from core.linker.dual_session import DualLinkerSession
from core.linker.linker_interface import MotionBlockedError
from interpreters.linker_atomic_controller import LinkerAtomicController
from interpreters.real_atomic_controller import AtomicStepResult
from plugins.gesture import GesturePlugin
from plugins.proprioception import ProprioceptionPlugin
from tests.test_dual_motion_feedback import _Arm, _Session, _runner
from tests.test_linker_controller import _controller
from tests.test_linker_motion_guard import _rig


GRASP_POSE = "named_pose:grasp_durian"
RELEASE_POSE = "named_pose:release_durian"


def _feedback(command="CLOSED", status="completed", primitive=GRASP_POSE):
    return {
        "gripper_state_source": "hand_gesture",
        "gripper_command_name": command,
        "hand_primitive": primitive,
        "hand_action_status": status,
        "object_grasp_state": "unverified",
    }


class _HandArm(_Arm):
    gripper_state_source = "hand_gesture"
    gripper_close_threshold_m = 0.04

    def __init__(self):
        super().__init__()
        self.feedback = _feedback("UNKNOWN", "unknown", "")
        self.width = 0.001
        self.robot = SimpleNamespace(hand_feedback=self.hand_feedback)

    def hand_feedback(self):
        return dict(self.feedback)

    def step(self, token, motion_frame=None):
        result = super().step(token, motion_frame=motion_frame)
        if token in ("GRASP", "RELEASE"):
            self.gripper_closed = token == "GRASP"
            self.feedback = _feedback(
                "CLOSED" if self.gripper_closed else "OPEN",
                primitive=GRASP_POSE if self.gripper_closed else RELEASE_POSE,
            )
            # Neither number is a jaw separation: the release can also read below 40 mm.
            self.width = 0.04973 if self.gripper_closed else 0.001
        result.gripper_closed = self.gripper_closed
        result.done = token == "DONE"
        return result


class _HandSession(_Session):
    def get_observation(self):
        obs = super().get_observation()
        for side, arm in self.controllers.items():
            obs[side]["gripper_width"] = arm.width
            obs[side]["hand_feedback"] = arm.hand_feedback()
        return obs


def _hand_runner(replies, *, cap=10, memory=False):
    runner, client, logger = _runner(replies, recovery=None, memory=memory, cap=cap)
    controllers = {side: _HandArm() for side in runner.arms}
    for side, controller in controllers.items():
        runner.arms[side].controller = controller
    runner.session = _HandSession(controllers)
    runner.agent.table_heights = {side: 0.0 for side in controllers}
    return runner, client, logger


def _right_block(prompt):
    return prompt.split("RIGHT ARM (RIGHT Wrist)", 1)[1].split("DIRECTION", 1)[0]


def _real_hand_stack(width=0.04973):
    rig = _rig()
    rig.config.grasp_gesture = GRASP_POSE
    rig.config.release_gesture = RELEASE_POSE
    rig.run_gesture = Mock(return_value=True)
    rig.gesture_settle_status = Mock(return_value="settled")
    controllers = {}
    for side, view in rig.views.items():
        view.get_gripper_position = lambda: np.array([width])
        controllers[side] = _controller(
            view, gestures={"HAND_FIST": {"primitive": "fist", "closes": True}},
        )
    session = DualLinkerSession.__new__(DualLinkerSession)
    session.rig = rig
    session.robots = rig.views
    session._connected = True
    session._obs_lock = threading.Lock()
    session._frame = Mock(return_value=np.zeros((8, 8, 3), dtype=np.uint8))
    return rig, controllers, session


class LinkerHandFeedbackTests(unittest.TestCase):
    def assert_unverified(self, feedback):
        self.assertEqual(feedback["gripper_state_source"], "hand_gesture")
        self.assertEqual(feedback["object_grasp_state"], "unverified")

    def test_view_reports_completed_pose_without_claiming_object_retention(self):
        rig = _rig()
        rig.config.grasp_gesture = GRASP_POSE
        rig.config.release_gesture = RELEASE_POSE
        rig.run_gesture = Mock(return_value=True)
        rig.gesture_settle_status = Mock(return_value="settled")
        view = rig.views["right"]
        self.assertEqual(view.hand_feedback()["gripper_command_name"], "UNKNOWN")
        self.assertEqual(view.hand_feedback()["hand_action_status"], "unknown")
        for close, command, primitive in (
            (True, "CLOSED", GRASP_POSE), (False, "OPEN", RELEASE_POSE),
        ):
            with self.subTest(close=close):
                view.control_gripper(close)
                feedback = view.hand_feedback()
                self.assert_unverified(feedback)
                self.assertEqual(feedback["gripper_command_name"], command)
                self.assertEqual(feedback["hand_action_status"], "completed")
                self.assertEqual(feedback["hand_primitive"], primitive)
                self.assertEqual(rig.run_gesture.call_args.args, ("right", primitive))
        self.assertEqual(LinkerAtomicController.gripper_state_source, "hand_gesture")

    def test_failed_hand_action_does_not_report_completion_or_a_new_command_state(self):
        for failure, status, error in (
            (False, "blocked", MotionBlockedError),
            (RuntimeError("mock hand failure"), "error", RuntimeError),
        ):
            with self.subTest(status=status):
                rig = _rig()
                rig.config.grasp_gesture = GRASP_POSE
                rig.run_gesture = Mock(return_value=True)
                rig.gesture_settle_status = Mock(return_value="settled")
                view = rig.views["right"]
                view.control_gripper(False)
                if isinstance(failure, Exception):
                    rig.run_gesture.side_effect = failure
                else:
                    rig.run_gesture.return_value = failure
                with self.assertRaises(error):
                    view.control_gripper(True)
                feedback = view.hand_feedback()
                self.assert_unverified(feedback)
                self.assertEqual(feedback["hand_action_status"], status)
                self.assertNotEqual(feedback["gripper_command_name"], "CLOSED")
                self.assertEqual(feedback["hand_primitive"], GRASP_POSE)

    def test_session_preserves_feedback_in_dual_and_single_arm_observations(self):
        session = DualLinkerSession.__new__(DualLinkerSession)
        session._connected = True
        session._obs_lock = threading.Lock()
        session._frame = Mock(return_value=np.zeros((8, 8, 3), dtype=np.uint8))
        session.robots = {
            side: SimpleNamespace(
                get_ee_pose=lambda: np.array([0.4, 0.2, 0.3, 0.0, 0.0, 0.0, 1.0]),
                get_gripper_position=lambda: np.array([0.04973]),
                hand_feedback=_feedback,
            )
            for side in ("left", "right")
        }
        dual = session.get_observation()
        for observation in (
            dual["right"], session.get_arm_observation("right"),
            session.arm_observation(dual, "right"),
        ):
            self.assertEqual(observation["hand_feedback"], _feedback())
            self.assertAlmostEqual(observation["gripper_width"], 0.04973)

    def test_4973mm_grasp_feedback_reaches_prompt_with_optional_plugins_off_or_on(self):
        for proprio in (None, False, True):
            for memory in (False, True):
                for gesture in (False, True):
                    with self.subTest(proprio=proprio, memory=memory, gesture=gesture):
                        runner, client, _ = _hand_runner(
                            [{"left": "STILL", "right": "GRASP"},
                             {"left": "STILL", "right": "STILL"}],
                            memory=memory,
                        )
                        runner.agent.proprio_plugin = (
                            None if proprio is None else ProprioceptionPlugin(enabled=proprio)
                        )
                        runner.agent.gesture_plugin = GesturePlugin.from_config(
                            {"gestures": {"HAND_CUSTOM": {"primitive": GRASP_POSE, "closes": True}}},
                            enabled=gesture,
                        )
                        runner.run()
                        block = _right_block(client.prompts[1])
                        self.assertIn("Grasp gesture completed", block)
                        self.assertIn(GRASP_POSE, block)
                        self.assertIn("unverified", block.lower())
                        for misleading in (
                            "Gripper now: OPEN", "fingers 5.0 cm apart",
                            "Holding an object", "MV_DOWN first",
                        ):
                            self.assertNotIn(misleading, block)
                        obs = runner.session.get_observation()
                        proprio_data = runner._proprio("right", obs)
                        self.assertNotIn("gripper_width", proprio_data)
                        self.assertEqual(runner._observed_gripper_state("right", obs), "CLOSED")

    def test_release_pose_reports_release_even_when_pseudo_width_is_small(self):
        runner, client, _ = _hand_runner(
            [{"left": "STILL", "right": "GRASP"},
             {"left": "STILL", "right": "RELEASE"},
             {"left": "STILL", "right": "STILL"}]
        )
        runner.run()
        block = _right_block(client.prompts[2])
        self.assertIn("Release gesture completed", block)
        self.assertIn(RELEASE_POSE, block)
        self.assertIn("unverified", block.lower())
        self.assertNotIn("Grasp gesture completed", block)
        obs = runner.session.get_observation()
        self.assertEqual(runner._observed_gripper_state("right", obs), "OPEN")

    def test_unknown_or_failed_feedback_never_claims_a_completed_grasp(self):
        for status in ("unknown", "blocked", "error", "unsettled"):
            with self.subTest(status=status):
                runner, client, _ = _hand_runner([{"left": "STILL", "right": "STILL"}])
                obs = runner.session.get_observation()
                obs["right"]["hand_feedback"] = _feedback("UNKNOWN", status)
                # Exercise real prompt assembly without the rollout's initial RELEASE.
                runner.agent.decide(
                    task="Pick up the durian",
                    subgoals={side: {"motion": "GRASP", "target": "durian"} for side in runner.arms},
                    gripper_states={side: runner._observed_gripper_state(side, obs) for side in runner.arms},
                    recent_moves={}, previous_directions={}, recovery_contexts={},
                    proprios={side: runner._proprio(side, obs) for side in runner.arms},
                    agentview_image=obs["agentview"],
                    wrist_left_image=obs["wrist_left"], wrist_right_image=obs["wrist_right"],
                )
                block = _right_block(client.prompts[0])
                expected_status = "ended without settling" if status == "unsettled" else status
                self.assertIn(expected_status, block.lower())
                self.assertIn("unverified", block.lower())
                self.assertNotIn("gesture completed", block.lower())
                self.assertNotIn("Holding an object", block)
                self.assertEqual(runner._observed_gripper_state("right", obs), "UNKNOWN")
                if status == "unsettled":
                    self.assertIn("does not distinguish object contact from an obstruction", block)

    def test_ordinary_jaw_gripper_retains_measured_width_classification(self):
        runner, _, _ = _runner([])
        obs = runner.session.get_observation()
        runner.arms["right"].controller.gripper_close_threshold_m = 0.04
        obs["right"]["gripper_width"] = 0.04973
        self.assertEqual(runner._observed_gripper_state("right", obs), "OPEN")
        self.assertAlmostEqual(runner._proprio("right", obs)["gripper_width"], 0.04973)
        obs["right"]["gripper_width"] = 0.02
        self.assertEqual(runner._observed_gripper_state("right", obs), "CLOSED")

    def test_missing_hand_feedback_does_not_fall_back_to_pseudo_width(self):
        runner, _, _ = _hand_runner([])
        obs = runner.session.get_observation()
        del obs["right"]["hand_feedback"]
        for width in (0.0, 0.04973, 0.08):
            with self.subTest(width=width):
                obs["right"]["gripper_width"] = width
                self.assertEqual(runner._observed_gripper_state("right", obs), "UNKNOWN")
                proprio = runner._proprio("right", obs)
                self.assertNotIn("gripper_width", proprio)
                self.assertEqual(proprio["hand_action_status"], "unknown")
                self.assertEqual(proprio["object_grasp_state"], "unverified")

    def test_unknown_initial_hand_executes_first_command_at_any_pseudo_width(self):
        for width in (0.001, 0.08):
            for token, primitive in (("GRASP", GRASP_POSE), ("RELEASE", RELEASE_POSE)):
                with self.subTest(width=width, token=token):
                    rig, controllers, _ = _real_hand_stack(width)
                    controller = controllers["right"]
                    self.assertIsNone(controller.gripper_closed)
                    result = controller.step(token)
                    self.assertFalse(result.motion_blocked)
                    self.assertNotIn("noop", result.note)
                    self.assertEqual(rig.run_gesture.call_count, 1)
                    self.assertEqual(rig.run_gesture.call_args.args, ("right", primitive))
                    feedback = rig.views["right"].hand_feedback()
                    self.assertEqual(feedback["hand_primitive"], primitive)
                    self.assertEqual(feedback["hand_action_status"], "completed")
                    self.assert_unverified(feedback)

    def test_different_closing_primitive_is_not_treated_as_repeated_grasp(self):
        rig, controllers, _ = _real_hand_stack()
        controller = controllers["right"]
        controller.step("HAND_FIST")
        self.assertTrue(controller.gripper_closed)
        result = controller.step("GRASP")
        self.assertFalse(result.motion_blocked)
        self.assertNotIn("noop", result.note)
        self.assertEqual(
            [call.args for call in rig.run_gesture.call_args_list],
            [("right", "fist"), ("right", GRASP_POSE)],
        )
        self.assertEqual(rig.views["right"].hand_feedback()["hand_primitive"], GRASP_POSE)

    def test_unsettled_open_retries_after_sync_and_completed_open_is_deduplicated(self):
        rig, controllers, _ = _real_hand_stack()
        controller = controllers["right"]
        rig.gesture_settle_status.return_value = "settle_timeout"
        controller.step("RELEASE")
        self.assertEqual(rig.views["right"].hand_feedback()["hand_action_status"], "unsettled")
        controller.sync_from_robot()
        rig.gesture_settle_status.return_value = "settled"
        result = controller.step("RELEASE")
        self.assertFalse(result.motion_blocked)
        self.assertNotIn("noop", result.note)
        self.assertEqual(rig.run_gesture.call_count, 2)
        self.assertEqual(rig.views["right"].hand_feedback()["gripper_command_name"], "OPEN")
        controller.sync_from_robot()
        self.assertIn("noop", controller.step("RELEASE").note)
        self.assertEqual(rig.run_gesture.call_count, 2)

    def test_unsettled_close_is_not_replayed_because_it_may_be_contact(self):
        rig, controllers, _ = _real_hand_stack()
        controller = controllers["right"]
        rig.gesture_settle_status.return_value = "settle_timeout"
        controller.step("GRASP")
        controller.sync_from_robot()
        self.assertIn("noop", controller.step("GRASP").note)
        self.assertEqual(rig.run_gesture.call_count, 1)
        self.assertEqual(rig.views["right"].hand_feedback()["gripper_command_name"], "UNKNOWN")

    def test_shared_motion_failure_supersedes_a_hand_prerequisite(self):
        _, controllers, _ = _real_hand_stack()
        result = AtomicStepResult(
            token="ADAPTIVE_GRASP", kind="skill", motion_blocked=True, blocked_condition="hand_open",
        )
        controllers["right"].mark_motion_blocked(result, "peer IK rejection")
        self.assertEqual(result.blocked_condition, "motion")
        self.assertIn("peer IK rejection", result.note)

    def test_failed_change_of_closing_pose_keeps_prior_command_and_can_retry(self):
        rig, controllers, _ = _real_hand_stack()
        controller = controllers["right"]
        controller.step("HAND_FIST")
        rig.run_gesture.return_value = False
        result = controller.step("GRASP")
        self.assertTrue(result.motion_blocked)
        self.assertIs(controller.gripper_closed, True)
        self.assertIs(rig.views["right"].hand_closed, True)
        self.assertEqual(rig.views["right"].hand_feedback()["hand_action_status"], "blocked")
        rig.run_gesture.return_value = True
        retried = controller.step("GRASP")
        self.assertFalse(retried.motion_blocked)
        self.assertNotIn("noop", retried.note)
        self.assertEqual(
            [call.args for call in rig.run_gesture.call_args_list],
            [("right", "fist"), ("right", GRASP_POSE), ("right", GRASP_POSE)],
        )

    def test_repeated_grasp_is_logged_as_noop_without_replaying_the_pose(self):
        for memory in (False, True):
            with self.subTest(memory=memory):
                runner, client, logger = _runner(
                    [{"left": "STILL", "right": token} for token in ("GRASP", "GRASP", "STILL")],
                    recovery=None, memory=memory,
                )
                rig, controllers, session = _real_hand_stack()
                for side, controller in controllers.items():
                    runner.arms[side].controller = controller
                runner.session = session
                runner.run()
                grasp_calls = [
                    call for call in rig.run_gesture.call_args_list
                    if call.args == ("right", GRASP_POSE)
                ]
                self.assertEqual(len(grasp_calls), 1)
                self.assertEqual(runner.arms["right"].recent_moves[:2], ["GRASP(noop)", "GRASP"])
                self.assertFalse(logger.records[0]["right"].get("hand_action_noop", False))
                record = logger.records[1]["right"]
                self.assertTrue(record["hand_action_noop"])
                self.assertEqual(record["hand_feedback"]["hand_primitive"], GRASP_POSE)
                self.assertNotIn("done", record)
                prompt = _right_block(client.prompts[2]).lower()
                self.assertIn("noop", prompt)
                self.assertIn("no new hand action was executed", prompt)

    def test_completed_grasp_does_not_advance_until_explicit_done(self):
        for actions, expected_index in ((["GRASP", "STILL"], 0), (["GRASP", "DONE"], 1)):
            with self.subTest(actions=actions):
                runner, _, logger = _hand_runner([{"left": "STILL", "right": action} for action in actions])
                runner.run()
                self.assertEqual(runner.arms["right"].index, expected_index)
                self.assertNotIn("done", logger.records[0]["right"])

    def test_unverified_grasp_cap_fails_without_lift_or_homing(self):
        runner, client, logger = _hand_runner(
            [{"left": "STILL", "right": "GRASP"},
             {"left": "STILL", "right": "MV_UP"}], cap=1,
        )
        homes = []
        runner.home_arm = homes.append
        result = runner.run()
        self.assertFalse(result.success)
        self.assertIn("grasp_unverified_stage_cap_exceeded", result.end_reason)
        self.assertIn("grasp_unverified_stage_cap_exceeded", logger.summary["end_reason"])
        self.assertEqual(runner.arms["right"].index, 0)
        self.assertFalse(runner.arms["right"].finished)
        self.assertNotIn("MV_UP", runner.arms["right"].controller.calls)
        self.assertEqual(len(client.prompts), 1)
        self.assertEqual(homes, [])

    def test_log_separates_completed_hand_action_from_unverified_object_grasp(self):
        runner, _, logger = _hand_runner([{"left": "STILL", "right": "GRASP"}])
        runner.run()
        record = logger.records[0]["right"]
        feedback = record["hand_feedback"]
        self.assertEqual(feedback, _feedback())
        self.assertEqual(record["grip"], "CLOSED")
        self.assertEqual(record["w_kind"], "pseudo_before_action")
        self.assertAlmostEqual(record["w"], 0.001)
        self.assertNotIn("done", record)


if __name__ == "__main__":
    unittest.main()
