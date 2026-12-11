"""Blocked moves remain visible to the dual policy without optional plugins."""
from __future__ import annotations

import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from core.runners.dual import DualEpisodeRunner
from core.v0_types import Subgoal, V0Config
from core.vlm.dual_roles import DualControllerAgent
from plugins.mem_text import MemTextPlugin
from plugins.recovery import RecoveryPlugin


class _Arm:
    z_floor_m = None

    def __init__(self, blocked: bool = False, claim_done: bool = False) -> None:
        self.blocked = blocked
        self.claim_done = claim_done
        self.gripper_closed = False
        self.pose = np.array([0.4, 0.2, 0.3, 0.0, 0.0, 0.0, 1.0])
        self.calls: list[str] = []

    def step(self, token, motion_frame=None):
        self.calls.append(token)
        before = self.pose.copy()
        delta = np.zeros(3)
        if token in ("MV_FWD", "MV_BACK"):
            delta[0] = 0.02 if token == "MV_FWD" else -0.02
        blocked = self.blocked and token == "MV_FWD"
        if blocked:
            # Include lateral drift: forward progress must be a projection, not norm.
            self.pose[:3] += [0.001, 0.003, 0.0]
        else:
            self.pose[:3] += delta
        return SimpleNamespace(
            token=token,
            kind="move" if np.any(delta) else "gripper",
            done=blocked and self.claim_done,
            motion_blocked=blocked,
            note="IK target unreachable; dual motion cancelled" if blocked else "",
            intended_delta_m=delta,
            pre_pose=before,
            post_pose=self.pose.copy(),
            target_pose=self.pose.copy(),
            gripper_closed=False,
            grasp_empty=False,
        )


class _Session:
    def __init__(self, controllers) -> None:
        self.controllers = controllers
        self.image = np.zeros((8, 8, 3), dtype=np.uint8)

    def get_observation(self):
        return {
            "agentview": self.image,
            "wrist_left": self.image,
            "wrist_right": self.image,
            **{
                side: {"ee_pose": arm.pose.copy(), "gripper_width": 0.08}
                for side, arm in self.controllers.items()
            },
        }


class _Planner:
    def plan(self, *args, **kwargs):
        return {
            side: [
                Subgoal("grasp", "hem", "corner", "GRASP", "Pinch corner", "Corner held"),
                Subgoal("lift", "hem", "corner", "LIFT", "Lift corner", "Corner lifted"),
            ]
            for side in ("left", "right")
        }, "mock plan"


class _Client:
    def __init__(self, replies) -> None:
        self.replies = iter(replies)
        self.prompts: list[str] = []

    def complete_json(self, prompt, *args, **kwargs):
        self.prompts.append(prompt)
        reply = next(self.replies)
        if isinstance(reply, Exception):
            raise reply
        return SimpleNamespace(raw_text="", payload={"json": {**reply, "reasoning": ""}})


class _Logger:
    run_dir = Path("/tmp/mock-dual-motion-feedback")

    def __init__(self) -> None:
        self.records: list[dict] = []
        self.summary = {}

    def write_plan(self, value):
        pass

    def log_step(self, *, record, **kwargs):
        self.records.append(record)

    def close(self, **kwargs):
        return self.run_dir / "rollout_failure.mp4"

    def write_summary(self, value):
        self.summary = value


def _runner(replies, *, recovery=False, memory=True, cap=10, claim_done=False):
    controllers = {"left": _Arm(), "right": _Arm(blocked=True, claim_done=claim_done)}
    client = _Client(replies)
    agent = DualControllerAgent(
        client=client,
        prompt_template=(Path(__file__).resolve().parents[1] / "prompts/controller_dual.txt").read_text(),
        common_context="",
        mem_text_plugin=MemTextPlugin(memory),
    )
    logger = _Logger()
    runner = DualEpisodeRunner(
        session=_Session(controllers),
        controllers=controllers,
        planner=_Planner(),
        controller_agent=agent,
        logger=logger,
        config=V0Config(cap, 0, 1.0, controller_prompt_log_every=0),
        task="Fold the shirt",
        max_steps=len(replies),
        loop_period_s=0.0,
        debug=False,
        recovery_tools=(
            {side: RecoveryPlugin(enabled=recovery) for side in controllers}
            if recovery is not None else None
        ),
    )
    return runner, client, logger


class DualMotionFeedbackTests(unittest.TestCase):
    def test_driver_fault_keeps_diagnostics_and_original_error(self):
        for snapshot_fails in (False, True):
            with self.subTest(snapshot_fails=snapshot_fails):
                runner, _, logger = _runner([])
                diagnostics = {"validation_history": [{"reason": "timeout", "scope": "validation_chain"}]}
                snapshot = Mock(return_value=diagnostics)
                if snapshot_fails:
                    snapshot.side_effect = ValueError("snapshot unavailable")
                runner.session.rig = SimpleNamespace(motion_diagnostics=snapshot)
                fault = RuntimeError("driver safety timeout")
                runner._execute = Mock(side_effect=fault)
                with self.assertRaises(RuntimeError) as raised:
                    runner.run()
                self.assertIs(raised.exception, fault)
                self.assertEqual(logger.summary["end_reason"], "error: RuntimeError: driver safety timeout")
                if snapshot_fails:
                    self.assertEqual(
                        logger.summary["motion_diagnostics"], {"error": "ValueError: snapshot unavailable"}
                    )
                else:
                    self.assertEqual(logger.summary["motion_diagnostics"], diagnostics)

    def test_blocked_initial_release_stops_before_planning_and_finalizes_log(self):
        runner, client, logger = _runner([{"left": "STILL", "right": "STILL"}])
        runner.planner.plan = Mock(side_effect=AssertionError("planner must not run"))
        step = runner.arms["right"].controller.step

        def blocked_release(token, **kwargs):
            result = step(token, **kwargs)
            result.motion_blocked = True
            result.note = "hand prelift unreachable"
            return result

        runner.arms["right"].controller.step = blocked_release
        logger.close = Mock(wraps=logger.close)
        with self.assertRaisesRegex(RuntimeError, "Initial RELEASE blocked: right: hand prelift unreachable"):
            runner.run()
        runner.planner.plan.assert_not_called()
        logger.close.assert_called_once()
        self.assertEqual(client.prompts, [])
        self.assertEqual(logger.summary["end_reason"], "initial_release_blocked")
        self.assertEqual(logger.summary["steps"], 0)
        self.assertFalse(logger.summary["success"])

    def test_blocked_result_reaches_actual_prompt_without_optional_plugins(self):
        for recovery in (None, False):
            for memory in (False, True):
                with self.subTest(recovery=recovery, memory=memory):
                    runner, client, logger = _runner(
                        [
                            {"left": "STILL", "right": "MV_FWD"},
                            {"left": "STILL", "right": "STILL"},
                        ],
                        recovery=recovery,
                        memory=memory,
                    )
                    runner.run()
                    prompt = client.prompts[1]
                    self.assertIn("Execution feedback (RIGHT)", prompt)
                    self.assertNotIn("Execution feedback (LEFT)", prompt)
                    self.assertIn("MV_FWD blocked", prompt)
                    self.assertIn("requested 20.0 mm", prompt)
                    self.assertIn("measured 1.0 mm along", prompt)
                    self.assertIn("IK target unreachable", prompt)
                    right = runner.arms["right"]
                    self.assertIsNone(right.current_direction)
                    self.assertIn("MV_FWD(blocked)", right.recent_moves)
                    self.assertEqual(right.index, 0)
                    record = logger.records[0]["right"]
                    self.assertTrue(record["motion_blocked"])
                    self.assertAlmostEqual(record["requested_m"], 0.02)
                    self.assertAlmostEqual(record["travelled_m"], 0.001)
                    self.assertIn("IK target unreachable", record["blocked_reason"])

    def test_malformed_response_does_not_repeat_blocked_direction(self):
        runner, _, logger = _runner(
            [{"left": "STILL", "right": "MV_FWD"}, RuntimeError("malformed output")]
        )
        runner.run()
        self.assertEqual(runner.arms["right"].controller.calls, ["RELEASE", "MV_FWD"])
        self.assertEqual(logger.records[1]["right"]["act"], "STILL")

    def test_successful_recovery_move_clears_feedback_and_restores_fallback(self):
        runner, client, _ = _runner(
            [
                {"left": "STILL", "right": "MV_FWD"},
                {"left": "STILL", "right": "MV_BACK"},
                {"left": "STILL", "right": "STILL"},
            ]
        )
        runner.run()
        self.assertIn("Execution feedback (RIGHT)", client.prompts[1])
        self.assertNotIn("Execution feedback (RIGHT)", client.prompts[2])
        self.assertEqual(runner.arms["right"].current_direction, "MV_BACK")
        self.assertEqual(runner.arms["right"].blocked_steps, 0)

    def test_limit_details_reach_model_and_log_through_real_execution(self):
        from tests.test_linker_dual_motion import _runner as hardware_runner

        execution, _, _ = hardware_runner()
        results = execution._execute({"left": "STILL", "right": "MV_FWD"})
        runner, client, logger = _runner(
            [{"left": "STILL", "right": "MV_FWD"}, {"left": "STILL", "right": "STILL"}],
            memory=False, recovery=None,
        )
        runner.arms["right"].controller.step = Mock(return_value=results["right"])
        # Initial RELEASE is unrelated to the simulated blocked move.
        original_execute = runner._execute
        runner._execute = lambda tokens, *args: (
            {} if tokens.get("right") == "RELEASE" else original_execute(tokens, *args)
        )
        runner.run()
        for text in (client.prompts[1], logger.records[0]["right"]["blocked_reason"]):
            self.assertIn("joint_0 upper limit 0.1000 rad", text)
            self.assertIn("measured 0.1000 rad, remaining 0.0000 rad", text)
        self.assertIn("retreat opposite the blocked", client.prompts[1])
        self.assertIn("3 recovery decisions remain", client.prompts[1])

    def test_still_repeated_block_and_done_exhaust_recovery_budget_without_homing(self):
        for retry in ("STILL", "MV_FWD", "DONE", "GRASP"):
            with self.subTest(retry=retry):
                runner, client, logger = _runner(
                    [{"left": "STILL", "right": "MV_FWD"}]
                    + [{"left": "STILL", "right": retry}] * 6,
                    cap=40,
                )
                runner.home_arm = Mock()
                result = runner.run()
                self.assertEqual(result.end_reason, "right: motion_blocked_needs_intervention")
                self.assertEqual(result.steps, 4)
                self.assertEqual(len(client.prompts), 4)
                self.assertIn("1 recovery decisions remain", client.prompts[-1])
                self.assertEqual(logger.records[-1]["right"]["blocked_steps"], 4)
                self.assertIn("IK target unreachable", logger.records[-1]["right"]["unresolved_motion"])
                self.assertEqual(logger.summary["unresolved_motion"]["right"]["blocked_steps"], 4)
                self.assertNotIn("done", logger.records[-1]["right"])
                self.assertEqual(runner.arms["right"].index, 0)
                runner.home_arm.assert_not_called()
                self.assertEqual(runner.arms["right"].controller.calls.count("RELEASE"), 1)

    def test_progressing_peer_does_not_exhaust_waiting_arms_recovery_budget(self):
        runner, _, logger = _runner(
            [{"left": "STILL", "right": "MV_FWD"}]
            + [{"left": "MV_BACK", "right": "STILL"}] * 5
        )
        result = runner.run()
        self.assertEqual(result.end_reason, "max_steps_exceeded")
        self.assertEqual(logger.records[-1]["right"]["blocked_steps"], 0)
        self.assertTrue(runner.arms["right"].execution_note)

    def test_retreat_on_last_recovery_decision_resumes_normal_control(self):
        runner, client, logger = _runner(
            [{"left": "STILL", "right": "MV_FWD"}]
            + [{"left": "STILL", "right": "STILL"}] * 2
            + [{"left": "STILL", "right": "MV_BACK"}]
            + [{"left": "STILL", "right": "STILL"}] * 5
        )
        result = runner.run()
        self.assertEqual(result.steps, 9)
        self.assertEqual(result.end_reason, "max_steps_exceeded")
        self.assertNotIn("Execution feedback (RIGHT)", client.prompts[4])
        self.assertEqual(logger.summary["unresolved_motion"], {})

    def test_reported_success_without_measured_progress_does_not_clear_block(self):
        runner, _, _ = _runner(
            [{"left": "STILL", "right": "MV_FWD"}]
            + [{"left": "STILL", "right": "MV_BACK"}] * 4
        )
        arm = runner.arms["right"].controller
        original = arm.step

        def no_progress(token, **kwargs):
            result = original(token, **kwargs)
            if token == "MV_BACK":
                arm.pose = result.pre_pose.copy()
                result.post_pose = arm.pose.copy()
            return result

        arm.step = no_progress
        result = runner.run()
        self.assertEqual(result.end_reason, "right: motion_blocked_needs_intervention")
        self.assertTrue(runner.arms["right"].execution_note)
        self.assertIsNone(runner.arms["right"].current_direction)

    def test_recovery_budget_is_loaded_from_config(self):
        runner, _, _ = _runner(
            [{"left": "STILL", "right": "MV_FWD"}]
            + [{"left": "STILL", "right": "STILL"}] * 4
        )
        runner.config = V0Config.from_dict({"max_blocked_steps": 2})
        runner.config.controller_prompt_log_every = 0
        result = runner.run()
        self.assertEqual(result.end_reason, "right: motion_blocked_needs_intervention")
        self.assertEqual(result.steps, 2)

    def test_successful_rotation_counts_but_noop_or_invalid_pose_does_not(self):
        before = np.array([0.4, 0.2, 0.3, 0, 0, 0, 1.0])
        after = before.copy()
        after[5:] = [np.sin(0.075), np.cos(0.075)]
        result = SimpleNamespace(kind="rotate", pre_pose=before, post_pose=after)
        self.assertTrue(DualEpisodeRunner._motion_made_progress(result))
        result.post_pose = before.copy()
        self.assertFalse(DualEpisodeRunner._motion_made_progress(result))
        result.post_pose[:] = np.nan
        self.assertFalse(DualEpisodeRunner._motion_made_progress(result))

    def test_blocked_result_cannot_mark_grasp_done(self):
        runner, _, logger = _runner(
            [{"left": "STILL", "right": "MV_FWD"}], claim_done=True
        )
        runner.run()
        self.assertEqual(runner.arms["right"].index, 0)
        self.assertNotIn("done", logger.records[0]["right"])

    def test_blocked_stage_cap_fails_without_skipping_grasp_or_homing(self):
        runner, client, logger = _runner(
            [
                {"left": "STILL", "right": "MV_FWD"},
                {"left": "STILL", "right": "MV_FWD"},
            ],
            cap=1,
        )
        homes = []
        runner.home_arm = homes.append
        result = runner.run()
        self.assertFalse(result.success)
        self.assertIn("right: motion_blocked_stage_cap_exceeded", result.end_reason)
        self.assertEqual(runner.arms["right"].index, 0)
        self.assertFalse(runner.arms["right"].finished)
        self.assertEqual(len(client.prompts), 1)
        self.assertEqual(len(logger.records), 1)
        self.assertEqual(homes, [])

    def test_place_stage_renders_visible_rim_completion_not_hidden_support(self):
        runner, _, _ = _runner([])
        runner.arms["right"].subgoal = Subgoal(
            "seat", "tray", "rim", "PLACE", "lower into the tray", "seated"
        )
        text = runner._recovery_prompt("right")
        self.assertIn("PLACE CRITERION", text)
        self.assertIn("visible outline is inside the rim", text)
        self.assertIn("do not hold for a support gap that cannot be seen", text)


if __name__ == "__main__":
    unittest.main()
