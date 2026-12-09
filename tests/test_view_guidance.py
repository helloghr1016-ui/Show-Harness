"""View contracts tested offline against actual templates and mock motion execution."""

from __future__ import annotations

import json
import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from core.config import deep_merge
from core.record.episode_logger import EpisodeLogger
from core.record.images import frame_fingerprint, save_png
from core.record.motion import motion_record
from core.view_guidance import (
    PROFILE,
    ViewGuidance,
    prepare_controller_prompt,
    resolve_view_guidance,
)
from core.vlm.dual_roles import DualControllerAgent
from core.vlm.roles import ControllerAgent
from plugins.ego import EgoPlugin
from plugins.wrist_frame import WristFramePlugin
from tests.test_dual_motion_feedback import _runner

ROOT = Path(__file__).resolve().parents[1]
CFG = {
    "hardware": "linker",
    "motion_frame": "base",
    "is_ego": True,
    "view_guidance": {"profile": PROFILE, "wrist_left": "contact_only", "wrist_right": "contact_only"},
    "linker": {"cameras": {"front": "head_left", "wrist_left": "left_left", "wrist_right": "right_left"}},
}


class Client:
    def __init__(self, replies):
        self.replies = iter(replies)
        self.requests = []

    def _reply(self, prompt, **kwargs):
        self.requests.append((prompt, kwargs))
        value = next(self.replies)
        if isinstance(value, Exception):
            raise value
        return SimpleNamespace(
            raw_text=value if isinstance(value, str) else json.dumps(value),
            payload={} if isinstance(value, str) else {"json": value},
        )

    def complete_json(self, prompt, *args, **kwargs):
        return self._reply(prompt, **kwargs)

    def complete_text(self, prompt, *args, **kwargs):
        return self._reply(prompt, **kwargs)


def decide(replies, cot=False):
    client = Client(replies)
    agent = DualControllerAgent(
        client,
        prepare_controller_prompt(CFG, (ROOT / "prompts/controller_dual.txt").read_text()),
        "",
        cot_mode=cot,
        view_guidance=ViewGuidance(),
    )
    image = np.zeros((8, 8, 3), np.uint8)
    result = agent.decide(
        "Put the durian in the tray",
        {"right": {"motion": "PLACE"}},
        {},
        {},
        {"right": "MV_BACK"},
        {},
        {},
        image,
        image + 1,
        image + 2,
    )
    return result, agent, client


class ViewGuidanceTests(unittest.TestCase):
    def test_rendered_single_and_dual_fix_front_and_remove_uncalibrated_wrist_rules(self):
        for filename in ("controller.txt", "controller_dual.txt"):
            rendered = prepare_controller_prompt(CFG, (ROOT / "prompts" / filename).read_text())
            self.assertIn("TARGET above that reference -> MV_FWD", rendered)
            self.assertIn("TARGET below that reference -> MV_BACK", rendered)
            self.assertNotIn("WRIST view is the primary guide", rendered)
            self.assertNotIn("AFFORD roughly centered", rendered)
            self.assertNotIn("image top -> MV_BACK", rendered)
            self.assertIn("Height also changes the image projection", rendered)
            self.assertIn("LEFT and RIGHT wrists are separate", rendered)
            if filename == "controller.txt":
                self.assertIn("{rotation}", rendered)

    def test_legacy_front_conventions_are_preserved(self):
        for ego in (False, True):
            for filename in ("controller.txt", "controller_dual.txt"):
                template = (ROOT / "prompts" / filename).read_text()
                self.assertEqual(
                    prepare_controller_prompt({"hardware": "piper", "is_ego": ego}, template),
                    EgoPlugin(ego).apply(template),
                )

    def test_wrist_legacy_rules_all_rewritten_and_incomplete_templates_fail(self):
        for filename in ("controller.txt", "controller_dual.txt"):
            template = (ROOT / "prompts" / filename).read_text()
            rendered = WristFramePlugin(True).apply(template)
            self.assertIn("TARGET further ahead along the gripper's heading -> MV_FWD", rendered)
            self.assertIn("TARGET behind, opposite the gripper's heading -> MV_BACK", rendered)
            self.assertNotIn("TARGET closer to image", rendered)
            self.assertNotIn("TARGET near the image", rendered)
            with self.assertRaises(ValueError):
                WristFramePlugin(True).apply(template.replace("-> MV_LEFT", "-> MISSING"))

    def test_config_overlay_cannot_silently_reenable_unvalidated_frames(self):
        self.assertEqual(resolve_view_guidance(CFG).profile, PROFILE)
        for overlay in (
            {"motion_frame": "wrist"},
            {"plugins": {"view_select": True}},
            {"view_guidance": {"profile": "unknown"}},
            {"view_guidance": {"wrist_right": "mirror"}},
            {"plugins": {"coords": True}},
            {"plugins": {"action_chunk": True}},
            {"linker": {"cameras": {"wrist_left": "right_left"}}},
        ):
            with self.subTest(overlay=overlay), self.assertRaises(ValueError):
                resolve_view_guidance(deep_merge(CFG, overlay))
        missing = deepcopy(CFG)
        del missing["view_guidance"]
        with self.assertRaises(ValueError):
            resolve_view_guidance(missing)

    def test_valid_json_reports_views_without_enabling_frame_switch(self):
        result, agent, client = decide(
            [
                {
                    "left": "STILL",
                    "left_reference_view": "NONE",
                    "right": "MV_FWD",
                    "right_reference_view": "FRONT",
                }
            ]
        )
        self.assertEqual(result.tokens["right"], "MV_FWD")
        self.assertEqual(result.reference_views["right"], "FRONT")
        self.assertEqual(result.views, {})
        self.assertEqual(agent.last_prompt, client.requests[-1][0])
        self.assertEqual([m["camera"] for m in agent.last_media], ["agentview", "wrist_left", "wrist_right"])
        self.assertEqual(len({m["sha1"] for m in agent.last_media}), 3)
        self.assertIn("right_reference_view", client.requests[0][1]["schema"]["required"])

    def test_bad_reference_retries_once_then_holds_without_repeating_previous_move(self):
        for view in (None, "WRIST", "BOTH", "NONE", [], {}):
            bad = {
                "left": "MV_LEFT",
                "left_reference_view": "FRONT",
                "right": "MV_BACK",
                "right_reference_view": view,
            }
            result, _, client = decide([bad, bad])
            self.assertEqual(len(client.requests), 2)
            self.assertEqual(result.tokens, {"left": "MV_LEFT", "right": "STILL"})
            self.assertEqual(result.payload["model_tokens"]["right"], "MV_BACK")
            self.assertIn("right", result.payload["view_rejections"])

    def test_cot_uses_final_line_and_can_recover_on_second_attempt(self):
        invalid = (
            "Earlier: FINAL: LEFT=STILL@NONE RIGHT=MV_BACK@FRONT\nFINAL: LEFT=STILL@NONE RIGHT=MV_BACK@WRIST"
        )
        valid = "FINAL: LEFT=STILL@NONE RIGHT=MV_FWD@FRONT"
        result, agent, client = decide([invalid, valid], cot=True)
        self.assertEqual(result.tokens["right"], "MV_FWD")
        self.assertEqual(len(client.requests), 2)
        self.assertIn("Previous output rejected", agent.last_prompt)
        self.assertEqual(result.payload["view_rejections"], {})

    def test_malformed_output_or_model_failure_does_not_commit_a_direction(self):
        for replies, cot in (
            ([RuntimeError("parse failed"), {}], False),
            (["FINAL: LEFT=STILL RIGHT=MV_FWD"] * 2, True),
        ):
            result, _, _ = decide(replies, cot)
            self.assertEqual(result.tokens, {"left": "STILL", "right": "STILL"})

    def test_single_arm_uses_same_reference_contract(self):
        for cot in (False, True):
            reply = (
                "FINAL: DECISION=MV_FWD@FRONT"
                if cot
                else {"decision": "MV_FWD", "decision_reference_view": "FRONT"}
            )
            client = Client([reply])
            agent = ControllerAgent(
                client,
                prepare_controller_prompt(CFG, (ROOT / "prompts/controller.txt").read_text()),
                "",
                cot_mode=cot,
                view_guidance=ViewGuidance(),
            )
            image = np.zeros((8, 8, 3), np.uint8)
            result = agent.decide("place", {}, "", "MV_BACK", "OPEN", image, image)
            self.assertEqual(result.token, "MV_FWD")
            self.assertEqual(result.payload["reference_views"]["decision"], "FRONT")

    def test_rejected_requests_never_reach_mock_arm_and_stop_at_budget(self):
        reply = {
            "left": "MV_FWD",
            "left_reference_view": "WRIST",
            "right": "MV_BACK",
            "right_reference_view": "WRIST",
        }
        runner, _, logger = _runner([reply] * 8)
        runner.agent.view_guidance = ViewGuidance()
        runner.agent.prompt_template = prepare_controller_prompt(CFG, runner.agent.prompt_template)
        runner.max_steps = 4
        logger.save_controller_prompt = Mock()
        logger.log_debug_payload = Mock()
        for arm in runner.arms.values():
            arm.controller.motion_frame = "base"
        outcome = runner.run()
        self.assertFalse(outcome.success)
        self.assertEqual(outcome.end_reason, "view_guidance_needs_intervention")
        for arm in runner.arms.values():
            self.assertFalse(any(t.startswith("MV_") for t in arm.controller.calls))
        self.assertEqual(len(logger.records), 4)
        self.assertEqual(logger.records[0]["right"]["act"], "STILL")
        self.assertEqual(logger.records[0]["right"]["model_act"], "MV_BACK")
        self.assertIsNone(logger.records[0]["right"]["post_pose"])

    def test_uncertain_still_is_bounded_and_cannot_skip_a_stage(self):
        reply = {
            "left": "STILL",
            "left_reference_view": "NONE",
            "right": "STILL",
            "right_reference_view": "NONE",
        }
        for cap in (2, 20):
            runner, _, logger = _runner([reply] * 5, cap=cap)
            runner.agent.view_guidance = ViewGuidance()
            logger.save_controller_prompt = Mock()
            logger.log_debug_payload = Mock()
            result = runner.run()
            self.assertFalse(result.success)
            self.assertEqual(runner.arms["left"].index, 0)
            self.assertLessEqual(result.steps, 4)
            self.assertEqual(logger.records[0]["left"]["view_hold_steps"], 1)

    def test_front_direction_reaches_mock_world_axis_without_frame_switch(self):
        reply = {
            "left": "MV_FWD",
            "left_reference_view": "FRONT",
            "right": "STILL",
            "right_reference_view": "NONE",
        }
        runner, _, logger = _runner([reply])
        runner.agent.view_guidance = ViewGuidance()
        runner.agent.prompt_template = prepare_controller_prompt(CFG, runner.agent.prompt_template)
        logger.save_controller_prompt = Mock()
        logger.log_debug_payload = Mock()
        for arm in runner.arms.values():
            arm.controller.motion_frame = "base"
        runner.run()
        record = logger.records[0]["left"]
        self.assertEqual(record["act"], "MV_FWD")
        self.assertEqual(record["reference_view"], "FRONT")
        self.assertEqual(record["effective_motion_frame"], "base")
        np.testing.assert_allclose(record["actual_delta_m"], [0.02, 0, 0])

    def test_single_runner_holds_and_stops_on_repeated_reference_failure(self):
        from core.agent.stage_control import Controller, StageControlSuite
        from core.runners.real import RealEpisodeRunner
        from core.v0_types import V0Config
        from tests.test_dual_motion_feedback import _Arm, _Logger

        reply = {"decision": "MV_FWD", "decision_reference_view": "WRIST"}
        agent = ControllerAgent(
            Client([reply] * 8),
            prepare_controller_prompt(CFG, (ROOT / "prompts/controller.txt").read_text()),
            "",
            view_guidance=ViewGuidance(),
        )
        arm = _Arm()
        arm.motion_frame = "base"
        image = np.zeros((8, 8, 3), np.uint8)
        session = SimpleNamespace(
            get_observation=lambda: {
                "agentview": image,
                "wrist": image,
                "ee_pose": arm.pose.copy(),
                "gripper_width": 0.08,
            }
        )
        logger = _Logger()
        logger.save_controller_prompt = Mock()
        logger.log_debug_payload = Mock()
        runner = RealEpisodeRunner(
            session=session,
            controller=arm,
            planner=None,
            controls=StageControlSuite(Controller(agent)),
            logger=logger,
            config=V0Config(20, 0, 1.0),
            task="place object",
            gripper_color="",
            max_steps=4,
            loop_period_s=0,
            use_wrist_image=True,
            debug=False,
        )
        result = runner.run()
        self.assertEqual(result.end_reason, "view_guidance_needs_intervention")
        self.assertFalse(any(token.startswith("MV_") for token in arm.calls))
        self.assertEqual(logger.records[0]["act"], "STILL")
        self.assertEqual(logger.records[0]["model_act"], "MV_FWD")

    def test_full_pose_audit_preserves_measurement_and_setpoint_difference(self):
        before = np.array([0.4, 0.2, 0.3, 0, 0, 0, 1.0])
        after = before.copy()
        after[0] += 0.019
        target = before.copy()
        target[0] += 0.02
        result = SimpleNamespace(
            pre_pose=before, post_pose=after, target_pose=target, intended_delta_m=[0.02, 0, 0]
        )
        record = motion_record({"ee_pose": before}, result, SimpleNamespace(motion_frame="base"))
        self.assertEqual(len(record["post_pose"]), 7)
        self.assertAlmostEqual(record["actual_delta_m"][0], 0.019)
        self.assertNotEqual(record["post_pose"], record["target_pose"])

    def test_both_saved_wrist_halves_can_be_verified(self):
        left = np.zeros((8, 8, 3), np.uint8)
        right = left + 23
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "pair.png"
            save_png(path, np.concatenate([left, right], axis=1))
            for name, image in (("wrist_left", left), ("wrist_right", right)):
                self.assertEqual(
                    EpisodeLogger._verify_saved_frame(path, frame_fingerprint(image)["sha1"], name),
                    "verified",
                )
            self.assertIn(
                "MISMATCH",
                EpisodeLogger._verify_saved_frame(path, frame_fingerprint(left)["sha1"], "wrist_right"),
            )


if __name__ == "__main__":
    unittest.main()
