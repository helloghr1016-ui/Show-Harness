"""Exercise visual recovery through model parsing, runner stages and guarded actions."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from core.linker.grasp_recovery import (
    VisualGraspConfig,
    VisualGraspRecovery,
    resolve_visual_grasp_config,
)
from core.v0_types import Subgoal
from core.view_guidance import ViewGuidance
from core.vlm.reference_decision import complete_reference_decision
from scripts import run_real_dual
from tests.test_dual_failed_cleanup import _environment
from tests.test_linker_hand_feedback import _hand_runner, _HandArm, _HandSession
from tests.test_view_guidance import CFG, Client


class SizedHand(_HandArm):
    def __init__(self):
        super().__init__()
        self.steps = []
        self.block_down = False
        self.block_up = False
        self.block_release = False
        self.stall_up = False
        self.unsettled_release = False
        self.block_xy = False
        self.block_note = None

    def step(self, token, motion_frame=None, step_override_m=None):
        result = super().step(token, motion_frame=motion_frame)
        self.steps.append((token, step_override_m))
        if token == "RELEASE" and len(self.steps) > 1:
            if self.block_release:
                self.gripper_closed = True
                self.feedback["gripper_command_name"] = "CLOSED"
                self.feedback["hand_action_status"] = "blocked"
                result.motion_blocked = True
            if self.unsettled_release:
                self.feedback["hand_action_status"] = "unsettled"
        directions = {
            "MV_DOWN": [0, 0, -1],
            "MV_UP": [0, 0, 1],
            "MV_FWD": [1, 0, 0],
            "MV_BACK": [-1, 0, 0],
            "MV_LEFT": [0, 1, 0],
            "MV_RIGHT": [0, -1, 0],
        }
        if token in directions:
            self.pose = result.pre_pose.copy()
            delta = np.array(directions[token]) * (
                step_override_m or (0.04 if token in ("MV_UP", "MV_DOWN") else 0.02)
            )
            blocked = (
                (self.block_down and token == "MV_DOWN")
                or (self.block_up and token == "MV_UP")
                or (self.block_xy and token not in ("MV_UP", "MV_DOWN"))
            )
            result.motion_blocked = blocked
            result.note = (self.block_note or "mock table/FK guard") if blocked else ""
            result.kind = "move"
            result.intended_delta_m = delta
            if not blocked and not (self.stall_up and token == "MV_UP"):
                self.pose[:3] += delta
            result.post_pose = self.pose.copy()
            result.target_pose = self.pose.copy()
        return result


def reply(token, state="UNKNOWN", side="right", view=None):
    other = "left" if side == "right" else "right"
    return {
        side: token,
        f"{side}_reference_view": view
        or ("FRONT" if token in ("MV_LEFT", "MV_RIGHT", "MV_FWD", "MV_BACK") else "BOTH"),
        f"{side}_grasp_observation": state,
        other: "STILL",
        f"{other}_reference_view": "NONE",
        f"{other}_grasp_observation": "UNKNOWN",
    }


def runner_for(replies, *, side="right", settings=VisualGraspConfig(), cap=45, reviews=None):
    runner, client, logger = _hand_runner(replies, cap=cap)
    controllers = {s: SizedHand() for s in runner.arms}
    for s, controller in controllers.items():
        runner.arms[s].controller = controller
    runner.session = _HandSession(controllers)
    original = runner.planner.plan
    runner.planner.plan = lambda *args, **kwargs: (
        {side: original(*args, **kwargs)[0][side]},
        "mock single active arm",
    )
    runner.agent.view_guidance = ViewGuidance()
    runner.agent.visual_grasp_recovery = True

    # Independent perception is scripted separately from actions. Individual regression
    # tests override it to contradict an overconfident controller.
    def review(client_arg, check, front, wrist, **kwargs):
        step = check["step"]
        state = (reviews or {}).get(step, replies[step].get(f"{check['side']}_grasp_observation", "UNKNOWN"))
        if isinstance(state, dict):
            return {"reason": "scripted independent evidence", **state}
        return {"state": state, "reason": "scripted independent evidence", "retry_adjustment": "LOWER"}

    runner.agent.grasp_verifier = review
    runner.visual_grasp = {s: VisualGraspRecovery(settings) for s in controllers}
    logger.save_controller_prompt = Mock()
    logger.log_debug_payload = Mock()
    logger.save_grasp_check = Mock()
    return runner, client, logger


def test_contact_unsettled_skill_close_authorizes_the_first_verification_lift():
    """A close that stops on the fruit is contact, not a blocked motion."""
    recovery = VisualGraspRecovery(VisualGraspConfig())
    result = SimpleNamespace(
        motion_blocked=False,
        skill_record={"close_settle": "unsettled"},
        post_pose=np.array([0.4, 0.0, 0.3, 0.0, 0.0, 0.0, 1.0]),
    )
    feedback = {"gripper_command_name": "UNKNOWN", "hand_action_status": "unsettled"}
    recovery.record_close_attempt(result, feedback)
    assert recovery.closed and recovery.close_completed and recovery.close_contact
    action = recovery.prepare(
        "MV_UP", "CONTACT", index=0, motion="GRASP", hand_feedback=feedback,
    )
    assert action.token == "MV_UP" and action.verification_lift
    assert action.step_m == recovery.settings.probe_lift_m


@pytest.mark.parametrize("side", ["left", "right"])
def test_empty_close_reopens_descends_below_failed_height_then_regrasp_succeeds(side):
    script = [
        ("MV_DOWN", "UNKNOWN"),
        ("GRASP", "CONTACT"),
        ("MV_UP", "CONTACT"),
        ("STILL", "EMPTY"),
        ("GRASP", "CONTACT"),
        ("MV_DOWN", "UNKNOWN"),
        ("GRASP", "CONTACT"),
        ("MV_DOWN", "UNKNOWN"),
        ("GRASP", "CONTACT"),
        ("MV_UP", "CONTACT"),
        ("DONE", "HELD"),
        ("MV_UP", "HELD"),
    ]
    runner, client, logger = runner_for([reply(t, s, side) for t, s in script], side=side)
    runner.run()
    records = [r[side] for r in logger.records]
    assert [r["act"] for r in records] == [
        "MV_DOWN",
        "GRASP",
        "MV_UP",
        "RELEASE",
        "STILL",
        "MV_DOWN",
        "STILL",
        "MV_DOWN",
        "GRASP",
        "MV_UP",
        "DONE",
        "MV_UP",
    ]
    assert records[3]["visual_grasp"]["retries"] == 1
    assert records[3]["src"] == "visual_grasp_recovery"
    assert records[3]["recover"]["event"] == "visual_empty_grasp"
    assert records[5]["visual_grasp"]["needs_lowering"]
    assert not records[7]["visual_grasp"]["needs_lowering"]
    assert records[8]["observed_pose"][2] < records[1]["observed_pose"][2] - 0.009
    assert records[-1]["stage"] == "LIFT"
    assert records[0]["intended_delta_m"] == [0.0, 0.0, -0.01]
    assert records[2]["intended_delta_m"] == [0.0, 0.0, 0.01]
    assert records[-1]["intended_delta_m"] == [0.0, 0.0, 0.04]
    assert "below the failed close" in client.prompts[4]
    assert runner.arms[side].index == 1


def test_empty_after_lift_stage_rolls_back_without_advancing_or_homing():
    script = [
        ("GRASP", "CONTACT"),
        ("MV_UP", "CONTACT"),
        ("DONE", "HELD"),
        ("STILL", "EMPTY"),
        ("MV_DOWN", "UNKNOWN"),
    ]
    runner, _, logger = runner_for([reply(*x) for x in script])
    runner.home_arm = Mock()
    runner.arms["left"].controller.sync_from_robot = Mock()
    runner.run()
    assert logger.records[3]["right"]["stage"] == "LIFT"
    assert logger.records[3]["right"]["act"] == "RELEASE"
    assert logger.records[4]["right"]["stage"] == "GRASP"
    assert runner.arms["right"].index == 0
    runner.home_arm.assert_called_once_with("left")


def test_uncertain_retention_never_releases_or_repeats_lift_and_still_stops():
    script = [("GRASP", "CONTACT"), ("MV_UP", "CONTACT")] + [("MV_UP", "UNKNOWN")] * 4
    runner, _, logger = runner_for([reply(*x) for x in script])
    result = runner.run()
    assert result.end_reason == "view_guidance_needs_intervention"
    assert runner.arms["right"].controller.calls == ["RELEASE", "GRASP", "MV_UP"]
    assert all(r["right"]["act"] == "STILL" for r in logger.records[2:])
    assert runner.arms["right"].index == 0


@pytest.mark.parametrize("token,state", [("GRASP", "UNKNOWN"), ("DONE", "HELD"), ("STILL", "EMPTY")])
def test_visual_claim_without_a_prior_close_cannot_complete_or_trigger_release(token, state):
    runner, _, logger = runner_for([reply(token, state)])
    runner.run()
    assert runner.arms["right"].controller.calls == ["RELEASE"]
    assert logger.records[0]["right"]["act"] == "STILL"
    assert runner.arms["right"].index == 0


def test_no_measured_probe_progress_cannot_confirm_grasp_done():
    runner, _, logger = runner_for(
        [reply("GRASP", "CONTACT"), reply("MV_UP", "CONTACT"), reply("DONE", "HELD")]
    )
    runner.arms["right"].controller.stall_up = True
    runner.run()
    assert logger.records[-1]["right"]["act"] == "STILL"
    assert not runner.visual_grasp["right"].verified


def test_retry_budget_is_not_reset_by_rollbacks():
    script = [
        ("GRASP", "CONTACT"),
        ("STILL", "EMPTY"),
        ("MV_DOWN", "UNKNOWN"),
        ("GRASP", "CONTACT"),
        ("STILL", "EMPTY"),
    ]
    runner, _, logger = runner_for(
        [reply(*x) for x in script], settings=replace(VisualGraspConfig(), max_retries=1)
    )
    result = runner.run()
    assert result.end_reason == "right: visual_grasp_retry_budget_exceeded"
    assert runner.arms["right"].controller.calls.count("RELEASE") == 2
    assert logger.records[-1]["right"]["act"] == "STILL"


def test_cumulative_descent_budget_is_not_reset_by_regrasp():
    script = [("MV_DOWN", "UNKNOWN"), ("GRASP", "CONTACT"), ("STILL", "EMPTY"), ("MV_DOWN", "UNKNOWN")]
    runner, _, _ = runner_for(
        [reply(*x) for x in script], settings=replace(VisualGraspConfig(), max_descent_m=0.01)
    )
    result = runner.run()
    assert result.end_reason == "right: visual_grasp_descent_budget_exceeded"
    assert runner.arms["right"].controller.calls.count("MV_DOWN") == 1


@pytest.mark.parametrize("blocked", ["block_release", "unsettled_release", "block_down"])
def test_guarded_or_unsettled_recovery_cannot_grasp_or_advance(blocked):
    script = [("GRASP", "CONTACT"), ("STILL", "EMPTY"), ("MV_DOWN", "UNKNOWN"), ("GRASP", "CONTACT")]
    runner, _, logger = runner_for([reply(*x) for x in script])
    setattr(runner.arms["right"].controller, blocked, True)
    runner.run()
    assert runner.arms["right"].controller.calls.count("GRASP") == 1
    assert runner.arms["right"].index == 0
    assert logger.records[-1]["right"]["act"] == "STILL"


def test_xy_moves_preserve_world_direction_and_step():
    runner, _, logger = runner_for([reply("MV_FWD")])
    runner.run()
    assert logger.records[0]["right"]["intended_delta_m"] == [0.02, 0.0, 0.0]
    assert runner.arms["right"].controller.steps[-1] == ("MV_FWD", None)


@pytest.mark.parametrize("side", ["left", "right"])
@pytest.mark.parametrize("suggestion", ["REALIGN", "LOWER", "UNKNOWN"])
def test_false_held_claim_reopens_then_corrects_lateral_miss_without_forced_descent(side, suggestion):
    script = [
        ("GRASP", "CONTACT"),
        ("MV_UP", "CONTACT"),
        ("DONE", "HELD"),
        ("GRASP", "CONTACT"),
        ("MV_RIGHT", "UNKNOWN"),
        ("GRASP", "CONTACT"),
    ]
    runner, client, logger = runner_for(
        [reply(t, s, side) for t, s in script],
        side=side,
        reviews={2: {"state": "EMPTY", "retry_adjustment": suggestion}},
    )
    runner.run()
    records = [r[side] for r in logger.records]
    assert [r["act"] for r in records] == ["GRASP", "MV_UP", "RELEASE", "STILL", "MV_RIGHT", "GRASP"]
    assert records[2]["model_act"] == "DONE"
    assert records[2]["visual_grasp"]["independent_check"] == "EMPTY"
    assert not records[2].get("done")
    assert records[4]["intended_delta_m"] == [0.0, -0.01, 0.0]
    assert not records[4]["visual_grasp"]["needs_correction"]
    assert "CURRENT INDEPENDENT BEFORE/AFTER CHECK: EMPTY" in client.prompts[2]
    assert runner.arms[side].index == 0
    assert "MV_DOWN" not in runner.arms[side].controller.calls


def test_blocked_xy_correction_does_not_allow_reclose():
    script = [("GRASP", "CONTACT"), ("STILL", "EMPTY"), ("MV_LEFT", "UNKNOWN"), ("GRASP", "CONTACT")]
    runner, _, logger = runner_for(
        [reply(*x) for x in script],
        reviews={1: {"state": "EMPTY", "retry_adjustment": "REALIGN"}},
    )
    runner.arms["right"].controller.block_xy = True
    runner.run()
    assert runner.arms["right"].controller.calls.count("GRASP") == 1
    assert logger.records[2]["right"]["visual_grasp"]["needs_correction"]


@pytest.mark.parametrize("fresh_state", ["EMPTY", "UNKNOWN"])
def test_old_held_verdict_is_revoked_before_next_lift_when_fresh_evidence_disagrees(fresh_state):
    script = [
        ("GRASP", "CONTACT"),
        ("MV_UP", "CONTACT"),
        ("DONE", "HELD"),
        ("MV_UP", "HELD"),
        ("MV_UP", "HELD"),
    ]
    runner, _, logger = runner_for([reply(*x) for x in script], reviews={4: fresh_state})
    runner.run()
    assert logger.records[3]["right"]["act"] == "MV_UP"
    assert logger.records[4]["right"]["act"] == ("RELEASE" if fresh_state == "EMPTY" else "STILL")
    assert not runner.visual_grasp["right"].verified
    assert runner.arms["right"].controller.calls.count("MV_UP") == 2
    assert runner.arms["right"].index == (0 if fresh_state == "EMPTY" else 1)


def test_policy_empty_without_independent_confirmation_never_releases():
    runner, _, logger = runner_for(
        [reply("GRASP", "CONTACT"), reply("STILL", "EMPTY")],
        reviews={1: "UNKNOWN"},
    )
    runner.run()
    assert logger.records[1]["right"]["act"] == "STILL"
    assert runner.arms["right"].controller.calls == ["RELEASE", "GRASP"]


def test_each_check_uses_original_grasp_target_and_before_actual_move_frames():
    script = [("GRASP", "CONTACT"), ("MV_UP", "CONTACT"), ("DONE", "HELD"), ("MV_UP", "HELD")]
    runner, _, _ = runner_for([reply(*x) for x in script])
    reviewer = Mock(wraps=runner.agent.grasp_verifier)
    runner.agent.grasp_verifier = reviewer
    runner.run()
    checks = [call.args[1] for call in reviewer.call_args_list]
    assert checks[0]["before_close"]["step"] == 0
    assert checks[0]["before_move"] is None
    assert checks[1]["before_move"]["step"] == 1
    assert checks[2]["motion"] == "LIFT"
    assert checks[2]["target"] == "hem"
    assert checks[2]["before_close"]["step"] == 0
    assert checks[2]["before_move"]["step"] == 1
    np.testing.assert_allclose(checks[2]["actual_delta_m"], [0, 0, 0.01])
    assert not runner.visual_grasp["right"].verified  # moved again; next scene must revalidate


def test_missing_reviewer_evidence_cannot_confirm_done():
    runner, _, logger = runner_for(
        [reply("GRASP", "CONTACT"), reply("MV_UP", "CONTACT"), reply("DONE", "HELD")],
        reviews={2: "UNKNOWN"},
    )
    runner.run()
    assert logger.records[-1]["right"]["act"] == "STILL"
    assert runner.arms["right"].index == 0


@pytest.mark.parametrize("side", ["left", "right"])
def test_partial_retention_can_make_two_bounded_extra_probes_then_confirm_held(side):
    script = [
        ("GRASP", "CONTACT"),
        ("MV_UP", "CONTACT"),
        ("MV_UP", "UNKNOWN"),
        ("MV_UP", "UNKNOWN"),
        ("DONE", "HELD"),
        ("MV_UP", "HELD"),
    ]
    runner, client, logger = runner_for(
        [reply(t, s, side) for t, s in script],
        side=side,
        reviews={2: "PROBE_READY", 3: "PROBE_READY"},
    )
    runner.run()
    records = [r[side] for r in logger.records]
    assert [r["act"] for r in records] == [t for t, _ in script]
    assert [records[i]["visual_grasp"]["probe_steps"] for i in (1, 2, 3)] == [1, 2, 3]
    assert records[3]["visual_grasp"]["probe_lift_used_m"] == pytest.approx(0.03)
    assert all(records[i]["intended_delta_m"] == [0, 0, 0.01] for i in (1, 2, 3))
    assert records[5]["intended_delta_m"] == [0, 0, 0.04]
    assert not records[3]["visual_grasp"]["retention_verified"]
    assert records[4]["visual_grasp"]["retention_verified"]
    assert f"Choose {side.upper()}=MV_UP@BOTH" in client.prompts[2]
    assert "UNKNOWN after the probe means STILL" not in client.prompts[2]
    assert runner.arms[side].index == 1


@pytest.mark.parametrize(
    "settings",
    [
        replace(VisualGraspConfig(), max_probe_steps=2),
        replace(VisualGraspConfig(), max_probe_lift_m=0.02),
    ],
)
def test_probe_count_and_height_budgets_independently_stop_without_advancing(settings):
    script = [("GRASP", "CONTACT"), ("MV_UP", "CONTACT"), ("MV_UP", "UNKNOWN"), ("MV_UP", "UNKNOWN")]
    runner, client, logger = runner_for(
        [reply(*x) for x in script],
        settings=settings,
        reviews={2: "PROBE_READY", 3: "PROBE_READY"},
    )
    result = runner.run()
    assert result.end_reason == "right: visual_grasp_probe_budget_exceeded"
    assert runner.arms["right"].controller.calls == ["RELEASE", "GRASP", "MV_UP", "MV_UP"]
    assert logger.records[-1]["right"]["act"] == "STILL"
    assert "Choose RIGHT=MV_UP@BOTH" not in client.prompts[-1]
    assert runner.arms["right"].index == 0


def test_empty_after_extra_probe_reopens_and_a_new_corrected_grasp_gets_a_fresh_probe_budget():
    script = [
        ("GRASP", "CONTACT"),
        ("MV_UP", "CONTACT"),
        ("MV_UP", "UNKNOWN"),
        ("STILL", "EMPTY"),
        ("MV_RIGHT", "UNKNOWN"),
        ("GRASP", "CONTACT"),
        ("MV_UP", "CONTACT"),
    ]
    runner, _, logger = runner_for(
        [reply(*x) for x in script],
        settings=replace(VisualGraspConfig(), max_probe_steps=2),
        reviews={2: "PROBE_READY"},
    )
    runner.run()
    assert logger.records[3]["right"]["act"] == "RELEASE"
    assert logger.records[3]["right"]["visual_grasp"]["retries"] == 1
    assert logger.records[6]["right"]["act"] == "MV_UP"
    assert logger.records[6]["right"]["visual_grasp"]["probe_steps"] == 1
    assert logger.records[6]["right"]["visual_grasp"]["probe_lift_used_m"] == pytest.approx(0.01)


@pytest.mark.parametrize("token", ["DONE", "MV_LEFT", "MV_DOWN", "RELEASE", "GRASP"])
def test_partial_retention_cannot_finish_carry_descend_release_or_reclose(token):
    runner, _, logger = runner_for(
        [reply("GRASP", "CONTACT"), reply("MV_UP", "CONTACT"), reply(token)],
        reviews={2: "PROBE_READY"},
    )
    runner.run()
    assert logger.records[-1]["right"]["act"] == "STILL"
    assert runner.arms["right"].index == 0
    assert runner.arms["right"].controller.calls == ["RELEASE", "GRASP", "MV_UP"]


def test_extra_probe_requires_both_views_at_execution_boundary():
    runner, _, logger = runner_for(
        [reply("GRASP", "CONTACT"), reply("MV_UP", "CONTACT"), reply("MV_UP", view="FRONT")],
        reviews={2: "PROBE_READY"},
    )
    runner.run()
    assert logger.records[-1]["right"]["act"] == "STILL"


@pytest.mark.parametrize("failure", ["block_up", "stall_up"])
def test_failed_extra_probe_is_charged_and_cannot_reuse_previous_lift_evidence(failure):
    script = [("GRASP", "CONTACT"), ("MV_UP", "CONTACT")] + [("MV_UP", "UNKNOWN")] * 3
    runner, _, logger = runner_for([reply(*x) for x in script], reviews={i: "PROBE_READY" for i in (2, 3, 4)})
    review = runner.agent.grasp_verifier

    def fail_second_probe(client, check, *args, **kwargs):
        if check["step"] == 2:
            setattr(runner.arms["right"].controller, failure, True)
        if check["step"] > 2:
            assert check["before_move"]["step"] == 2
            assert check["actual_delta_m"] is None
        return review(client, check, *args, **kwargs)

    runner.agent.grasp_verifier = fail_second_probe
    runner.run()
    assert runner.arms["right"].controller.calls.count("MV_UP") == 2
    assert logger.records[2]["right"]["visual_grasp"]["probe_lift_used_m"] == pytest.approx(0.02)
    assert logger.records[3]["right"]["act"] == "STILL"
    assert not runner.visual_grasp["right"].last_probe_progress


def test_transport_uncertainty_cannot_restart_probe_budget():
    script = [("GRASP", "CONTACT"), ("MV_UP", "CONTACT"), ("DONE", "HELD"), ("MV_UP", "UNKNOWN")]
    runner, _, logger = runner_for([reply(*x) for x in script], reviews={3: "PROBE_READY"})
    runner.run()
    assert logger.records[-1]["right"]["stage"] == "LIFT"
    assert logger.records[-1]["right"]["act"] == "STILL"


@pytest.mark.parametrize("side", ["left", "right"])
def test_manual_regrasp_refreshes_probe_history_and_automatic_partial_probe_can_resume(side):
    script = [
        ("GRASP", "CONTACT"),
        ("MV_UP", "CONTACT"),
        ("STILL", "UNKNOWN"),
        ("RELEASE", "UNKNOWN"),
        ("MV_RIGHT", "UNKNOWN"),
        ("GRASP", "UNKNOWN"),
        ("MV_UP", "CONTACT"),
        ("MV_UP", "UNKNOWN"),
        ("DONE", "HELD"),
    ]
    replies = [reply(t, s, side) for t, s in script]
    runner, client, logger = runner_for(replies, side=side, reviews={7: "PROBE_READY"})
    manual_steps = {3, 4, 5}
    client.replies = iter(r for i, r in enumerate(replies) if i not in manual_steps)
    step = -1

    def decide_or_intervene(kwargs):
        nonlocal step
        step += 1
        if step in manual_steps:
            return None
        return runner.agent.decide(**kwargs)

    runner._decide_interruptible = decide_or_intervene
    runner.dagger_plugin = SimpleNamespace(enabled=True, drain=lambda: {side: (script[step][0], "move")})
    reviewer = Mock(wraps=runner.agent.grasp_verifier)
    runner.agent.grasp_verifier = reviewer
    runner.run()
    records = [r[side] for r in logger.records]
    assert all(records[i]["src"] == "human" for i in manual_steps)
    assert records[6]["visual_grasp"]["probe_steps"] == 1
    assert records[7]["act"] == "MV_UP"
    assert records[7]["visual_grasp"]["probe_steps"] == 2
    check = next(c.args[1] for c in reviewer.call_args_list if c.args[1]["step"] == 7)
    assert check["before_close"]["step"] == 5
    assert check["before_move"]["step"] == 6
    assert runner.arms[side].index == 1


def test_manual_unverified_lift_counts_towards_the_automatic_probe_budget():
    script = [("GRASP", "CONTACT"), ("MV_UP", "CONTACT"), ("MV_UP", "UNKNOWN")]
    replies = [reply(*x) for x in script]
    runner, client, logger = runner_for(replies, reviews={2: "PROBE_READY"})
    client.replies = iter([replies[0], replies[2]])
    step = -1

    def decide_or_intervene(kwargs):
        nonlocal step
        step += 1
        return None if step == 1 else runner.agent.decide(**kwargs)

    runner._decide_interruptible = decide_or_intervene
    runner.dagger_plugin = SimpleNamespace(enabled=True, drain=lambda: {"right": ("MV_UP", "move")})
    result = runner.run()
    assert result.end_reason == "right: visual_grasp_probe_budget_exceeded"
    assert logger.records[1]["right"]["src"] == "human"
    assert runner.visual_grasp["right"].probe_lift_used_m == pytest.approx(0.04)
    assert runner.arms["right"].controller.calls.count("MV_UP") == 1


def test_fresh_retention_checks_allow_lift_transport_placement_and_release():
    script = [
        ("GRASP", "CONTACT"),
        ("MV_UP", "CONTACT"),
        ("DONE", "HELD"),
        ("MV_UP", "HELD"),
        ("DONE", "HELD"),
        ("MV_LEFT", "HELD"),
        ("DONE", "HELD"),
        ("MV_DOWN", "HELD"),
        ("DONE", "HELD"),
        ("RELEASE", "HELD"),
        ("DONE", "UNKNOWN"),
        ("MV_UP", "UNKNOWN"),
        ("DONE", "UNKNOWN"),
    ]
    runner, _, logger = runner_for(
        [reply(*x) for x in script] + [{"complete": True, "reason": "Durian rests inside the tray."}],
        reviews={8: "SUPPORTED", 9: "SUPPORTED"},
    )
    runner.task = "Put the durian inside the tray"
    runner.planner.plan = lambda *args, **kwargs: (
        {
            "right": [
                Subgoal(str(i), "durian" if i < 2 else "tray", "center", motion, motion, motion)
                for i, motion in enumerate(("GRASP", "LIFT", "MOVE", "PLACE", "RELEASE", "RETREAT"))
            ]
        },
        "test plan",
    )
    result = runner.run()
    assert result.success
    assert [r["right"]["act"] for r in logger.records] == [token for token, _ in script]


def test_invalid_reference_with_empty_label_cannot_override_hold():
    bad = reply("STILL", "EMPTY", view="NONE")
    runner, _, logger = runner_for([reply("GRASP", "CONTACT"), bad, bad])
    runner.max_steps = 2
    runner.run()
    assert logger.records[-1]["right"]["act"] == "STILL"
    assert runner.arms["right"].controller.calls == ["RELEASE", "GRASP"]


@pytest.mark.parametrize("cot", [False, True])
def test_grasp_observations_are_required_and_parsed_only_from_committed_output(cot):
    bad = (
        "EMPTY in reasoning\nFINAL: RIGHT=STILL@BOTH"
        if cot
        else {"right": "STILL", "right_reference_view": "BOTH"}
    )
    good = (
        "UNKNOWN in reasoning\nFINAL: RIGHT=STILL@BOTH RIGHT_GRASP=EMPTY"
        if cot
        else {
            "right": "STILL",
            "right_reference_view": "BOTH",
            "right_grasp_observation": "EMPTY",
        }
    )
    client = Client([bad, good])
    result = complete_reference_decision(
        client, "test", {"right": ("STILL",)}, None, None, cot=cot, grasp_observations=True
    )
    assert len(client.requests) == 2
    assert result.payload["grasp_observations"] == {"right": "EMPTY"}
    assert result.payload["view_rejections"] == {}


@pytest.mark.parametrize("value", [{}, [], None, "HOLDING", "PROBE_READY"])
def test_malformed_grasp_labels_fail_closed(value):
    bad = {"right": "GRASP", "right_reference_view": "BOTH", "right_grasp_observation": value}
    result = complete_reference_decision(
        Client([bad, bad]),
        "test",
        {"right": ("GRASP", "STILL")},
        None,
        None,
        cot=False,
        grasp_observations=True,
    )
    assert result.tokens == {"right": "STILL"}


def test_unverified_grasp_cannot_escape_via_stage_cap():
    runner, _, _ = runner_for([reply("GRASP", "CONTACT"), reply("DONE", "HELD")], cap=1)
    result = runner.run()
    assert "grasp_unverified_stage_cap_exceeded" in result.end_reason
    assert runner.arms["right"].index == 0


@pytest.mark.parametrize(
    "change",
    [
        {"max_retries": 0},
        {"max_retries": True},
        {"approach_step_m": 0.04},
        {"probe_lift_m": float("nan")},
        {"max_descent_m": 0},
        {"max_probe_steps": 0},
        {"max_probe_steps": True},
        {"max_probe_steps": 6},
        {"max_probe_lift_m": 0.005},
        {"max_probe_lift_m": float("nan")},
        {"max_probe_lift_m": 0.07},
        {"typo": 1},
    ],
)
def test_invalid_config_rejected_before_hardware_connection(change):
    with _environment() as env:
        env.config["visual_grasp_recovery"] = {"enabled": True, **change}
        with pytest.raises(ValueError):
            run_real_dual.main()
    env.session.connect.assert_not_called()


def test_feature_requires_mode_b_and_accepts_valid_config():
    cfg = {**CFG, "visual_grasp_recovery": {"enabled": True}}
    assert resolve_visual_grasp_config(cfg, mode="B") == VisualGraspConfig()
    for mode in ("A", "single"):
        with pytest.raises(ValueError, match="mode B"):
            resolve_visual_grasp_config(cfg, mode=mode)


RELIEF_NOTE = (
    "motion blocked: right: IK position error 2.1 mm exceeds 2.0 mm; motion blocked. "
    "No joint-limit clipping reported by this IK solve; cause unconfirmed.; "
    "reach relief preview (not executed): the requested step is beyond the IK "
    "tolerance from this pose; ROTATE_CCW 5 deg then the same MV_UP is reachable "
    "(tightest margin 9.5 deg, r_joint_6). Every choice still passes the full "
    "execution guard; setpoint re-synced to measured"
)


def _blocked_move(note):
    pose = np.array([0.4, 0.2, 0.3, 0.0, 0.0, 0.0, 1.0])
    return SimpleNamespace(
        motion_blocked=True, note=note, pre_pose=pose.copy(), post_pose=pose.copy(),
    )


def _closed_recovery():
    recovery = VisualGraspRecovery(VisualGraspConfig())
    recovery.closed = True
    recovery.close_completed = True
    recovery.probed = True
    recovery.ever_held = True
    recovery.grasp_index = 0
    recovery.check_state = "HELD"
    recovery.check_reason = "earlier measured lift"
    return recovery


def _prepare_adjustment(recovery, token="ROTATE_CCW"):
    return recovery.prepare(
        token, "UNKNOWN", index=1, motion="LIFT",
        hand_feedback={"gripper_command_name": "CLOSED", "hand_action_status": "completed"},
        retention_check={"state": "UNKNOWN", "reason": "blocked step, no new evidence"},
    )


def test_blocked_move_with_previewed_relief_allows_one_guard_approved_adjustment():
    recovery = _closed_recovery()
    recovery.capture(
        "MV_UP", _blocked_move(RELIEF_NOTE),
        step=7, front=None, wrist=None, target="durian",
    )
    check = recovery.evidence_request("right", 8, "LIFT")
    assert check["last_move_blocked"] is True
    assert check["blocked_relief"] is True
    action = _prepare_adjustment(recovery)
    assert action.token == "ROTATE_CCW"
    assert "Blocked-motion relief" in action.note


def test_blocked_move_without_a_previewed_relief_stays_held():
    recovery = _closed_recovery()
    recovery.capture(
        "MV_UP",
        _blocked_move("motion blocked: right: IK position error 2.1 mm exceeds 2.0 mm"),
        step=7, front=None, wrist=None, target="durian",
    )
    check = recovery.evidence_request("right", 8, "LIFT")
    assert check["last_move_blocked"] is True
    assert check["blocked_relief"] is False
    assert _prepare_adjustment(recovery).token == "STILL"


def test_blocked_move_relief_never_lowers_a_possibly_held_object():
    recovery = _closed_recovery()
    recovery.capture(
        "MV_UP", _blocked_move(RELIEF_NOTE),
        step=7, front=None, wrist=None, target="durian",
    )
    assert _prepare_adjustment(recovery, "MV_DOWN").token == "STILL"


def test_completed_release_clears_the_measured_fruit_offset():
    runner, _, _ = runner_for(
        [reply("GRASP", "CONTACT"), reply("MV_UP", "CONTACT"), reply("RELEASE", "HELD")],
        reviews={1: "CONTACT", 2: "HELD"},
    )
    plugin = SimpleNamespace(clear_fruit_offset=Mock())
    runner.adaptive_grasp_plugin = plugin
    runner.run()
    plugin.clear_fruit_offset.assert_called_once_with("right")


def test_prompt_offers_the_relief_instead_of_forcing_still():
    script = [
        ("GRASP", "CONTACT"),
        ("MV_UP", "CONTACT"),
        ("MV_UP", "HELD"),
        ("MV_RIGHT", "UNKNOWN"),
    ]
    runner, client, logger = runner_for([reply(token, state) for token, state in script])
    controller = runner.arms["right"].controller

    def review(client_arg, check, front, wrist, **kwargs):
        if check["step"] == 2:
            controller.block_up = True
            controller.block_note = RELIEF_NOTE
        return {
            "state": {1: "CONTACT", 2: "HELD", 3: "UNKNOWN"}[check["step"]],
            "reason": "scripted independent evidence",
            "retry_adjustment": "UNKNOWN",
        }

    runner.agent.grasp_verifier = review
    runner.run()
    assert "guard-approved small adjustment" in client.prompts[3]
    assert "UNKNOWN or PROBE_READY without an available probe budget means STILL" not in client.prompts[3]
    assert logger.records[3]["right"]["act"] == "MV_RIGHT"
