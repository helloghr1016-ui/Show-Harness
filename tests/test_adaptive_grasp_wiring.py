"""Exercise skill scheduling and retention checks with no robot or planning service."""

from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest

from core.v0_types import Subgoal
from core.vlm.dual_roles import DualControllerAgent
from interpreters.real_atomic_controller import AtomicStepResult
from scripts import run_real_dual
from tests.test_dual_failed_cleanup import _environment
from tests.test_view_guidance import Client
from tests.test_visual_grasp_recovery import reply, runner_for
from tests.test_linker_hand_feedback import RELEASE_POSE
from tests.test_linker_active_sides import left_runner
from plugins.adaptive_grasp import AdaptiveGraspPlugin


TOKEN = "ADAPTIVE_GRASP"
ROOT = Path(__file__).resolve().parents[1]


class FakeSkill:
    def __init__(self, *, enabled=True, fail=False):
        self.enabled = enabled
        self.fail = fail
        self.calls = []
        self.before_execute = lambda: None

    def action_tokens(self, side):
        return (TOKEN,) if self.enabled and side == "right" else ()

    def render_prompt(self):
        return "ADAPTIVE_GRASP approaches and closes; then verify retention." if self.enabled else ""

    def render_status(self, side, subgoal):
        if not self.enabled or side != "right" or not subgoal:
            return ""
        if str(subgoal.get("motion", "")).upper() != "GRASP":
            return ""
        return "SKILL STATUS: budget visible."

    def execute(self, **kwargs):
        self.before_execute()
        self.calls.append(kwargs)
        if self.fail:
            result = AtomicStepResult(
                token=TOKEN, kind="skill", motion_blocked=True, note="No reachable grasp plan",
            )
        else:
            result = kwargs["controller"].step("GRASP")
            result.token = TOKEN
            result.kind = "skill"
            result.done = True  # Even a skill claiming DONE cannot advance its stage.
        result.skill_closed = not self.fail
        result.skill_record = {"skill": "adaptive_grasp", "status": "failed" if self.fail else "closed"}
        return result


def mount_skill(replies, *, fail=False, both_arms=False):
    runner, client, logger = runner_for(replies)
    plugin = FakeSkill(fail=fail)
    runner.adaptive_grasp_plugin = plugin
    runner.agent.adaptive_grasp_plugin = plugin
    runner.agent.tokens_by_side["right"] += (TOKEN,)
    runner.agent.tokens += (TOKEN,)
    if both_arms:
        original_plan = runner.planner.plan

        def plan(*args, **kwargs):
            tracks, raw = original_plan(*args, **kwargs)
            return {side: list(tracks["right"]) for side in runner.arms}, raw

        runner.planner.plan = plan
    return runner, plugin, client, logger


@pytest.mark.parametrize("enabled", [False, True])
def test_agent_offers_skill_only_on_supported_arm_and_renders_contract(enabled):
    client = Client([{"left": "STILL", "right": TOKEN if enabled else "STILL", "reasoning": ""}])
    agent = DualControllerAgent(
        client=client,
        prompt_template=(ROOT / "prompts/controller_dual.txt").read_text(),
        common_context="",
        adaptive_grasp_plugin=FakeSkill(enabled=enabled),
    )
    image = np.zeros((8, 8, 3), np.uint8)
    decision = agent.decide("Pick up the object", {}, {}, {}, {}, {}, {}, image, image, image)
    schema = client.requests[0][1]["schema"]
    assert TOKEN not in schema["properties"]["left"]["enum"]
    assert (TOKEN in schema["properties"]["right"]["enum"]) == enabled
    assert ("approaches and closes" in agent.last_prompt) == enabled
    assert decision.tokens["right"] == (TOKEN if enabled else "STILL")


def test_agent_renders_skill_budget_for_the_grasp_arm():
    client = Client([{"left": "STILL", "right": TOKEN, "reasoning": ""}])
    agent = DualControllerAgent(
        client=client,
        prompt_template=(ROOT / "prompts/controller_dual.txt").read_text(),
        common_context="",
        adaptive_grasp_plugin=FakeSkill(enabled=True),
    )
    image = np.zeros((8, 8, 3), np.uint8)
    subgoals = {
        "left": None,
        "right": {"id": "g1", "target": "cup", "affordance": "body",
                  "motion": "GRASP", "description": "grasp cup", "completion": "held"},
    }
    agent.decide(
        "Pick up the cup", subgoals, {"left": "OPEN", "right": "OPEN"},
        {"left": "none", "right": "none"},
        {"left": "", "right": ""},
        {"left": None, "right": None},
        {"left": None, "right": None},
        image, image, image,
    )
    assert "SKILL STATUS: budget visible." in agent.last_prompt


def test_skill_close_stays_in_grasp_until_probe_and_fresh_retention_evidence():
    runner, plugin, _, logger = mount_skill([
        reply(TOKEN), reply("DONE", "HELD"), reply("MV_UP", "CONTACT"),
        reply("DONE", "HELD"), reply("MV_UP", "HELD"),
    ])
    runner.run()
    records = [record["right"] for record in logger.records]
    assert [record["act"] for record in records] == [TOKEN, "STILL", "MV_UP", "DONE", "MV_UP"]
    assert "done" not in records[0]
    assert records[0]["skill"]["status"] == "closed"
    assert records[3]["done"]
    assert records[4]["stage"] == "LIFT"
    assert runner.visual_grasp["right"].before_close["step"] == 0
    assert runner.arms["right"].index == 1
    assert len(plugin.calls) == 1
    assert plugin.calls[0]["subgoal"].motion == "GRASP"
    assert plugin.calls[0]["step_idx"] == 0
    assert plugin.calls[0]["run_dir"] == logger.run_dir


def test_peer_is_held_before_recovery_can_reserve_or_execute_a_descent():
    response = reply(TOKEN)
    response.update(left="MV_DOWN", left_reference_view="BOTH")
    runner, plugin, _, logger = mount_skill([response], both_arms=True)
    runner.run()
    assert len(plugin.calls) == 1
    assert runner.arms["left"].controller.steps == [("RELEASE", None)]
    assert runner.visual_grasp["left"].descent_commanded_m == 0
    assert logger.records[0]["left"]["act"] == "STILL"
    assert logger.records[0]["left"]["src"] == "adaptive_grasp_wait"
    assert runner.arms["left"].index == 0


def test_failed_skill_is_recorded_and_stale_done_cannot_advance():
    runner, plugin, _, logger = mount_skill([reply(TOKEN), reply("DONE", "HELD")], fail=True)
    runner.run()
    assert len(plugin.calls) == 1
    assert logger.records[0]["right"]["skill"]["status"] == "failed"
    assert logger.records[0]["right"]["motion_blocked"]
    assert runner.arms["right"].index == 0
    assert not runner.visual_grasp["right"].closed
    assert "No reachable grasp plan" in runner.arms["right"].execution_note


@pytest.mark.parametrize("reports_blocked", [False, True])
def test_unsettled_close_latches_possible_retention_until_independent_empty(reports_blocked):
    runner, plugin, _, logger = mount_skill([
        reply(TOKEN), reply("MV_UP", "CONTACT"), reply("MV_FWD"),
        reply("RELEASE"), reply("DONE", "HELD"), reply("STILL", "EMPTY"),
    ])
    runner.config.max_blocked_steps = 10
    execute = plugin.execute

    def unsettled_close(**kwargs):
        result = execute(**kwargs)
        kwargs["controller"].feedback.update(
            gripper_command_name="UNKNOWN", hand_action_status="unsettled",
        )
        result.motion_blocked = reports_blocked
        return result

    plugin.execute = unsettled_close
    reviews = []
    review = runner.agent.grasp_verifier

    def retain_review(client, check, *args, **kwargs):
        reviews.append(check)
        return review(client, check, *args, **kwargs)

    runner.agent.grasp_verifier = retain_review
    runner.run()
    records = [record["right"] for record in logger.records]
    assert [record["act"] for record in records] == [TOKEN, "STILL", "STILL", "STILL", "STILL", "RELEASE"]
    assert records[0]["motion_blocked"]
    assert reviews[0]["before_close"]["step"] == 0
    assert all(not check["probed"] for check in reviews)
    assert runner.arms["right"].index == 0
    assert not runner.visual_grasp["right"].closed
    assert runner.visual_grasp["right"].retries == 1
    assert [token for token, _ in runner.arms["right"].controller.steps] == ["RELEASE", "GRASP", "RELEASE"]


def prepare_direct_dispatch(runner):
    for side, arm in runner.arms.items():
        arm.subgoals = [Subgoal("grasp", "object", "body", "GRASP", "Grasp it", "Object held")]
        arm.controller.step("RELEASE")
    runner._skill_obs = runner.session.get_observation()


@pytest.mark.parametrize("condition", ["hand_open", "motion"])
def test_completed_release_clears_only_the_open_prerequisite(condition):
    runner, _, _, _ = mount_skill([])
    prepare_direct_dispatch(runner)
    arm = runner.arms["right"]
    blocked = runner._skill_rejected("right", "open needed" if condition == "hand_open" else "IK failed",
                                    blocked_condition=condition)
    runner._note_blocked_reach(arm, blocked)
    runner._note_blocked_reach(arm, arm.controller.step("RELEASE"))
    assert bool(arm.execution_note) == (condition == "motion")
    assert arm.blocked_condition == ("motion" if condition == "motion" else "")


@pytest.mark.parametrize("action", ["STILL", "MV_BACK", "unsettled", "noop", "blocked"])
def test_open_prerequisite_requires_a_real_completed_release(action):
    runner, _, _, _ = mount_skill([])
    prepare_direct_dispatch(runner)
    arm = runner.arms["right"]
    runner._note_blocked_reach(arm, runner._skill_rejected("right", "open needed", blocked_condition="hand_open"))
    result = arm.controller.step(action if action in ("STILL", "MV_BACK") else "RELEASE")
    if action == "unsettled":
        arm.controller.feedback.update(hand_action_status="unsettled", gripper_command_name="UNKNOWN")
    if action == "noop":
        result.note = "gripper open (noop)"
    if action == "blocked":
        result.motion_blocked = True
    runner._note_blocked_reach(arm, result)
    assert arm.execution_note


def test_open_prerequisite_cannot_replace_an_unresolved_motion_failure():
    runner, _, _, _ = mount_skill([])
    prepare_direct_dispatch(runner)
    arm = runner.arms["right"]
    runner._note_blocked_reach(arm, runner._skill_rejected("right", "IK failed"))
    runner._note_blocked_reach(arm, runner._skill_rejected("right", "open needed", blocked_condition="hand_open"))
    runner._note_blocked_reach(arm, arm.controller.step("RELEASE"))
    assert arm.blocked_condition == "motion" and "IK failed" in arm.execution_note


def unsettle_opens(controller, count):
    controller.robot.release_primitive = RELEASE_POSE
    step = controller.step
    attempts = []

    def execute(token, **kwargs):
        result = step(token, **kwargs)
        if token == "RELEASE":
            attempts.append(token)
            if count is None or len(attempts) <= count:
                controller.feedback.update(hand_action_status="unsettled", gripper_command_name="UNKNOWN")
        return result

    controller.step = execute
    return attempts


def test_unsettled_initial_open_recovers_without_vlm_calls_then_skill_can_start():
    runner, plugin, client, logger = mount_skill([reply(TOKEN)])
    runner.max_steps = 3
    attempts = unsettle_opens(runner.arms["right"].controller, 2)
    runner.run()
    assert len(attempts) == 3  # initial OPEN and two bounded retries
    assert len(client.prompts) == 1 and len(plugin.calls) == 1
    assert [r["right"]["act"] for r in logger.records] == ["RELEASE", "RELEASE", TOKEN]
    assert logger.records[0]["right"]["blocked_steps"] == 1
    assert "unresolved_motion" not in logger.records[1]["right"]
    assert runner.arms["right"].blocked_steps == 0
    assert runner.arms["right"].index == 0  # still needs the retention probe


def test_persistently_unsettled_open_stops_with_bounded_retries_without_model_waits():
    runner, plugin, client, logger = mount_skill([])
    runner.max_steps = 10
    attempts = unsettle_opens(runner.arms["right"].controller, None)
    runner.home_arm = Mock()
    runner.arms["left"].controller.sync_from_robot = Mock()
    result = runner.run()
    assert result.end_reason == "right: motion_blocked_needs_intervention"
    assert len(attempts) == 1 + runner.config.max_blocked_steps
    assert not client.prompts and not plugin.calls
    assert logger.records[-1]["right"]["blocked_condition"] == "hand_open"
    runner.home_arm.assert_called_once_with("left")


@pytest.mark.parametrize("state", ["closed", "reopening", "motion", "human", "wrong_primitive"])
def test_automatic_open_retry_respects_retention_motion_and_operator_state(state):
    runner, _, _, _ = mount_skill([])
    prepare_direct_dispatch(runner)
    arm = runner.arms["right"]
    unsettle_opens(arm.controller, None)
    arm.controller.step("RELEASE")
    if state in ("closed", "reopening"):
        setattr(runner.visual_grasp["right"], state, True)
    elif state == "motion":
        arm.execution_note, arm.blocked_condition = "IK failed", "motion"
    elif state == "human":
        runner.dagger_plugin = SimpleNamespace(enabled=True, has_intent=lambda: True)
    else:
        arm.controller.feedback["hand_primitive"] = "other_pose"
    assert runner._retry_unsettled_open("right", runner.session.get_observation()) is None


@pytest.mark.parametrize("reason", ["unsupported_arm", "wrong_stage", "closed", "disabled", "two_skills"])
def test_execution_boundary_rejects_invalid_invocations_without_moving_peer(reason):
    runner, plugin, _, _ = mount_skill([])
    prepare_direct_dispatch(runner)
    side = "left" if reason == "unsupported_arm" else "right"
    other = "right" if side == "left" else "left"
    if reason == "wrong_stage":
        runner.arms[side].subgoals[0].motion = "LIFT"
    if reason == "closed":
        runner.arms[side].controller.step("GRASP")
    if reason == "disabled":
        plugin.enabled = False
    prior = list(runner.arms[other].controller.steps)
    results = runner._execute({side: TOKEN, other: TOKEN if reason == "two_skills" else "MV_FWD"})
    assert results[side].motion_blocked
    assert not results[side].done
    assert results[side].skill_record["status"] == "rejected"
    assert not plugin.calls
    assert runner.arms[other].controller.steps == prior


def test_skill_executes_inside_shared_rig_motion_batch():
    runner, plugin, _, _ = mount_skill([])
    prepare_direct_dispatch(runner)
    active = []

    @contextmanager
    def batch():
        active.append(True)
        try:
            yield
        finally:
            active.pop()

    plugin.before_execute = lambda: active or pytest.fail("Skill ran outside the shared motion batch")
    runner.session.rig = SimpleNamespace(motion_batch=batch, motion_block_reason=None)
    result = runner._execute({"right": TOKEN, "left": "MV_FWD"})["right"]
    assert result.skill_closed
    assert not result.done
    assert runner.arms["left"].controller.steps == [("RELEASE", None)]
    assert not active


def test_skill_configuration_is_validated_before_connect_or_home():
    with _environment() as env:
        with patch.object(run_real_dual.AdaptiveGraspPlugin, "from_config", side_effect=ValueError("invalid skill")):
            with pytest.raises(ValueError, match="invalid skill"):
                run_real_dual.main()
    env.session.connect.assert_not_called()
    env.session.go_begin.assert_not_called()


def test_left_skill_retains_probe_and_verification_with_right_hardware_disabled():
    replies = [reply(TOKEN, side="left"), reply("DONE", "HELD", side="left"),
               reply("MV_UP", "CONTACT", side="left"), reply("DONE", "HELD", side="left"),
               reply("MV_UP", "HELD", side="left")]
    runner, right, _, logger = left_runner(replies)
    plugin = AdaptiveGraspPlugin(enabled=True, settings={"sides": ["left"]})
    fake = FakeSkill()
    plugin.execute = fake.execute
    runner.adaptive_grasp_plugin = runner.agent.adaptive_grasp_plugin = plugin
    runner.agent.tokens_by_side["left"] += (TOKEN,)
    runner.agent.tokens_by_side["right"] = ("STILL",)
    runner.agent.tokens += (TOKEN,)
    runner.run()
    assert [r["left"]["act"] for r in logger.records] == [TOKEN, "STILL", "MV_UP", "DONE", "MV_UP"]
    assert len(fake.calls) == 1 and fake.calls[0]["side"] == "left"
    assert runner.arms["left"].index == 1
    assert not right.calls
    runner.home_arm.assert_not_called()
    assert all(r["right"]["act"] == "STILL" for r in logger.records)
    assert runner.agent.tokens_by_side["right"] == ("STILL",)
