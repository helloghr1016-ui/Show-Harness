"""Real response replay through the hosted wire adapter and stereo point routing.

HTTP and stereo sampling are mocked. These tests establish format/routing and
guard behavior, not correct fruit localization or metric depth on archived RGB.
"""

import copy
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call

import numpy as np
import pytest

from core.vlm.depth_evidence import depth_action_rejection, depth_context, measure_depth_evidence
from core.vlm.depth_grounding import (
    POINT_NAMES,
    DepthGroundingError,
    grounding_schema,
    normalize_grounding,
)
from core.vlm.vlm_client import VLMClient, VLMParseError
from core.vlm.dual_roles import DualControllerAgent
from core.view_guidance import ViewGuidance
from tests.test_calibrated_depth import settings
from tests.test_visual_grasp_recovery import reply, runner_for

CASES = json.loads(
    (Path(__file__).parent / "fixtures/depth_grounding_responses_20261204.json").read_text()
)["steps"]
STAGE = {"id": "grasp_durian", "motion": "GRASP", "target": "durian"}


def canonical(side="right"):
    return {side: {**copy.deepcopy(CASES[-1]["expected_points"]), "reason": "visible surfaces"}}


def wire_client(responses, provider="OpenAI", api_dialect=None):
    client = VLMClient(
        base_url="https://unit.invalid",
        model="unit",
        api_key="unit-only",
        timeout_s=1,
        max_tokens=2048,
        temperature=0,
        provider=provider,
        api_dialect=api_dialect,
        max_retries=0,
    )
    client.session.post = Mock(
        side_effect=[
            SimpleNamespace(
                status_code=200,
                json=Mock(return_value={"choices": [{"message": {"content": text}}]}),
            )
            for text in responses
        ]
    )
    return client


def scene_and_frames():
    # Known synthetic heights allow checking delta propagation and the close veto.
    scene = SimpleNamespace(
        metadata={"depth_method": "foundation_stereo", "errors": {}},
        sample=Mock(
            side_effect=lambda view, uv: {
                "valid": True,
                "depth_m": 0.4,
                "world_point_m": [uv[0], uv[1], -uv[0]],
                "one_pixel_depth_error_m": 0.001,
            }
        ),
    )
    return scene, [np.full((16, 16, 3), i * 50, np.uint8) for i in range(3)]


@pytest.mark.parametrize("case", CASES, ids=lambda case: f"recorded-step-{case['step']:02}")
def test_all_23_real_responses_reach_the_correct_scene_points(case):
    original = copy.deepcopy(case["response"])
    client = wire_client([json.dumps(original)])
    scene, frames = scene_and_frames()
    record = measure_depth_evidence(client, scene, {"right": STAGE}, *frames)
    assert "error" not in record
    assert client.session.post.call_count == 1
    assert case["response"] == original
    assert record["grounding_normalizations"]
    expected = case["expected_points"]
    assert {name: record["grounding"]["right"][name] for name in POINT_NAMES} == expected
    assert scene.sample.call_args_list == [
        call("agentview" if name.startswith("front_") else "wrist_right", expected[name]["uv"])
        for name in POINT_NAMES
        if expected[name]["visible"]
    ]
    measured = record["sides"]["right"]
    if expected["front_fingers"]["visible"]:
        assert measured["target_minus_fingers_world_m"][2] == pytest.approx(
            expected["front_fingers"]["uv"][0] - expected["front_target"]["uv"][0]
        )
        assert '"target_minus_fingers_world_m"' in depth_context(record, "right")
    else:
        assert "target_minus_fingers_world_m" not in measured
        assert not measured["front_fingers"]["valid"]
    request = client.session.post.call_args.kwargs["json"]
    assert request["response_format"] == {"type": "json_object"}
    content = request["messages"][0]["content"]
    assert [part["type"] for part in content] == ["image_url"] * 3 + ["text"]
    assert json.dumps(grounding_schema({"right": STAGE}), ensure_ascii=False) in content[-1]["text"]
    assert (
        "grounding_schema" in record and record["grounding_attempts"][0]["status"] == "normalized"
    )


@pytest.mark.parametrize(
    "provider,dialect", [("openai", None), ("gemini", None), ("relay", "openai"), ("vllm", None)]
)
def test_json_schema_survives_provider_adaptation(provider, dialect):
    client = wire_client([json.dumps(canonical())], provider, dialect)
    schema = grounding_schema(["right"])
    client.complete_json("Locate surfaces", None, schema=schema)
    payload = client.session.post.call_args.kwargs["json"]
    if provider == "vllm":
        assert payload["guided_json"] == schema
        assert "response_format" not in payload
    else:
        assert "guided_json" not in payload
        assert json.dumps(schema) in payload["messages"][0]["content"][-1]["text"]


@pytest.mark.parametrize("side", ["left", "right"])
def test_flat_points_and_invisible_surfaces_are_accepted_without_retry(side):
    value = canonical(side)
    value[side]["wrist_target"] = {"visible": False, "uv": [0, 0]}
    client = wire_client([json.dumps(value)])
    scene, frames = scene_and_frames()
    record = measure_depth_evidence(client, scene, {side: STAGE}, *frames)
    assert not record["grounding_normalizations"]
    assert client.session.post.call_count == 1 and scene.sample.call_count == 3
    assert scene.sample.call_args.args[0] == f"wrist_{side}"
    assert not record["sides"][side]["wrist_target"]["valid"]
    assert "error" not in record


def test_localization_prompt_keeps_contact_region_without_execution_instructions():
    stage = {**STAGE, "affordance": "exposed midsection", "description": "LONG EXECUTION PLAN",
             "completion": "LONG RETENTION RULES"}
    client = wire_client([json.dumps(canonical())])
    scene, frames = scene_and_frames()
    record = measure_depth_evidence(client, scene, {"right": stage}, *frames)
    prompt = record["grounding_prompt"]
    assert "exposed midsection" in prompt and "durian" in prompt and "GRASP" in prompt
    assert "LONG EXECUTION PLAN" not in prompt and "LONG RETENTION RULES" not in prompt
    assert stage["description"] == "LONG EXECUTION PLAN"
    assert "error" not in record and client.session.post.call_count == 1


def test_left_wrist_b_maps_only_to_left_and_c_is_rejected():
    group = copy.deepcopy(CASES[2]["response"]["right"])
    group["B"] = group.pop("C")
    value, _ = normalize_grounding({"left": group}, {"left": STAGE})
    assert value["left"]["wrist_target"] == CASES[2]["expected_points"]["wrist_target"]
    group["C"] = group.pop("B")
    with pytest.raises(DepthGroundingError, match="wrong-arm"):
        normalize_grounding({"left": group}, {"left": STAGE})


@pytest.mark.parametrize(
    "field,value",
    [
        ("visible", "true"),
        ("visible", 1),
        ("visible", None),
        ("uv", [True, 0.5]),
        ("uv", ["0.5", 0.5]),
        ("uv", [float("nan"), 0.5]),
        ("uv", [float("inf"), 0.5]),
        ("uv", [-0.01, 0.5]),
        ("uv", [1.01, 0.5]),
        ("uv", [0.5]),
        ("uv", [0.5, 0.5, 0.5]),
        ("uv", None),
    ],
)
def test_malformed_coordinates_or_visibility_never_reach_stereo(field, value):
    bad = canonical()
    bad["right"]["front_target"][field] = value
    client = wire_client([json.dumps(bad)] * 2)
    scene, frames = scene_and_frames()
    record = measure_depth_evidence(client, scene, {"right": STAGE}, *frames)
    assert record["error_kind"] == "grounding_schema" and client.session.post.call_count == 2
    scene.sample.assert_not_called()
    assert depth_action_rejection("GRASP", "GRASP", record, "right", 0.025)
    assert "Malformed depth grounding" in depth_context(record, "right")


@pytest.mark.parametrize(
    "change",
    [
        "missing_point",
        "extra_arm",
        "two_views",
        "two_fingers",
        "mixed_layout",
        "wrong_wrist",
        "wrong_stage",
    ],
)
def test_ambiguous_missing_and_cross_arm_structures_are_rejected(change):
    value = copy.deepcopy(CASES[0]["response"])
    arm = value["right"]
    if change == "missing_point":
        del arm["wrist"]["target"]
    elif change == "extra_arm":
        value["left"] = copy.deepcopy(arm)
    elif change == "two_views":
        arm["A"] = copy.deepcopy(arm["front"])
    elif change == "two_fingers":
        arm["wrist"]["inner_finger_pad"] = copy.deepcopy(arm["wrist"]["finger_pad"])
    elif change == "mixed_layout":
        arm["front_target"] = copy.deepcopy(arm["front"]["target"])
    elif change == "wrong_wrist":
        arm["wrist"]["image"] = "B"
    else:
        arm["stage"] = "place_durian"
    with pytest.raises(DepthGroundingError):
        normalize_grounding(value, {"right": STAGE})


@pytest.mark.parametrize("first", ['{"right": {}}', "not JSON", "[]"])
def test_one_correction_retries_the_same_images_before_any_measurement(first):
    client = wire_client([first, json.dumps(canonical())])
    scene, frames = scene_and_frames()
    sample = scene.sample.side_effect

    def after_corrected_reply(view, uv):
        assert client.session.post.call_count == 2
        return sample(view, uv)

    scene.sample.side_effect = after_corrected_reply
    record = measure_depth_evidence(client, scene, {"right": STAGE}, *frames)
    assert "error" not in record and scene.sample.call_count == 4
    assert [attempt["status"] for attempt in record["grounding_attempts"]] == [
        "invalid_format",
        "accepted",
    ]
    first_request, second_request = [
        c.kwargs["json"]["messages"][0]["content"] for c in client.session.post.call_args_list
    ]
    assert first_request[:3] == second_request[:3]
    assert "FORMAT CORRECTION" in second_request[-1]["text"]


def test_request_failure_is_not_retried_or_mislabeled_as_invisibility():
    scene, frames = scene_and_frames()
    client = SimpleNamespace(complete_json=Mock(side_effect=RuntimeError("HTTP retries exhausted")))
    record = measure_depth_evidence(client, scene, {"right": STAGE}, *frames)
    assert record["error_kind"] == "grounding_request"
    assert "HTTP retries exhausted" in record["error"]
    client.complete_json.assert_called_once()
    scene.sample.assert_not_called()


def test_missing_stereo_is_not_retried_as_a_format_failure():
    scene, frames = scene_and_frames()
    scene.sample = Mock(return_value={"valid": False, "reason": "stereo capture unavailable"})
    client = wire_client([json.dumps(canonical())])
    record = measure_depth_evidence(client, scene, {"right": STAGE}, *frames)
    assert client.session.post.call_count == 1
    assert "error_kind" not in record and "error" not in record
    assert record["sides"]["right"]["front_target"]["reason"] == "stereo capture unavailable"
    assert depth_action_rejection("GRASP", "GRASP", record, "right", 0.025)


def test_both_arms_are_validated_before_either_is_sampled():
    good = {**canonical("left"), **canonical("right")}
    bad = copy.deepcopy(good)
    del bad["right"]["wrist_fingers"]
    client = wire_client([json.dumps(bad), json.dumps(good)])
    scene, frames = scene_and_frames()
    sample = scene.sample.side_effect

    def after_both_valid(view, uv):
        assert client.session.post.call_count == 2
        return sample(view, uv)

    scene.sample.side_effect = after_both_valid
    record = measure_depth_evidence(client, scene, {"left": STAGE, "right": STAGE}, *frames)
    assert "error" not in record
    assert [c.args[0] for c in scene.sample.call_args_list] == [
        "agentview",
        "agentview",
        "wrist_left",
        "wrist_left",
        "agentview",
        "agentview",
        "wrist_right",
        "wrist_right",
    ]


def test_nonobject_json_retains_raw_text_for_format_retry_diagnostics():
    client = wire_client(["[]"])
    with pytest.raises(VLMParseError) as error:
        client.complete_json("Return JSON", None)
    assert error.value.raw_text == "[]"


def test_carry_offset_is_measured_only_where_a_held_object_can_leave_the_front_view():
    record = {
        "sides": {
            "right": {
                "front_target": {"valid": True, "world_point_m": [0.37, -0.05, -0.45]},
            }
        }
    }
    move = depth_context(
        record, "right", eef_pos=[0.34, -0.28, -0.11], motion="MOVE"
    )
    assert "CALIBRATED CARRY OFFSET" in move
    delta = json.dumps(
        (np.array([0.37, -0.05, -0.45]) - np.array([0.34, -0.28, -0.11])).tolist()
    )
    assert f"target_minus_hand_world_m={delta}" in move
    assert "horizontal_distance_m=0.2319" in move
    assert "+Y MV_LEFT" in move and "MV_FWD" in move
    assert "does not prove retention" in move
    place = depth_context(
        record, "right", eef_pos=[0.34, -0.28, -0.11], motion="PLACE"
    )
    assert "CALIBRATED CARRY OFFSET" in place
    # GRASP/LIFT targets are the object itself, and the reach is judged visually.
    assert "CALIBRATED CARRY OFFSET" not in depth_context(
        record, "right", eef_pos=[0.34, -0.28, -0.11], motion="GRASP"
    )
    assert "CALIBRATED CARRY OFFSET" not in depth_context(
        record, "right", eef_pos=[0.34, -0.28, -0.11], motion="LIFT"
    )


def test_carry_offset_uses_the_grasped_object_point_when_available():
    record = {
        "sides": {
            "right": {
                "front_target": {"valid": True, "world_point_m": [0.44, -0.10, -0.45]},
            }
        }
    }
    text = depth_context(
        record, "right", eef_pos=[0.40, -0.30, -0.30], eef_quat=[0.0, 0.0, 0.0, 1.0],
        motion="PLACE", fruit_offset_tcp=[0.0, 0.07, 0.0],
    )
    assert "held_object_point_world_m" in text
    # Object point [0.40, -0.23, -0.30]; target minus object horizontally
    # [0.04, 0.13] -> 0.136 m, versus the 0.20 m measured from the bare TCP.
    assert "horizontal_distance_m=0.1360" in text
    assert "target_minus_object_world_m" in text
    # The grasp plugin returns a numpy array; it must be used, not silently
    # discarded in favour of the bare TCP.
    numpy_offset = depth_context(
        record, "right", eef_pos=[0.40, -0.30, -0.30], eef_quat=[0.0, 0.0, 0.0, 1.0],
        motion="PLACE", fruit_offset_tcp=np.array([0.0, 0.07, 0.0]),
    )
    assert "held_object_point_world_m" in numpy_offset
    assert "horizontal_distance_m=0.1360" in numpy_offset
    # Without a usable orientation the measured TCP is used instead.
    fallback = depth_context(
        record, "right", eef_pos=[0.40, -0.30, -0.30], motion="PLACE",
        fruit_offset_tcp=[0.0, 0.07, 0.0],
    )
    assert "held_object_point_world_m" not in fallback
    assert "target_minus_hand_world_m" in fallback


def test_carry_offset_requires_a_valid_target_and_a_finite_tcp():
    record = {
        "sides": {
            "right": {
                "front_target": {"valid": True, "world_point_m": [0.37, -0.05, -0.45]},
            }
        }
    }
    assert "CALIBRATED CARRY OFFSET" not in depth_context(
        record, "right", eef_pos=[0.34, -0.28], motion="MOVE"
    )
    assert "CALIBRATED CARRY OFFSET" not in depth_context(
        record, "right", eef_pos=[0.34, True, -0.11], motion="MOVE"
    )
    assert "CALIBRATED CARRY OFFSET" not in depth_context(
        record, "right", eef_pos=[0.34, float("nan"), -0.11], motion="MOVE"
    )
    invalid = {
        "sides": {
            "right": {
                "front_target": {"valid": False, "reason": "contact surface not visibly localized"},
            }
        }
    }
    assert "CALIBRATED CARRY OFFSET" not in depth_context(
        invalid, "right", eef_pos=[0.34, -0.28, -0.11], motion="MOVE"
    )
    # No TCP measurement means no offset; a missing value is never zero distance.
    assert "CALIBRATED CARRY OFFSET" not in depth_context(record, "right", motion="MOVE")


def test_move_prompt_receives_the_calibrated_carry_offset():
    decision = {"left": "STILL", "left_reference_view": "NONE",
                "right": "MV_LEFT", "right_reference_view": "FRONT", "reasoning": "carry"}
    client = wire_client([json.dumps(canonical()), json.dumps(decision)])
    scene, frames = scene_and_frames()
    template = "{task}\n{stage_r}|{target_r}|{completion_r}\n{recovery_r}"
    agent = DualControllerAgent(client, template, "", view_guidance=ViewGuidance())
    move_stage = {**STAGE, "motion": "MOVE", "target": "Center of the metal tray"}
    result = agent.decide(
        "Pick durian", {"right": move_stage}, {}, {}, {}, {},
        {"right": {"eef_pos": [0.0, 0.0, 0.0]}},
        *frames, depth_scene=scene,
    )
    assert result.tokens["right"] == "MV_LEFT"
    assert "CALIBRATED CARRY OFFSET" in agent.last_prompt
    assert "do not hold merely because the fruit is not visible" in agent.last_prompt


def test_dual_decision_separates_depth_and_policy_http_timings():
    decision = {"left": "STILL", "left_reference_view": "NONE",
                "right": "MV_LEFT", "right_reference_view": "FRONT", "reasoning": "clear route"}
    client = wire_client([json.dumps(canonical()), json.dumps(decision)])
    scene, frames = scene_and_frames()
    agent = DualControllerAgent(client, "{task}", "", view_guidance=ViewGuidance())
    result = agent.decide("Pick durian", {"right": STAGE}, {}, {}, {}, {}, {}, *frames, depth_scene=scene)
    timings = result.payload["timings"]
    assert timings["depth"]["requests"] == timings["policy"]["requests"] == 1
    assert timings["grasp"]["requests"] == 0
    assert sum(phase["retries"] for phase in timings.values()) == 0
    assert all(phase["elapsed_s"] >= phase["http_s"] for phase in timings.values())
    assert result.payload["latency_s"] >= result.payload["policy_latency_s"]
    assert client.session.post.call_count == 2
    assert result.tokens["right"] == "MV_LEFT" and scene.sample.call_count == 4


@pytest.mark.parametrize("malformed", [False, True])
def test_runner_still_vetoes_close_for_high_fingers_or_failed_grounding(malformed, capsys):
    runner, policy, logger = runner_for([reply("GRASP", "CONTACT")])
    scene, _ = scene_and_frames()
    scene.provider = SimpleNamespace(config=settings())
    scene.sample = Mock(
        side_effect=[
            {"valid": True, "world_point_m": [0, 0, -0.4], "one_pixel_depth_error_m": 0.001},
            {"valid": True, "world_point_m": [0, 0, -0.3], "one_pixel_depth_error_m": 0.001},
            {"valid": True, "depth_m": 0.2},
            {"valid": True, "depth_m": 0.2},
        ]
    )
    wire = wire_client(['{"right": {}}'] * 2 if malformed else [json.dumps(canonical())])
    observed = runner.session.get_observation
    runner.session.get_observation = lambda: {**observed(), "depth_scene": scene}
    runner.agent.depth_grounder = lambda _client, *args, **kwargs: measure_depth_evidence(
        wire, *args, **kwargs
    )
    runner.run()
    assert runner.arms["right"].controller.calls == ["RELEASE"]
    assert logger.records[0]["right"]["act"] == "STILL"
    assert logger.records[0]["right"]["depth_rejection"]
    assert logger.records[0]["timings"]["depth"]["requests"] == (2 if malformed else 1)
    assert "policy_latency_s" in logger.records[0]
    if malformed:
        assert "Depth grounding failed after 2 attempts" in capsys.readouterr().out
        scene.sample.assert_not_called()
    else:
        measured = logger.records[0]["depth_evidence"]["sides"]["right"]
        assert measured["target_minus_fingers_world_m"][2] == pytest.approx(-0.1)
        assert '"target_minus_fingers_world_m"' in policy.prompts[0]
