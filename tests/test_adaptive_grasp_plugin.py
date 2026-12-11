"""Metric capture, target freshness, skill gates and driver-fault propagation."""

from pathlib import Path
from types import SimpleNamespace
import sys
import threading
from unittest.mock import Mock, patch

import cv2
import numpy as np
import pytest

from core.v0_types import Subgoal
from interpreters.real_atomic_controller import AtomicStepResult
from plugins.adaptive_grasp import AdaptiveGraspPlugin
from plugins.adaptive_grasp.backend import PlanningPreflightError
from plugins.adaptive_grasp.capture import GraspCapture, ground_target, verify_current_image


def snapshot(depth=0.4):
    return GraspCapture(
        np.full((20, 30, 3), [11, 22, 33], dtype=np.uint8),
        np.full((20, 30), depth), np.array([[500, 0, 15], [0, 500, 10], [0, 0, 1]]),
        np.eye(4), {"calibration_digest": "same"}, 0.06, 0.02, 0.015,
    )


def stage():
    return Subgoal("g1", "cup", "body", "GRASP", "grasp cup", "cup follows hand")


def observation():
    capture = snapshot()
    height, width = capture.depth_m.shape
    maps = np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32))
    calibration = SimpleNamespace(parent_frame="calibration_world", parent_T_rect_left=np.eye(4),
                                  baseline_m=0.06)
    matcher = SimpleNamespace(calibration=calibration, maps=[maps], K=capture.intrinsic)
    provider = SimpleNamespace(
        config=SimpleNamespace(max_age_s=0.2, max_surface_spread_m=0.02, max_depth_uncertainty_m=0.015),
        matchers={"agentview": matcher}, bundle=SimpleNamespace(digest="same"),
    )
    scene = SimpleNamespace(
        captured_at=100.0, provider=provider,
        pairs={"agentview": {"images": [capture.rgb.copy(), np.zeros_like(capture.rgb)],
                             "metadata": {"sequence": 42}}},
        depths={"agentview": [capture.depth_m.copy(), np.full_like(capture.depth_m, 0.7)]},
    )
    return {"depth_scene": scene, "agentview_image": np.zeros((5, 5, 3), dtype=np.uint8)}


def config():
    return {
        "hardware": "linker", "plugins": {"adaptive_grasp": True, "gesture": False},
        "view_guidance": {"profile": "linker_front_base_v1", "wrist_left": "contact_only",
                          "wrist_right": "contact_only"}, "motion_frame": "base",
        "visual_grasp_recovery": {"enabled": True}, "calibrated_depth": {"enabled": True},
        "linker": {"cameras": {"front": "head_left", "wrist_left": "left_left",
                               "wrist_right": "right_left"}},
        "adaptive_grasp": {"python_executable": sys.executable,
                           "calibration_world_to_runtime_world": np.eye(4).tolist()},
    }


def test_disabled_is_inert():
    plugin = AdaptiveGraspPlugin.from_config({"adaptive_grasp": "bad"}, "piper", mode="A")
    plugin.bind_session(object())
    assert not plugin.enabled
    assert plugin.action_tokens("right") == ()
    assert plugin.render_prompt() == plugin.render_planner_prompt() == ""


def test_bind_session_prefers_front_only_capture():
    calls = []
    session = SimpleNamespace(
        get_observation=lambda: calls.append("all") or {},
        get_grasp_observation=lambda: calls.append("front") or {},
    )
    plugin = AdaptiveGraspPlugin(enabled=True)
    plugin.bind_session(session)
    assert plugin.capture_observation() == {}
    assert calls == ["front"]


def test_config_requires_registration_and_supported_runtime():
    cfg = config()
    plugin = AdaptiveGraspPlugin.from_config(cfg, "linker")
    assert plugin.action_tokens("right") == ("ADAPTIVE_GRASP",)
    assert plugin.action_tokens("left") == ()
    with pytest.raises(ValueError, match="mode B"):
        AdaptiveGraspPlugin.from_config(cfg, "linker", mode="A")
    cfg["adaptive_grasp"].pop("calibration_world_to_runtime_world")
    with pytest.raises(ValueError):
        AdaptiveGraspPlugin.from_config(cfg, "linker")


def test_adaptive_grasp_settings_accept_device_and_planning_threads():
    cfg = config()
    cfg["adaptive_grasp"].update(device="cuda", planning_threads=3)
    plugin = AdaptiveGraspPlugin.from_config(cfg, "linker")
    assert plugin.settings["device"] == "cuda"
    assert plugin.settings["planning_threads"] == 3
    cfg["adaptive_grasp"]["device"] = "gpu"
    with pytest.raises(ValueError, match="device"):
        AdaptiveGraspPlugin.from_config(cfg, "linker")
    cfg["adaptive_grasp"]["device"] = "cuda"
    cfg["adaptive_grasp"]["planning_threads"] = 0
    with pytest.raises(ValueError, match="planning_threads"):
        AdaptiveGraspPlugin.from_config(cfg, "linker")


def test_left_skill_is_explicitly_enabled_and_offers_no_right_action():
    cfg = config()
    cfg["adaptive_grasp"]["sides"] = ["left"]
    cfg["linker"]["active_sides"] = ["left"]
    plugin = AdaptiveGraspPlugin.from_config(cfg, "linker")
    assert plugin.action_tokens("left") == ("ADAPTIVE_GRASP",)
    assert plugin.action_tokens("right") == ()
    assert "only on LEFT" in plugin.render_prompt()
    assert "O6 hands: left" in plugin.render_planner_prompt()


@pytest.mark.parametrize("sides", [[], ["right", "right"], ["unknown"], "left", ["right"]])
def test_left_only_runtime_rejects_invalid_or_disabled_skill_sides(sides):
    cfg = config()
    cfg["linker"]["active_sides"] = ["left"]
    cfg["adaptive_grasp"]["sides"] = sides
    with pytest.raises(ValueError, match="sides"):
        AdaptiveGraspPlugin.from_config(cfg, "linker")


def test_snapshot_preserves_rgb_and_metric_depth(tmp_path):
    image = snapshot()
    image.depth_m[0, 0] = np.nan
    image.save(tmp_path / "capture")
    loaded = cv2.imread(str(tmp_path / "capture/rgb.png"))
    np.testing.assert_array_equal(loaded[0, 0], [33, 22, 11])
    depth = cv2.imread(str(tmp_path / "capture/depth.png"), cv2.IMREAD_UNCHANGED)
    assert depth.dtype == np.uint16 and depth[0, 0] == 0 and depth[10, 15] == 400
    np.testing.assert_allclose(image.target_point((15, 10)), [0, 0, 0.4])


def test_target_rejects_high_depth_uncertainty():
    with pytest.raises(ValueError, match="uncertainty"):
        snapshot(1.0).target_point((15, 10))


def test_capture_uses_physical_left_pixels_and_registered_world(monkeypatch):
    monkeypatch.setattr("linker_lerobot.perception.grasp.time.monotonic", lambda: 100.0)
    obs = observation()
    registration = np.eye(4)
    registration[:3, 3] = [0.1, 0.2, 0.3]
    capture = GraspCapture.from_observation(obs, registration)
    np.testing.assert_array_equal(capture.rgb, snapshot().rgb)
    np.testing.assert_allclose(capture.target_point((15, 10)), [0.1, 0.2, 0.7])
    obs["depth_scene"].depths["agentview"][0][:] = 1
    assert capture.depth_m[10, 15] == 0.4


def test_front_capture_ignores_stale_wrist_pairs(monkeypatch):
    monkeypatch.setattr("linker_lerobot.perception.grasp.time.monotonic", lambda: 100.0)
    obs = observation()
    scene = obs["depth_scene"]
    scene.pairs["agentview"]["metadata"] = {
        "received_monotonic_s": [99.9, 99.9], "sequence": 42,
    }
    scene.pairs["wrist_right"] = {
        "images": [np.zeros_like(snapshot().rgb), np.zeros_like(snapshot().rgb)],
        "metadata": {"received_monotonic_s": [99.0, 99.0]},
    }
    # The scene-wide minimum would look stale; the front pair is fresh.
    scene.captured_at = 99.0
    capture = GraspCapture.from_observation(obs, np.eye(4))
    np.testing.assert_array_equal(capture.rgb, snapshot().rgb)


def test_front_capture_rejects_stale_agentview_pair(monkeypatch):
    monkeypatch.setattr("linker_lerobot.perception.grasp.time.monotonic", lambda: 100.0)
    obs = observation()
    obs["depth_scene"].pairs["agentview"]["metadata"] = {
        "received_monotonic_s": [99.0, 99.0],
    }
    with pytest.raises(ValueError, match="stale"):
        GraspCapture.from_observation(obs, np.eye(4))


@pytest.mark.parametrize("changed", [False, True])
def test_final_image_check_detects_movement_after_grounding(monkeypatch, changed):
    monkeypatch.setattr("linker_lerobot.perception.grasp.time.monotonic", lambda: 100.0)
    obs = observation()
    if changed:
        obs["depth_scene"].pairs["agentview"]["images"][0][5:15, 10:20] = 200
        with pytest.raises(ValueError, match="Target image changed"):
            verify_current_image(obs, snapshot(), (5, 5, 20, 10))
    else:
        check = verify_current_image(obs, snapshot(), (5, 5, 20, 10))
        assert check["changed_fraction"] == 0
        assert check["source"] == {"sequence": 42}


def test_final_image_check_rejects_frame_that_expires_during_check(monkeypatch):
    clock = iter([100.0, 101.0])
    monkeypatch.setattr("linker_lerobot.perception.grasp.time.monotonic", lambda: next(clock))
    with pytest.raises(ValueError, match="Final grasp image is stale"):
        verify_current_image(observation(), snapshot(), (5, 5, 20, 10))


@pytest.mark.parametrize("values", [
    {"visible": False},
    {"visible": True, "point_uv": [True, 0.5], "bbox_xyxy": [0.1, 0.1, 0.9, 0.9]},
    {"visible": True, "point_uv": [0.95, 0.5], "bbox_xyxy": [0.1, 0.1, 0.9, 0.9]},
])
def test_rejects_ambiguous_or_invalid_grounding(values):
    client = Mock()
    client.complete_json.return_value = SimpleNamespace(payload={"json": values}, raw_text="")
    with pytest.raises(ValueError):
        ground_target(client, snapshot(), stage())


def invoke(tmp_path, *, moved=False, driver_fault=False, side="right"):
    cfg = config()
    cfg["adaptive_grasp"]["sides"] = [side]
    plugin = AdaptiveGraspPlugin.from_config(cfg, "linker", client=Mock())
    plugin.bind_session(SimpleNamespace(get_observation=lambda: {}))
    robot = Mock()
    robot.hand_feedback.return_value = {"gripper_command_name": "OPEN", "hand_action_status": "completed"}
    robot.get_ee_pose.return_value = np.array([0, 0, 0.4, 0, 0, 0, 1])
    controller = SimpleNamespace(robot=robot, gripper_closed=False)
    first, second = snapshot(), snapshot()
    if moved:
        second.depth_m[:] = 0.42
    result = AtomicStepResult("ADAPTIVE_GRASP", "gripper", skill_closed=True)
    with patch("plugins.adaptive_grasp.plugin.GraspCapture.from_observation", side_effect=[first, second]), \
            patch("plugins.adaptive_grasp.plugin.ground_target", return_value=((15, 10), (5, 5, 20, 10), {})), \
            patch("plugins.adaptive_grasp.plugin.verify_current_image", return_value={}), \
            patch("plugins.adaptive_grasp.backend.LinkerGraspPlanner") as planner, \
            patch("core.linker.grasp_execution.execute_grasp_plan", return_value=result) as execute:
        planner.return_value.plan.return_value = {"candidate_id": "candidate_0"}
        if driver_fault:
            execute.side_effect = RuntimeError("driver fault")
        outcome = plugin.execute(side, controller, stage(), {}, tmp_path, 1)
        assert planner.call_args.kwargs["hand_side"] == side
        return outcome, execute.call_count


@pytest.mark.parametrize("side", ["left", "right"])
def test_moved_target_never_executes(tmp_path, side):
    result, calls = invoke(tmp_path, moved=True, side=side)
    assert calls == 0 and result.motion_blocked
    assert "moved" in result.note


@pytest.mark.parametrize("side", ["left", "right"])
def test_success_remains_unverified_and_persists_artifacts(tmp_path, side):
    result, calls = invoke(tmp_path, side=side)
    assert calls == 1 and result.skill_closed and not result.done
    assert result.skill_record["status"] == "closed_unverified"
    assert (Path(result.skill_record["artifacts"]) / "result.json").is_file()
    assert result.skill_record["side"] == side


def test_successful_close_records_the_grasped_object_offset(tmp_path):
    plugin, controller = skill_plugin(max_attempts=1)
    result = AtomicStepResult("ADAPTIVE_GRASP", "gripper", skill_closed=True)
    result.post_pose = np.array([0.40, -0.30, -0.30, 0.0, 0.0, 0.0, 1.0])
    with patch(
        "plugins.adaptive_grasp.plugin.GraspCapture.from_observation",
        side_effect=[snapshot(), snapshot()],
    ), patch("plugins.adaptive_grasp.plugin.ground_target",
             return_value=((15, 10), (5, 5, 20, 10), {})), \
            patch("plugins.adaptive_grasp.plugin.verify_current_image", return_value={}), \
            patch("plugins.adaptive_grasp.backend.LinkerGraspPlanner") as planner, \
            patch("core.linker.grasp_execution.execute_grasp_plan", return_value=result):
        planner.return_value.plan.return_value = {"candidate_id": "candidate_0"}
        outcome = plugin.execute("right", controller, stage(), {}, tmp_path, 1)
    assert outcome.skill_closed
    offset = plugin.fruit_offset_tcp("right")
    assert offset is not None
    target = np.asarray(outcome.skill_record["target_world_m"])
    np.testing.assert_allclose(offset, target - result.post_pose[:3], atol=1e-9)
    np.testing.assert_allclose(outcome.skill_record["fruit_offset_tcp"], offset)


def test_clear_fruit_offset_forgets_only_the_requested_side():
    plugin, _ = skill_plugin(max_attempts=1)
    plugin._fruit_offset_tcp = {
        "left": np.array([0.01, 0.02, 0.03]),
        "right": np.array([0.04, 0.05, 0.06]),
    }
    plugin.clear_fruit_offset("right")
    assert plugin.fruit_offset_tcp("right") is None
    np.testing.assert_allclose(plugin.fruit_offset_tcp("left"), [0.01, 0.02, 0.03])
    plugin.clear_fruit_offset()
    assert plugin.fruit_offset_tcp("left") is None


def test_driver_fault_propagates_after_execution_starts(tmp_path):
    with pytest.raises(RuntimeError, match="driver fault"):
        invoke(tmp_path, driver_fault=True)


def skill_plugin(*, max_attempts=2, side="right"):
    cfg = config()
    cfg["adaptive_grasp"]["sides"] = [side]
    cfg["adaptive_grasp"]["max_attempts_per_stage"] = max_attempts
    plugin = AdaptiveGraspPlugin.from_config(cfg, "linker", client=Mock())
    plugin.bind_session(SimpleNamespace(get_observation=lambda: {}))
    robot = Mock()
    robot.hand_feedback.return_value = {
        "gripper_command_name": "OPEN", "hand_action_status": "completed",
    }
    robot.get_ee_pose.return_value = np.array([0, 0, 0.4, 0, 0, 0, 1])
    return plugin, SimpleNamespace(robot=robot, gripper_closed=False)


def test_capture_failure_does_not_consume_planning_budget(tmp_path):
    plugin, controller = skill_plugin(max_attempts=1)
    result = AtomicStepResult("ADAPTIVE_GRASP", "gripper", skill_closed=True)
    with patch(
        "plugins.adaptive_grasp.plugin.GraspCapture.from_observation",
        side_effect=[
            ValueError("Grasp capture is stale"),
            ValueError("Grasp capture is stale"),
            snapshot(),
            snapshot(),
        ],
    ), patch("plugins.adaptive_grasp.plugin.time.sleep"), \
            patch("plugins.adaptive_grasp.plugin.ground_target",
                  return_value=((15, 10), (5, 5, 20, 10), {})), \
            patch("plugins.adaptive_grasp.plugin.verify_current_image", return_value={}), \
            patch("plugins.adaptive_grasp.backend.LinkerGraspPlanner") as planner, \
            patch("core.linker.grasp_execution.execute_grasp_plan", return_value=result):
        planner.return_value.plan.return_value = {"candidate_id": "candidate_0"}
        failed = plugin.execute("right", controller, stage(), {}, tmp_path, 1)
        assert failed.motion_blocked and "stale" in failed.note
        assert not planner.return_value.plan.called
        succeeded = plugin.execute("right", controller, stage(), {}, tmp_path, 2)
        assert planner.return_value.plan.call_count == 1
        assert succeeded.skill_closed
        assert succeeded.skill_record["attempt"] == 2
        assert succeeded.skill_record["planning_attempt"] == 1


def test_transient_front_capture_retries_within_the_same_call(tmp_path):
    plugin, controller = skill_plugin(max_attempts=2)
    result = AtomicStepResult("ADAPTIVE_GRASP", "gripper", skill_closed=True)
    with patch(
        "plugins.adaptive_grasp.plugin.GraspCapture.from_observation",
        side_effect=[ValueError("Grasp capture is stale"), snapshot(), snapshot()],
    ), patch("plugins.adaptive_grasp.plugin.time.sleep"), \
            patch("plugins.adaptive_grasp.plugin.ground_target",
                  return_value=((15, 10), (5, 5, 20, 10), {})), \
            patch("plugins.adaptive_grasp.plugin.verify_current_image", return_value={}), \
            patch("plugins.adaptive_grasp.backend.LinkerGraspPlanner") as planner, \
            patch("core.linker.grasp_execution.execute_grasp_plan", return_value=result):
        planner.return_value.plan.return_value = {"candidate_id": "candidate_0"}
        outcome = plugin.execute("right", controller, stage(), {}, tmp_path, 1)
        assert outcome.skill_closed
        assert planner.return_value.plan.call_count == 1
        assert outcome.skill_record["attempt"] == 1
        assert outcome.skill_record["planning_attempt"] == 1


def test_target_outside_the_centered_square_is_planned_in_a_shifted_window(tmp_path):
    plugin, controller = skill_plugin(max_attempts=1)
    result = AtomicStepResult("ADAPTIVE_GRASP", "gripper", skill_closed=True)
    with patch(
        "plugins.adaptive_grasp.plugin.GraspCapture.from_observation",
        side_effect=[snapshot(), snapshot()],
    ), patch("plugins.adaptive_grasp.plugin.ground_target",
             return_value=((25, 8), (21, 5, 5, 6), {})), \
            patch("plugins.adaptive_grasp.plugin.verify_current_image", return_value={}), \
            patch("plugins.adaptive_grasp.backend.LinkerGraspPlanner") as planner, \
            patch("core.linker.grasp_execution.execute_grasp_plan", return_value=result):
        planner.return_value.plan.return_value = {"candidate_id": "candidate_0"}
        outcome = plugin.execute("right", controller, stage(), {}, tmp_path, 1)
    assert outcome.skill_closed
    source, _, point, rect = planner.return_value.plan.call_args.args
    assert source.name == "plan_input"
    assert point == (15, 8) and rect == (11, 5, 5, 6)
    assert outcome.skill_record["plan_crop"] == {
        "left": 10, "top": 0, "edge": 20, "source_size": [30, 20],
    }
    image = cv2.imread(str(source / "rgb.png"))
    assert image.shape[:2] == (20, 20)
    np.testing.assert_allclose(
        np.loadtxt(source / "intrinsics.txt"),
        [[500, 0, 5], [0, 500, 10], [0, 0, 1]],
    )


def test_preflight_crop_failure_does_not_consume_planning_budget(tmp_path):
    plugin, controller = skill_plugin(max_attempts=1)
    result = AtomicStepResult("ADAPTIVE_GRASP", "gripper", skill_closed=True)
    with patch(
        "plugins.adaptive_grasp.plugin.GraspCapture.from_observation",
        side_effect=[snapshot(), snapshot(), snapshot()],
    ), patch("plugins.adaptive_grasp.plugin.ground_target",
             return_value=((15, 10), (5, 5, 20, 10), {})), \
            patch("plugins.adaptive_grasp.plugin.verify_current_image", return_value={}), \
            patch("plugins.adaptive_grasp.backend.LinkerGraspPlanner") as planner, \
            patch("core.linker.grasp_execution.execute_grasp_plan", return_value=result):
        planner.return_value.plan.side_effect = [
            PlanningPreflightError("Target point lies outside HUG's central square crop"),
            {"candidate_id": "candidate_0"},
        ]
        failed = plugin.execute("right", controller, stage(), {}, tmp_path, 1)
        assert failed.motion_blocked and "central square" in failed.note
        assert "planning_attempt" not in failed.skill_record
        succeeded = plugin.execute("right", controller, stage(), {}, tmp_path, 2)
        assert planner.return_value.plan.call_count == 2
        assert succeeded.skill_closed
        assert succeeded.skill_record["planning_attempt"] == 1


def test_planning_budget_blocks_after_configured_attempts(tmp_path):
    plugin, controller = skill_plugin(max_attempts=1)
    result = AtomicStepResult("ADAPTIVE_GRASP", "gripper", skill_closed=True)
    with patch(
        "plugins.adaptive_grasp.plugin.GraspCapture.from_observation",
        side_effect=[snapshot(), snapshot()],
    ), patch("plugins.adaptive_grasp.plugin.ground_target",
             return_value=((15, 10), (5, 5, 20, 10), {})), \
            patch("plugins.adaptive_grasp.plugin.verify_current_image", return_value={}), \
            patch("plugins.adaptive_grasp.backend.LinkerGraspPlanner") as planner, \
            patch("core.linker.grasp_execution.execute_grasp_plan", return_value=result):
        planner.return_value.plan.return_value = {"candidate_id": "candidate_0"}
        first = plugin.execute("right", controller, stage(), {}, tmp_path, 1)
        assert first.skill_closed
        second = plugin.execute("right", controller, stage(), {}, tmp_path, 2)
        assert second.motion_blocked and "budget exhausted" in second.note
        assert planner.return_value.plan.call_count == 1


def test_render_status_reports_remaining_planning_attempts():
    plugin = AdaptiveGraspPlugin(
        enabled=True, settings={"sides": ["right"], "max_attempts_per_stage": 2}
    )
    subgoal = {"id": "g1", "target": "cup", "affordance": "body", "motion": "GRASP"}
    assert "2 of 2" in plugin.render_status("right", subgoal)
    plugin._attempts[("right", "g1", "cup", "body")] = 1
    assert "1 of 2" in plugin.render_status("right", subgoal)
    plugin._attempts[("right", "g1", "cup", "body")] = 2
    assert "no planning attempts remain" in plugin.render_status("right", subgoal)
    assert plugin.render_status("left", subgoal) == ""
    assert plugin.render_status("right", {**subgoal, "motion": "LIFT"}) == ""


def test_grounding_cancels_without_waiting_for_model_and_drops_stale_result(monkeypatch):
    pending, release, finished = threading.Event(), threading.Event(), threading.Event()
    dagger = SimpleNamespace(enabled=True, generation=1, has_intent=pending.is_set)
    plugin = AdaptiveGraspPlugin(enabled=True, client=Mock())
    plugin.bind_dagger(dagger)
    calls = []

    def ground(**kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            pending.set()
            release.wait(timeout=5)
            finished.set()
            return "stale"
        return "fresh"

    monkeypatch.setattr("plugins.adaptive_grasp.plugin.ground_target", ground)
    try:
        with pytest.raises(RuntimeError, match="cancelled"):
            plugin._ground(snapshot(), stage())
        assert not finished.is_set(), "cancellation must return before the blocked model"
    finally:
        release.set()
        assert finished.wait(timeout=2)
    pending.clear()
    dagger.generation += 1
    assert plugin._ground(snapshot(), stage()) == "fresh"
    assert len(calls) == 2
