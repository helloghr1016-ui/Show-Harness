"""The durian skill opt-in preserves task poses and existing motion protection."""

import re
import shutil
from pathlib import Path

import pytest
import yaml

from core.config import load_yaml


CONFIGS = Path(__file__).resolve().parents[1] / "configs"


@pytest.fixture
def profiles(tmp_path):
    root = tmp_path / "configs"
    shutil.copytree(
        CONFIGS,
        root,
        ignore=shutil.ignore_patterns("site", "backends", "experiments", "secrets*", "*.env"),
    )
    site = root / "site"
    site.mkdir()
    layers = {
        "linker.yaml": {
            "linker": {
                "preset_path": "/fixture/station/preset.json",
                "pose_dir": "/fixture/station/poses",
                "station_dir": "/fixture/station",
            },
            "hand": {
                "floor_clearance_m": 0.005,
                "floor": {
                    side: {
                        "urdf": f"/fixture/{side}.urdf",
                        "mount_xyz": [0.0, 0.0, 0.018],
                        "table_z_m": -0.4955,
                    }
                    for side in ("left", "right")
                },
            },
        },
        "linker_pick_place.yaml": {
            "linker": {"station_dir": "/fixture/task-poses/durian"},
        },
        "linker_depth.yaml": {
            "calibrated_depth": {
                "enabled": True,
                "export_dir": "/fixture/calibration",
                "camera_profile": "/fixture/camera-profile.json",
            },
        },
        "linkergrasp.yaml": {
            "plugins": {"adaptive_grasp": False},
            "adaptive_grasp": {
                "python_executable": "/fixture/planning/bin/python",
                "checkpoint": "/fixture/hug.safetensors",
                "calibration_world_to_runtime_world": [
                    [1.0, 0.0, 0.0, 0.001],
                    [0.0, 1.0, 0.0, 0.002],
                    [0.0, 0.0, 1.0, 0.003],
                    [0.0, 0.0, 0.0, 1.0],
                ],
            },
        },
    }
    for name, data in layers.items():
        (site / name).write_text(yaml.safe_dump(data), encoding="utf-8")
    return {
        name: load_yaml(root / filename)
        for name, filename in {
            "durian": "robot_linker_durian_adaptive.yaml",
            "generic": "robot_linker_adaptive_grasp.yaml",
            "recorded": "robot_linker_pick_place_depth.yaml",
            "left": "robot_linker_durian_left.yaml",
            "left_adaptive": "robot_linker_durian_left_adaptive.yaml",
        }.items()
    }


def test_only_dedicated_profile_opts_into_skill_despite_disabled_site(profiles):
    assert profiles["durian"]["plugins"]["adaptive_grasp"] is True
    assert profiles["generic"]["plugins"]["adaptive_grasp"] is False
    assert not profiles["recorded"]["plugins"].get("adaptive_grasp", False)
    assert profiles["durian"]["adaptive_grasp"] == profiles["generic"]["adaptive_grasp"]


def test_durian_profile_keeps_task_poses_depth_and_motion_guards(profiles):
    new, old = profiles["durian"], profiles["recorded"]
    assert new["linker"] == old["linker"]
    assert new["linker"]["station_dir"] == "/fixture/task-poses/durian"
    assert profiles["generic"]["linker"]["station_dir"] == "/fixture/station"
    assert new["hand"] == old["hand"]
    assert new["hand"]["grasp_gesture"] == "named_pose:grasp_durian"
    assert new["calibrated_depth"] == old["calibrated_depth"]
    assert new["visual_grasp_recovery"] == old["visual_grasp_recovery"]
    assert new["visual_grasp_recovery"]["max_retries"] == 3
    for key in ("move_to_begin_on_init", "enable_z_floor"):
        assert new[key] is old[key] is True
    assert new["v0"] == old["v0"]
    assert new["plugins"]["gesture"] is False
    assert new["plugins"]["rotation"] is True


def test_durian_task_keeps_stage_planning_and_requests_the_supported_skill(profiles):
    task = profiles["durian"]["task"]
    words = set(re.findall(r"\b\w+\b", task.lower()))
    assert {"durian", "tray", "right", "left", "adaptive_grasp"} <= words
    assert {"grasp", "lift", "move", "place", "release", "retreat"} <= words
    assert "grasp_durian" not in task
    assert task != profiles["recorded"]["task"]


def test_placement_completion_is_observable_when_the_container_hides_the_underside(profiles):
    for profile in ("durian", "left", "left_adaptive"):
        task = profiles[profile]["task"]
        assert "visible outline is inside" in task
        assert "do not wait for a visible support gap" in task
    for planner_name in ("subgoal_planner_dual.txt", "subgoal_planner.txt"):
        planner = (
            CONFIGS.parent / "plugins/subgoal" / planner_name
        ).read_text(encoding="utf-8")
        assert "do NOT require the hidden underside" in planner
    assert "hidden underside" in profiles["durian"]["task"]


def test_left_trial_uses_recorded_left_grasp_and_selects_only_left_backends(profiles):
    left, recorded = profiles["left"], profiles["recorded"]
    assert left["linker"]["active_sides"] == ["left"]
    assert left["plugins"]["adaptive_grasp"] is False
    for key in ("hand", "calibrated_depth", "visual_grasp_recovery", "v0"):
        assert left[key] == recorded[key]
    assert "Use only the LEFT arm" in left["task"]
    assert "RIGHT arm and hand are disabled" in left["task"]
    assert "ADAPTIVE_GRASP is unavailable" in left["task"]
    assert "recorded grasp_durian" in left["task"]


def test_left_adaptive_profile_enables_only_left_skill_and_keeps_calibration(profiles):
    cfg, base = profiles["left_adaptive"], profiles["durian"]
    assert cfg["plugins"]["adaptive_grasp"] is True
    assert cfg["adaptive_grasp"]["sides"] == cfg["linker"]["active_sides"] == ["left"]
    for key in ("hand", "calibrated_depth", "visual_grasp_recovery", "v0"):
        assert cfg[key] == base[key]
    assert "invoke ADAPTIVE_GRASP" in cfg["task"] and "LEFT O6 grasp" in cfg["task"]
    assert "do not fall back to a fixed grip" in cfg["task"]
    assert cfg["adaptive_grasp"]["calibration_world_to_runtime_world"] == base["adaptive_grasp"]["calibration_world_to_runtime_world"]
