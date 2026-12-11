"""Offline grasp planning preserves coordinates and bounds worker lifetime."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import threading
import time

import cv2
import numpy as np
import pytest

from plugins.adaptive_grasp.backend import LinkerGraspPlanner, PlanningCancelled


def scene(tmp_path):
    source = tmp_path / "input"
    source.mkdir()
    cv2.imwrite(str(source / "rgb.png"), np.zeros((60, 80, 3), dtype=np.uint8))
    cv2.imwrite(str(source / "depth.png"), np.full((60, 80), 700, dtype=np.uint16))
    np.savetxt(source / "intrinsics.txt", [[100, 0, 40], [0, 100, 30], [0, 0, 1]])
    metadata = {"anchor_frame": "harness_head_rectified_left", "rectified": True,
                "T_anchor_capture": np.eye(4).tolist()}
    (source / "capture_metadata.json").write_text(json.dumps(metadata))
    calibration = source / "calibration"
    calibration.mkdir()
    np.savez(calibration / "full_calibration_result.npz", T_world_headcam=np.eye(4))
    return source


def planner(tmp_path, source, **kwargs):
    return LinkerGraspPlanner(tmp_path / "repo", sys.executable,
                              calib_dir=source / "calibration", anchor_camera="head", **kwargs)


def test_pipeline_uses_frozen_pixels_and_exports_only_one_hand_plan(tmp_path, monkeypatch):
    source = scene(tmp_path)
    backend = planner(tmp_path, source)
    output = tmp_path / "result"
    calls = []
    exported = {
        "schema": "universal-retarget/hand-grasp-plan/v2", "robot": "o6", "hand_side": "right",
        "camera_frame": "harness_head_rectified_left", "candidate_count": 1,
        "arm_motion_planned": False, "hardware_commands_generated": False,
    }

    def run(name, script, arguments, directory, deadline, cancel_event):
        calls.append((script, arguments))
        assert directory == output
        assert deadline > time.monotonic()
        if name == "05_export":
            (output / "hand_grasp_plan.json").write_text(json.dumps(exported))

    monkeypatch.setattr(backend, "_run", run)
    assert backend.plan(source, output, (40, 30), (20, 10, 40, 40)) == exported
    assert len(calls) == 5
    assert "--no-refine" in calls[0][1]
    for script, arguments in calls:
        assert "--execute" not in arguments
        assert "--scene" not in arguments
        assert "integrations/luban" not in script
    generation = calls[2][1]
    assert generation[generation.index("--point") + 1:generation.index("--point") + 3] == ["40", "30"]
    assert generation[generation.index("--candidates") + 1] == "1"
    assert generation[generation.index("--gradient-strength") + 1] == "auto"
    assert generation[generation.index("--capture-metadata") + 1] == str(source / "capture_metadata.json")
    with pytest.raises(FileExistsError):
        backend.plan(source, output, (40, 30), (20, 10, 40, 40))


def test_planner_forwards_device_and_caps_child_threads(tmp_path, monkeypatch):
    source = scene(tmp_path)
    backend = planner(tmp_path, source, device="cuda", threads=3)
    environment = backend._environment()
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS"):
        assert environment[name] == "3"
    output = tmp_path / "result"
    calls = []
    exported = {
        "schema": "universal-retarget/hand-grasp-plan/v2", "robot": "o6", "hand_side": "right",
        "camera_frame": "harness_head_rectified_left", "candidate_count": 1,
        "arm_motion_planned": False, "hardware_commands_generated": False,
    }

    def run(name, script, arguments, directory, deadline, cancel_event):
        calls.append(arguments)
        if name == "05_export":
            (directory / "hand_grasp_plan.json").write_text(json.dumps(exported))

    monkeypatch.setattr(backend, "_run", run)
    assert backend.plan(source, output, (40, 30), (20, 10, 40, 40)) == exported
    generation = calls[2]
    assert generation[generation.index("--device") + 1] == "cuda"


@pytest.mark.parametrize("kwargs", [{"device": "gpu"}, {"threads": 0}, {"threads": 9}, {"threads": True}])
def test_invalid_planner_device_or_threads_fail_early(tmp_path, kwargs):
    source = scene(tmp_path)
    with pytest.raises(ValueError):
        planner(tmp_path, source, **kwargs)


@pytest.mark.parametrize("change", ["wrong_frame", "missing_rectification", "invalid_calibration"])
def test_guidance_rejects_ambiguous_frames_before_starting_worker(tmp_path, monkeypatch, change):
    source = scene(tmp_path)
    backend = planner(tmp_path, source)
    metadata_path = source / "capture_metadata.json"
    metadata = json.loads(metadata_path.read_text())
    if change == "wrong_frame":
        metadata["anchor_frame"] = "wrist_camera"
    elif change == "missing_rectification":
        metadata.pop("T_anchor_capture")
    else:
        np.savez(source / "calibration/full_calibration_result.npz", T_world_headcam=np.zeros((4, 4)))
    metadata_path.write_text(json.dumps(metadata))
    monkeypatch.setattr(backend, "_run", lambda *args: pytest.fail("worker must not start"))
    with pytest.raises(ValueError):
        backend.plan(source, tmp_path / "result", (40, 30), (20, 10, 40, 40))
    assert not (tmp_path / "result").exists()


def test_target_outside_encoder_crop_is_rejected_before_planning(tmp_path):
    source = scene(tmp_path)
    with pytest.raises(ValueError, match="central square") as error:
        planner(tmp_path, source).plan(source, tmp_path / "out", (2, 20), (0, 10, 8, 30))
    assert "move the object" in str(error.value)
    assert "Moving the arm" in str(error.value)


@pytest.mark.parametrize("wrong_side", [False, True])
def test_left_pipeline_uses_dedicated_worker_and_rejects_right_plan(tmp_path, monkeypatch, wrong_side):
    source = scene(tmp_path)
    checkpoint = tmp_path / "hug.safetensors"
    backend = planner(tmp_path, source, hand_side="left", checkpoint=checkpoint)
    assert backend.guidance_strength == 0
    output = tmp_path / "left_result"
    calls = []
    exported = {
        "schema": "show-harness/o6-left-grasp-plan/v1", "robot": "o6", "hand_side": "left",
        "planning_method": "mirrored_rgbd_hug_left_dexpilot", "palm_frame": "lh_hand_base_link",
        "camera_frame": "harness_head_rectified_left", "candidate_count": 1,
        "arm_motion_planned": False, "hardware_commands_generated": False,
    }
    if wrong_side:
        exported["hand_side"] = "right"

    def run(name, script, arguments, directory, deadline, cancel_event):
        calls.append((script, arguments))
        if name == "03_left_plan":
            (output / "hand_grasp_plan.json").write_text(json.dumps(exported))

    monkeypatch.setattr(backend, "_run", run)
    if wrong_side:
        with pytest.raises(ValueError, match="left planning contract"):
            backend.plan(source, output, (40, 30), (20, 10, 40, 40))
    else:
        assert backend.plan(source, output, (40, 30), (20, 10, 40, 40)) == exported
    assert len(calls) == 3
    script, args = calls[-1]
    assert Path(script).name == "left_plan.py"
    assert args[args.index("--input") + 1] == str(source)
    assert args[args.index("--checkpoint") + 1] == str(checkpoint)
    assert args[args.index("--point") + 1:args.index("--point") + 3] == ["40", "30"]
    assert all("--execute" not in arguments and "integrations/luban" not in script for script, arguments in calls)


def test_left_rejects_right_specific_world_guidance(tmp_path):
    source = scene(tmp_path)
    with pytest.raises(ValueError, match="world gradient guidance"):
        planner(tmp_path, source, hand_side="left", guidance_strength="auto")


def worker_repo(tmp_path):
    repo = tmp_path / "repo"
    runtime = repo / "dexHandRetarget/pipelines/hug/runtime.py"
    runtime.parent.mkdir(parents=True)
    runtime.write_text("def use_local_hug():\n    pass\n")
    return repo


def test_module_entry_preserves_relative_imports_and_isolates_environment(tmp_path, monkeypatch):
    repo = worker_repo(tmp_path)
    module = repo / "dexHandRetarget/planning/export_generic_grasp_plan.py"
    module.parent.mkdir()
    (module.parent / "helper.py").write_text("MARKER = 'local-module'\n")
    module.write_text(
        "from .helper import MARKER\nimport os,json,sys\nfrom pathlib import Path\n"
        "Path(sys.argv[1]).write_text(json.dumps([MARKER, os.environ['PYTHONPATH'], "
        "os.environ.get('DEXHAND_PERSISTENT'), os.environ.get('SCENE'), "
        "os.environ.get('LD_LIBRARY_PATH'), os.environ.get('LD_PRELOAD')]))\n"
    )
    monkeypatch.setenv("PYTHONPATH", "/wrong/checkout")
    monkeypatch.setenv("DEXHAND_PERSISTENT", "1")
    monkeypatch.setenv("SCENE", "unrelated_scene")
    monkeypatch.setenv("LD_LIBRARY_PATH", "/opt/ros/jazzy/lib/x86_64-linux-gnu")
    monkeypatch.setenv("LD_PRELOAD", "/wrong/native-library.so")
    backend = LinkerGraspPlanner(repo, sys.executable, guidance_strength=0)
    output = tmp_path / "out"
    output.mkdir()
    result = output / "observed.json"
    backend._run("export", str(module.relative_to(repo)), [str(result)], output,
                 time.monotonic() + 5, None)
    assert json.loads(result.read_text()) == ["local-module", str(repo), None, None, None, None]


@pytest.mark.parametrize("cancel", [False, True])
def test_timeout_or_cancel_stops_worker_and_its_child(tmp_path, cancel):
    repo = worker_repo(tmp_path)
    script = repo / "slow.py"
    script.write_text(
        "import os,signal,subprocess,sys,time\nfrom pathlib import Path\n"
        "child=subprocess.Popen([sys.executable,'-c','import time; time.sleep(30)'])\n"
        "def stop(*args):\n    child.wait(timeout=2)\n    raise SystemExit(0)\n"
        "signal.signal(signal.SIGTERM,stop)\n"
        "Path(sys.argv[1]).write_text(str(child.pid))\n"
        "time.sleep(30)\n"
    )
    output = tmp_path / "out"
    output.mkdir()
    pid_path = output / "child.pid"
    backend = LinkerGraspPlanner(repo, sys.executable, timeout_s=0.6, guidance_strength=0)
    event = threading.Event()
    timer = threading.Timer(0.3, event.set) if cancel else None
    if timer:
        timer.start()
    expected = PlanningCancelled if cancel else TimeoutError
    try:
        with pytest.raises(expected):
            backend._run("slow", "slow.py", [str(pid_path)], output,
                         time.monotonic() + (5 if cancel else 0.6), event)
    finally:
        if timer:
            timer.cancel()
            timer.join()
    assert pid_path.is_file(), "worker did not reach its child process"
    child_pid = int(pid_path.read_text())
    try:
        os.kill(child_pid, 0)
    except ProcessLookupError:
        return
    # Some container init processes delay reaping an already killed orphan.
    assert Path(f"/proc/{child_pid}/stat").read_text().split()[2] == "Z"
