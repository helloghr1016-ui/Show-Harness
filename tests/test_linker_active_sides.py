"""A left-only trial must never connect, open, home or command the right hardware."""

import json
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import pytest

from core.launch import auto_home_dual, linker_dual_session_config
from core.linker.dual_session import DualLinkerSession, DualLinkerSessionConfig
from core.linker.linker_interface import LinkerRig, LinkerRigConfig
from core.linker.grasp_recovery import VisualGraspConfig
from core.runners.dual import DualEpisodeRunner
from scripts import run_real_dual
from tests.test_dual_failed_cleanup import _environment
from tests.test_visual_grasp_recovery import reply, runner_for


@pytest.mark.parametrize("sides", [[], "left", ["left", "left"], ["left", "typo"], [None]])
def test_invalid_active_sides_fail_before_connect(sides):
    with pytest.raises(ValueError, match="active_sides"):
        LinkerRigConfig(preset_path="unused", active_sides=sides)


@pytest.mark.parametrize("side", ["left", "right"])
def test_rig_selects_one_side_before_constructing_backends(side):
    other = "right" if side == "left" else "left"
    cfg = LinkerRigConfig(preset_path="unused", mock=True, active_sides=[side],
                         hand_floor={other: {"urdf": "/missing/uncalibrated.urdf"}})
    rig = LinkerRig(cfg)
    connection = SimpleNamespace(side="both")
    robot = SimpleNamespace(connect=Mock(), disconnect=Mock())

    def construct(config):
        assert config.side == side
        robot.sides = (config.side,)
        robot.arms = {side: SimpleNamespace(configure_command_period=Mock())}
        return robot

    with patch("core.linker.linker_interface.load_preset"), \
            patch("linker_lerobot.scripts.policy_session.robot_config", return_value=connection), \
            patch("linker_lerobot.robots.linker_arm_hand.LinkerArmHandRobot", side_effect=construct), \
            patch.object(rig, "_setup_frames") as frames, patch.object(rig, "_setup_side") as setup, \
            patch.object(rig, "_setup_hand_guard") as guard, patch.object(rig, "_validate_gestures"), \
            patch("core.linker.linker_interface.threading.Thread"):
        rig.connect()
        rig.close()
    assert rig.sides == (side,) and list(rig.views) == [side]
    frames.assert_called_once_with(side)
    setup.assert_called_once_with(side)
    guard.assert_called_once_with(side)
    robot.connect.assert_called_once_with()


def test_connect_can_skip_the_preset_cameras():
    rig = LinkerRig(
        LinkerRigConfig(preset_path="unused", mock=True, active_sides=["left"])
    )
    connection = SimpleNamespace(side="both", cameras={"head_left": object()})
    robot = SimpleNamespace(connect=Mock(), disconnect=Mock())
    seen = {}

    def construct(config):
        seen["cameras"] = config.cameras
        robot.sides = ("left",)
        robot.arms = {"left": SimpleNamespace(configure_command_period=Mock())}
        return robot

    with patch("core.linker.linker_interface.load_preset"), \
            patch("linker_lerobot.scripts.policy_session.robot_config", return_value=connection), \
            patch("linker_lerobot.robots.linker_arm_hand.LinkerArmHandRobot", side_effect=construct), \
            patch.object(rig, "_setup_frames"), patch.object(rig, "_setup_side"), \
            patch.object(rig, "_setup_hand_guard"), patch.object(rig, "_validate_gestures"), \
            patch("core.linker.linker_interface.threading.Thread"):
        rig.connect(connect_cameras=False)
        rig.close()
    assert seen["cameras"] == {}


def test_session_without_preset_cameras_reads_sizes_from_the_preset_file(tmp_path):
    preset = tmp_path / "preset.json"
    preset.write_text(json.dumps({"robot": {"cameras": {
        "head_left": {"width": 640, "height": 394},
        "left_left": {"width": 640, "height": 400},
        "right_left": {"width": 640, "height": 400},
    }}}))
    cfg = DualLinkerSessionConfig(
        rig=LinkerRigConfig(preset_path=str(preset), active_sides=["left"]),
        connect_preset_cameras=False,
    )
    session = DualLinkerSession(cfg)
    session._resolve_begin_joints = Mock(return_value={"left": [0.0]})
    session.rig.connect = Mock()
    session.rig.robot = SimpleNamespace(cameras={})
    view = Mock()
    view.get_gripper_position.return_value = [0.08]
    session.rig.views = {"left": view}
    session.depth_provider = SimpleNamespace(prepare=Mock(), connect=Mock())
    session.connect()
    session.rig.connect.assert_called_once_with(connect_cameras=False)
    assert session._view_sizes() == {
        "agentview": (640, 394),
        "wrist_left": (640, 400),
        "wrist_right": (640, 400),
    }


def test_session_without_preset_cameras_fails_when_display_sizes_are_missing(tmp_path):
    preset = tmp_path / "preset.json"
    preset.write_text(json.dumps({"robot": {"cameras": {
        "head_left": {"width": 640, "height": 394},
    }}}))
    cfg = DualLinkerSessionConfig(
        rig=LinkerRigConfig(preset_path=str(preset), active_sides=["left"]),
        connect_preset_cameras=False,
    )
    session = DualLinkerSession(cfg)
    session._resolve_begin_joints = Mock(return_value={"left": [0.0]})
    session.rig.connect = Mock()
    session.rig.robot = SimpleNamespace(cameras={})
    view = Mock()
    view.get_gripper_position.return_value = [0.08]
    session.rig.views = {"left": view}
    session.depth_provider = SimpleNamespace(prepare=Mock(), connect=Mock())
    with pytest.raises(ValueError, match="no width/height"):
        session.connect()
    session.depth_provider.connect.assert_not_called()


@pytest.mark.parametrize("mode,no_show,depth,expected", [
    ("B", True, True, False),
    ("B", False, True, True),
    ("B", True, False, True),
    ("A", True, True, True),
])
def test_headless_depth_session_skips_preset_cameras(mode, no_show, depth, expected):
    args = SimpleNamespace(
        mode=mode, no_show=no_show, mock_robot=False, mock_cameras=False,
        no_z_floor=False, z_floor_m=None, read_only_feedback=False,
    )
    robot_cfg = {
        "linker": {"preset_path": "unused", "active_sides": ["left"]},
        "robot": {},
        "hand": {},
    }
    with patch("core.linker.stereo_depth.DepthConfig.from_dict",
               return_value=object() if depth else None):
        cfg = linker_dual_session_config(robot_cfg, args)
    assert cfg.connect_preset_cameras is expected


def test_connect_pauses_commands_while_starting_the_stereo_source():
    cfg = DualLinkerSessionConfig(
        rig=LinkerRigConfig(preset_path="unused", active_sides=["left"]),
    )
    session = DualLinkerSession(cfg)
    session._resolve_begin_joints = Mock(return_value={"left": [0.0]})
    session.rig.connect = Mock()
    session.rig.robot = SimpleNamespace(
        cameras={"head_left": 1, "left_left": 1, "right_left": 1}
    )
    view = Mock()
    view.get_gripper_position.return_value = [0.08]
    session.rig.views = {"left": view}
    seen = {}

    def connect_depth():
        seen["paused"] = session.rig._command_pause.is_set()

    session.depth_provider = SimpleNamespace(
        prepare=Mock(), connect=Mock(side_effect=connect_depth)
    )
    session.connect()
    assert seen["paused"] is True
    assert session.rig._command_pause.is_set() is False


def test_only_active_begin_pose_is_loaded_and_used_for_start_and_cleanup(tmp_path):
    preset = tmp_path / "preset.json"
    preset.write_text(json.dumps({"robot": {"left_arm": {"joint_names": ["j"]}}}))
    cfg = DualLinkerSessionConfig(rig=LinkerRigConfig(preset_path=str(preset), active_sides=["left"]))
    session = DualLinkerSession(cfg)
    with patch("core.linker.dual_session.load_begin_joints", return_value=[0.1]) as load:
        assert session._resolve_begin_joints() == {"left": [0.1]}
    assert load.call_count == 1 and load.call_args.args[1] == "left"
    with patch.object(session.rig, "go_begin") as home:
        session.go_begin(open_hand=True)
        auto_home_dual({}, session)
    assert home.call_args_list == [call(("left",), open_hand=True)] * 2
    with pytest.raises(ValueError, match="inactive arm"):
        session.rig.go_begin(("right",))


def test_inactive_observation_has_no_fabricated_measured_pose():
    session = DualLinkerSession(DualLinkerSessionConfig(
        rig=LinkerRigConfig(preset_path="unused", active_sides=["left"]),
    ))
    session.robots = {"left": Mock()}
    state = session._arm_state("right")
    assert state["enabled"] is False and state["ee_pose"] == []
    assert state["hand_feedback"]["hand_action_status"] == "disabled"


def left_runner(replies):
    original, client, logger = runner_for(replies, side="left")
    right = original.arms["right"].controller
    runner = DualEpisodeRunner(
        session=original.session, controllers={"left": original.arms["left"].controller},
        planner=original.planner, controller_agent=original.agent, logger=logger,
        config=original.config, task="Use left only", max_steps=len(replies), loop_period_s=0,
        debug=False, home_arm=Mock(), visual_grasp_config=VisualGraspConfig(), active_sides=("left",),
    )
    runner.arms["left"].controller.sync_from_robot = Mock()
    return runner, right, client, logger


def test_left_rollout_keeps_grasp_verification_without_right_actions_or_homing():
    runner, right, _, logger = left_runner([
        reply("MV_LEFT", side="left"), reply("GRASP", "CONTACT", side="left"),
        reply("MV_UP", "CONTACT", side="left"), reply("DONE", "HELD", side="left"),
        reply("MV_UP", "HELD", side="left"),
    ])
    runner.run()
    assert not right.calls
    runner.home_arm.assert_not_called()
    assert runner.arms["left"].index == 1
    assert all(row["right"]["act"] == "STILL" for row in logger.records)
    assert all(row["right"]["hand_feedback"]["hand_action_status"] == "disabled" for row in logger.records)
    assert logger.summary["active_sides"] == ["left"]
    assert runner._execute({"right": "RELEASE"}) == {}
    assert runner._execute({"right": "MV_DOWN"}) == {}


def test_planner_and_replanner_cannot_assign_work_to_disabled_arm():
    runner, right, _, _ = left_runner([])
    original_plan = runner.planner.plan

    def wrong_plan(*args, **kwargs):
        tracks, raw = original_plan(*args, **kwargs)
        return {"right": tracks["left"]}, raw

    runner.planner.plan = wrong_plan
    with pytest.raises(RuntimeError, match="inactive arms: right"):
        runner.run()
    assert not right.calls
    runner.home_arm.assert_not_called()
    runner.config.max_replans = 1
    runner.agent.verify_task = Mock(return_value=(False, "not complete"))
    outcome, reason = runner._completion_outcome(1)
    assert outcome == "failed" and "inactive arms: right" in reason


def test_single_side_mode_a_is_rejected_before_hardware_connect():
    with _environment(mode="A") as env:
        env.config["linker"]["active_sides"] = ["left"]
        with pytest.raises(ValueError, match="requires unified mode B"):
            run_real_dual.main()
    env.session.connect.assert_not_called()


def test_launch_does_not_require_inactive_hand_calibration():
    args = SimpleNamespace(mock_robot=True, mock_cameras=True, no_z_floor=False, z_floor_m=None)
    cfg = {"linker": {"preset_path": "unused", "active_sides": ["left"]},
           "hand": {"floor": {"right": {"urdf": "/missing/replacement.urdf"}}}}
    resolved = linker_dual_session_config(cfg, args)
    assert resolved.rig.active_sides == ("left",)
