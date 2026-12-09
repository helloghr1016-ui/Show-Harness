"""Operator checks must not turn a feasible settle timeout into a success label."""

from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import numpy as np
import pytest

from plugins.gesture import GesturePlugin
from scripts.linker import rig_check
from tests.test_linker_hand_feedback import _real_hand_stack


NAMES = ["thumb_cmc_pitch", "thumb_cmc_yaw", "index_mcp_pitch",
         "middle_mcp_pitch", "ring_mcp_pitch", "pinky_mcp_pitch"]


def gesture_session(settle_status):
    rig, _, session = _real_hand_stack()
    rig.config.release_gesture = "open"
    rig.gesture_settle_status.return_value = settle_status
    hand = rig.robot.hands["right"]
    hand.joint_names = NAMES
    hand.state.q = np.array([0.00227451, 0.47411765, 0.00627451, 0.00627451, 0.00627451, 0.00627451])
    return rig, session


@pytest.mark.parametrize("status,success", [("settled", True), ("settle_timeout", False), (None, False)])
def test_cli_reports_feedback_completion_instead_of_execute_return_value(status, success, capsys):
    rig, session = gesture_session(status)
    if success:
        rig.robot.hands["right"].state.q[1] = 0
    plugin = GesturePlugin.from_config({"gestures": {"HAND_OPEN": "open"}}, enabled=True)
    args = SimpleNamespace(side="right", token="HAND_OPEN", primitive=None)
    with patch.object(rig_check, "confirm") as confirm:
        if success:
            rig_check.cmd_gesture(session, args, plugin)
        else:
            with pytest.raises(SystemExit) as error:
                rig_check.cmd_gesture(session, args, plugin)
            assert error.value.code == 1
    output = capsys.readouterr().out
    assert ("right hand -> open: settled" in output) is success
    assert ("did NOT settle" in output) is not success
    if status == "settle_timeout":
        assert "hand_action_status=unsettled" in output
        assert "thumb_cmc_yaw" in output and "0.4741" in output
    assert "target rad" in output and "measured rad" in output and "error rad" in output
    confirm.assert_called_once()
    rig.run_gesture.assert_called_once_with("right", "open", timeout_s=None)


def test_snapshot_is_a_copy_and_does_not_change_the_command():
    rig, _ = gesture_session("settle_timeout")
    target = rig.hand_target("right")
    target[1] = 0.9
    assert rig.hand_target("right")[1] == 0


def test_completed_feedback_for_a_different_primitive_cannot_claim_success(capsys):
    rig, session = gesture_session("settled")
    view = session.robots["right"]
    view.execute_gesture = Mock(return_value=True)
    view.hand_feedback = Mock(return_value={"hand_primitive": "fist", "hand_action_status": "completed"})
    assert not rig_check._run_checked_gesture(session, "right", "open")
    assert "feedback is for 'fist'" in capsys.readouterr().out


def test_calibration_does_not_descend_after_unsettled_hand_and_restores_guard():
    rig, session = gesture_session("settle_timeout")
    rig.set_hand_guard_suspended = Mock()
    args = SimpleNamespace(
        side="right", mock_robot=False, record=False, tokens="open", step_m=0.001,
        max_descent_m=0.01, retreat_m=0.01, write=False,
    )
    with patch.object(rig_check, "_hand_kinematics_for", return_value=(Mock(), {})), \
            patch.object(rig_check, "_tokens_to_primitives", return_value=["open"]), \
            patch.object(rig_check, "confirm"), \
            patch.object(rig_check, "_KeyPoller"), \
            patch.object(rig_check, "_descend_until_contact") as descend, \
            patch.object(rig_check, "_retreat") as retreat, \
            patch.object(rig_check, "_write_table") as write:
        with pytest.raises(SystemExit, match="stopped before descent"):
            rig_check.cmd_calibrate(session, args, {}, Mock())
    descend.assert_not_called()
    retreat.assert_not_called()
    write.assert_not_called()
    assert rig.set_hand_guard_suspended.call_args_list == [call(True), call(False)]
