"""Table measurements bind to current geometry without requiring motion or contact."""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import yaml

from core.launch import linker_dual_session_config
from core.linker.hand_kinematics import (
    hand_floor_ready, hand_table_calibration_error, hand_table_identity,
)
from core.linker.linker_interface import LinkerRig, LinkerRigConfig
from scripts.linker import rig_check


class TableCalibrationTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        urdf = self.root / "hand.urdf"
        urdf.write_text('<robot name="hand"><link name="palm"/></robot>')
        self.entry = {
            "urdf": str(urdf), "mount_xyz": [0.0, 0.0, 0.018],
            "mount_rpy": [0.0, 0.0, -np.pi / 2], "table_z_m": -0.41547,
            "table_calibration": None,
        }

    def bind(self, entry=None):
        entry = deepcopy(self.entry if entry is None else entry)
        entry["table_calibration"] = {**hand_table_identity(entry), "table_z_m": entry["table_z_m"]}
        return entry

    def test_pending_and_changed_mount_refuse_readiness(self):
        cfg = {"hand": {"floor": {"right": self.entry}}}
        self.assertFalse(hand_floor_ready(cfg, "right"))
        entry = self.bind()
        cfg["hand"]["floor"]["right"] = entry
        self.assertTrue(hand_floor_ready(cfg, "right"))
        for field, replacement in (("mount_xyz", [0, 0, .0335]),
                                   ("mount_rpy", [0, 0, 0]), ("table_z_m", -.42)):
            changed = deepcopy(entry)
            changed[field] = replacement
            self.assertIsNotNone(hand_table_calibration_error(changed))
        Path(entry["urdf"]).write_text('<robot name="changed"><link name="palm"/></robot>')
        self.assertIsNotNone(hand_table_calibration_error(entry))

    def test_pending_rejected_before_any_robot_construction(self):
        rig = LinkerRig(LinkerRigConfig(preset_path="/never-read.json", hand_floor={"right": self.entry}))
        with patch("core.linker.linker_interface.load_preset") as load:
            with self.assertRaisesRegex(ValueError, "pending"):
                rig.connect()
            load.assert_not_called()

    def test_floor_override_cannot_bypass_pending(self):
        cfg = {"linker": {"preset_path": "/never-read.json"},
               "hand": {"floor": {"right": self.entry}}}
        for args in (argparse.Namespace(no_z_floor=True), argparse.Namespace(z_floor_m=-1)):
            with self.assertRaisesRegex(ValueError, "pending"):
                linker_dual_session_config(cfg, args)

    def test_table_write_binds_current_geometry_and_preserves_old_fields(self):
        site = self.root / "site.yaml"
        site.write_text(yaml.safe_dump({"hand": {"floor": {"right": self.entry}}}, sort_keys=False))
        rig_check.update_table_z(site, "right", -.322346, calibration_entry=self.entry)
        entry = yaml.safe_load(site.read_text())["hand"]["floor"]["right"]
        self.assertEqual(entry["table_z_m"], -.32235)
        self.assertIsNone(hand_table_calibration_error(entry))
        changed = deepcopy(self.entry)
        changed["mount_xyz"] = [0, 0, .0335]
        with self.assertRaisesRegex(ValueError, "changed since"):
            rig_check.update_table_z(site, "right", -.31, calibration_entry=changed)

    def test_nonfinite_table_not_written(self):
        site = self.root / "site.yaml"
        site.write_text(yaml.safe_dump({"hand": {"floor": {"right": self.entry}}}, sort_keys=False))
        before = site.read_bytes()
        with self.assertRaises(ValueError):
            rig_check.update_table_z(site, "right", float("nan"))
        self.assertEqual(site.read_bytes(), before)

    def test_scalar_only_update_cannot_certify_a_tracked_installation(self):
        site = self.root / "site.yaml"
        for initial in (self.entry, self.bind()):
            with self.subTest(previous_binding=initial["table_calibration"]):
                site.write_text(yaml.safe_dump({"hand": {"floor": {"right": initial}}}, sort_keys=False))
                rig_check.update_table_z(site, "right", -.32)
                entry = yaml.safe_load(site.read_text())["hand"]["floor"]["right"]
                self.assertEqual(entry["table_z_m"], -.32)
                self.assertIsNone(entry["table_calibration"])
                self.assertIn("pending", hand_table_calibration_error(entry))

    def test_measured_height_cli_binds_pending_installation_without_robot_config(self):
        site = self.root / "site.yaml"
        left = {**deepcopy(self.entry), "mount_rpy": [0.0, 0.0, np.pi / 2], "table_z_m": -.41}
        payload = {"hand": {"floor": {"right": self.entry, "left": left}}}
        text = yaml.safe_dump(payload, sort_keys=False).replace(
            "table_z_m: -0.41547", "table_z_m: -0.41547  # measured from the torso origin"
        )
        site.write_text("# operator configuration\n" + text)
        argv = ["rig_check.py", "--robot-config", str(self.root / "absent-robot.yaml"),
                "set-table", "--side", "right", "--table-z", "-0.320004",
                "--site-config", str(site)]
        with patch.object(sys, "argv", argv), \
                patch.object(rig_check, "load_yaml") as load_robot, \
                patch.object(rig_check.GesturePlugin, "from_config") as plugin, \
                patch.object(rig_check, "LinkerRig") as rig, \
                patch.object(rig_check, "DualLinkerSession") as session:
            rig_check.main()
            load_robot.assert_not_called()
            plugin.assert_not_called()
            rig.assert_not_called()
            session.assert_not_called()
        updated = yaml.safe_load(site.read_text())["hand"]["floor"]
        self.assertEqual(updated["right"]["table_z_m"], -.32)
        self.assertEqual(updated["right"]["table_calibration"]["method"], "measured_height")
        self.assertEqual(updated["right"]["table_calibration"]["frame"], "world-z-up")
        self.assertIsNone(hand_table_calibration_error(updated["right"]))
        self.assertTrue(hand_floor_ready({"hand": {"floor": updated}}, "right"))
        self.assertEqual(updated["left"], left)
        self.assertIn("# operator configuration", site.read_text())
        self.assertIn("# measured from the torso origin", site.read_text())

    def test_measured_height_dry_run_leaves_pending_file_unchanged(self):
        site = self.root / "site.yaml"
        site.write_text(yaml.safe_dump({"hand": {"floor": {"right": self.entry}}}, sort_keys=False))
        before = site.read_bytes()
        args = argparse.Namespace(site_config=str(site), side="right", table_z=-.32, dry_run=True)
        rig_check.cmd_set_table(args)
        self.assertEqual(site.read_bytes(), before)

    def test_measured_height_cli_rejects_nonfinite_value_without_write(self):
        site = self.root / "site.yaml"
        site.write_text(yaml.safe_dump({"hand": {"floor": {"right": self.entry}}}, sort_keys=False))
        before = site.read_bytes()
        for value in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=value):
                args = argparse.Namespace(site_config=str(site), side="right", table_z=value, dry_run=False)
                with self.assertRaisesRegex(SystemExit, "finite"):
                    rig_check.cmd_set_table(args)
                self.assertEqual(site.read_bytes(), before)

    def test_contact_write_records_contact_provenance(self):
        site = self.root / "site.yaml"
        site.write_text(yaml.safe_dump({"hand": {"floor": {"right": self.entry}}}, sort_keys=False))
        rig_check.update_table_z(site, "right", -.32, calibration_entry=self.entry)
        entry = yaml.safe_load(site.read_text())["hand"]["floor"]["right"]
        self.assertEqual(entry["table_calibration"]["method"], "manual_contact")
        self.assertEqual(entry["table_calibration"]["frame"], "world-z-up")
        self.assertIsNone(hand_table_calibration_error(entry))

    def test_installations_use_separate_contact_files(self):
        identity = hand_table_identity(self.entry)
        other = {**identity, "mount_xyz": [0, 0, -.076]}
        with patch.object(rig_check, "_contacts_path", return_value=self.root / "legacy.json"):
            legacy = self.root / "legacy.json"
            legacy.write_text('{"frame":"world-z-up","contacts":[{"old":true}]}')
            path = rig_check._save_contacts("right", [{"label": "new"}], identity)
            self.assertNotEqual(path, legacy)
            self.assertEqual(rig_check._load_contacts("right", identity), [{"label": "new"}])
            self.assertEqual(rig_check._load_contacts("right", other), [])
            self.assertIn("old", legacy.read_text())

    def test_manual_contact_needs_different_contacts_and_rejects_spread(self):
        pose = np.array([0, 0, -.3, 0, 0, 0, 1.0])
        q = np.zeros(6)
        rig = SimpleNamespace(ee_pose=Mock(side_effect=lambda _: pose.copy()),
                              hand_q=Mock(side_effect=lambda _: q.copy()),
                              _t_world_base={"right": np.eye(4)})
        kin = Mock(lowest_z=Mock(side_effect=lambda p, q: float(p[2])),
                   support_point_hand=Mock(return_value=np.zeros(3)), mount_rotation=np.eye(3))
        args = SimpleNamespace(reset_contacts=False, label="touch")
        with patch.object(rig_check, "_contacts_path", return_value=self.root / "contacts.json"):
            record = lambda: rig_check._record_contact(SimpleNamespace(rig=rig), args, "right",
                                                       kin, self.entry, .005)
            self.assertIsNone(record())
            self.assertIsNone(record())
            pose[0] += .02
            self.assertIsNone(record())
            q[0] = np.deg2rad(1.0)
            self.assertIsNone(record())
            q[0] = np.deg2rad(6.0)
            self.assertAlmostEqual(record(), -.3)
            pose[2] += .02
            self.assertIsNone(record())
            files = list(self.root.glob("show_harness_rig_contacts*.json"))
            payload = json.loads(files[0].read_text())
            self.assertIn("captured_at_unix_s", payload["contacts"][0])
            self.assertIn("world_T_base", payload["identity"])

    def test_distinct_wrist_ignores_quaternion_sign_and_small_noise(self):
        pose = np.array([0, 0, -.3, 0, 0, 0, 1.0])
        first = ("first", pose, np.zeros(6))
        other = pose.copy()
        other[3:] *= -1
        self.assertFalse(rig_check._distinct_contact_postures([first, ("same", other, np.zeros(6))]))
        other[3:] = [np.sin(np.deg2rad(.5)), 0, 0, np.cos(np.deg2rad(.5))]
        self.assertFalse(rig_check._distinct_contact_postures([first, ("noise", other, np.zeros(6))]))
        other[3:] = [np.sin(np.deg2rad(3)), 0, 0, np.cos(np.deg2rad(3))]
        self.assertTrue(rig_check._distinct_contact_postures([first, ("tilted", other, np.zeros(6))]))

    def test_real_pose_and_record_route_to_feedback_without_session_or_home(self):
        for command in ("pose", "calibrate"):
            with self.subTest(command=command):
                args = SimpleNamespace(command=command, record=True, mock_robot=False,
                                       robot_config="/unused")
                rig = Mock(views={"left": Mock(), "right": Mock()})
                config = SimpleNamespace(rig=object())
                with patch.object(rig_check, "parse_args", return_value=args), \
                        patch.object(rig_check, "load_yaml", return_value={}), \
                        patch.object(rig_check.GesturePlugin, "from_config"), \
                        patch.object(rig_check, "linker_dual_session_config", return_value=config), \
                        patch.object(rig_check, "LinkerRig", return_value=rig), \
                        patch.object(rig_check, "DualLinkerSession") as session, \
                        patch.object(rig_check, "cmd_calibrate") as calibrate, \
                        patch.object(rig_check, "cmd_pose") as pose:
                    rig_check.main()
                    self.assertTrue(args.read_only_feedback)
                    rig.connect.assert_called_once_with(read_only=True)
                    rig.close.assert_called_once()
                    rig.go_begin.assert_not_called()
                    session.assert_not_called()
                    (calibrate if command == "calibrate" else pose).assert_called_once()

    def test_read_only_rig_rejects_motion_api(self):
        rig = LinkerRig(LinkerRigConfig(preset_path="/unused"))
        rig._read_only = True
        for operation in (lambda: rig.set_ee_target("right", np.zeros(7)),
                          lambda: rig.set_arm_joints("right", np.zeros(7)),
                          lambda: rig.run_gesture("right", "open"),
                          lambda: rig.go_joints({"right": np.zeros(7)}),
                          lambda: rig.go_begin()):
            with self.assertRaisesRegex(RuntimeError, "cannot send motion"):
                operation()

    def test_record_connection_starts_no_command_thread_or_recovery(self):
        config = SimpleNamespace(
            arm_for=lambda _: SimpleNamespace(type="ros2_joint_trajectory"),
            hand_for=lambda _: SimpleNamespace(type="ros2_control_forward"), cameras={"head": object()},
        )
        robot = Mock(sides=("left", "right"))
        factory = Mock(return_value=robot)
        exclusive, recovery = Mock(), Mock()
        modules = {
            "linker_lerobot.robots.linker_arm_hand": SimpleNamespace(LinkerArmHandRobot=factory),
            "linker_lerobot.scripts.initial_pose": SimpleNamespace(
                exclusive=exclusive, require_recovery_ready=recovery),
            "linker_lerobot.scripts.policy_session": SimpleNamespace(robot_config=Mock(return_value=config)),
        }
        rig = LinkerRig(LinkerRigConfig(preset_path="/unused", hand_floor={"right": self.entry}))
        with patch.dict(sys.modules, modules), \
                patch("core.linker.linker_interface.load_preset"), \
                patch.object(rig, "_setup_frames"), \
                patch.object(rig, "_setup_side") as setup_side, \
                patch("core.linker.linker_interface.threading.Thread") as thread:
            rig.connect(read_only=True)
            self.assertEqual(config.cameras, {})
            robot.connect.assert_called_once_with(calibrate=False, allow_recovery=False)
            thread.assert_not_called()
            setup_side.assert_not_called()
            exclusive.assert_not_called()
            recovery.assert_not_called()
            robot.send_action.assert_not_called()
            rig.close()
            robot.disconnect.assert_called_once()


if __name__ == "__main__":
    unittest.main()
