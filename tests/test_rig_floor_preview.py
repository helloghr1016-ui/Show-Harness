"""Floor previews must not turn unknown gesture names into an open-hand pose."""
from __future__ import annotations

import argparse
import sys
from types import ModuleType
import unittest
from unittest.mock import Mock, patch

from plugins.gesture.plugin import GesturePlugin
from scripts.linker import rig_check


class RigFloorPreviewTests(unittest.TestCase):
    def test_hand_token_requires_a_configured_gesture(self):
        plugin = GesturePlugin.from_config({"gestures": None})
        for token in ("HAND_FIST", "hand_fist"):
            with self.subTest(token=token), self.assertRaisesRegex(ValueError, "HAND_FIST|hand_fist"):
                rig_check._tokens_to_primitives(plugin, token)

    def test_configured_hand_token_maps_case_insensitively(self):
        plugin = GesturePlugin.from_config({"gestures": {"HAND_FIST": "fist"}})
        self.assertEqual(
            rig_check._tokens_to_primitives(plugin, " hand_fist,HAND_FIST "), ["fist"]
        )

    def test_raw_primitives_and_named_poses_preserve_names(self):
        plugin = GesturePlugin.from_config({"gestures": None})
        self.assertEqual(
            rig_check._tokens_to_primitives(plugin, "open,pinch,fist,named_pose:table_touch,open"),
            ["open", "pinch", "fist", "named_pose:table_touch"],
        )

    def test_unknown_raw_primitive_rejected_before_any_trajectory_is_planned(self):
        primitive_module = ModuleType("linker_lerobot.hands.primitive_runner")
        runner = Mock()
        runner.supported.return_value = ["open", "pinch", "fist", "named_pose"]
        primitive_module.HandPrimitiveRunner = Mock(return_value=runner)
        hand_module = ModuleType("linker_lerobot.robots.hand")
        hand_module.joint_tables = Mock()
        hand_module.joint_tables.canonical_model.return_value = "o6"
        hand_module.joint_tables.joint_names.return_value = ["j1"]
        hand_module.joint_tables.open_position.return_value = [0.0]
        args = argparse.Namespace(side="right", tokens="fist,not_a_real_primitive")
        plugin = GesturePlugin.from_config({"gestures": None})
        entry = {"urdf": "/unused.urdf", "table_z_m": -.49550}
        with patch.dict(sys.modules, {
            primitive_module.__name__: primitive_module,
            hand_module.__name__: hand_module,
        }), patch.object(rig_check, "_hand_kinematics_for", return_value=(Mock(), entry)), \
                patch.object(rig_check, "_ensure_pose_dir"), \
                patch.object(rig_check, "primitive_joint_trajectory") as plan:
            with self.assertRaisesRegex(ValueError, "not_a_real_primitive"):
                rig_check.list_floors({"hand": {"model": "o6"}}, plugin, args)
            plan.assert_not_called()
            runner.plan_static.assert_not_called()


if __name__ == "__main__":
    unittest.main()
