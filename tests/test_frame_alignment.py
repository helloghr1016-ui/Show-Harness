"""Arm base -> torso/world (z up) alignment.

The station's arm base frames are not z-up (left base z = +world-y, right = -world-y),
so every Show-Harness pose/floor/direction is expressed in the aligned world frame.
These tests pin the transform helpers and the rig's pose round trip.
"""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from core.linker.hand_kinematics import matrix_to_quaternion, quaternion_to_matrix, rpy_to_matrix
from core.linker.linker_interface import LinkerRig, LinkerRigConfig, world_joint_origin

DRIVER_URDF = """<?xml version="1.0"?>
<robot name="driver">
  <link name="world"/>
  <link name="l_base_link"/>
  <joint name="l_fixed" type="fixed">
    <parent link="world"/>
    <child link="l_base_link"/>
    <origin xyz="0 0 0" rpy="-1.5707963267949 0 0"/>
  </joint>
  <link name="r_base_link"/>
  <joint name="r_fixed" type="fixed">
    <parent link="world"/>
    <child link="r_base_link"/>
    <origin xyz="0 -0.18 0" rpy="1.5707963267949 0 0"/>
  </joint>
</robot>
"""


class QuaternionMatrixTests(unittest.TestCase):
    def test_round_trip_arbitrary_rotation(self) -> None:
        rotation = rpy_to_matrix([0.3, -0.4, 0.5])
        quat = matrix_to_quaternion(rotation)
        np.testing.assert_allclose(quaternion_to_matrix(quat), rotation, atol=1e-9)
        self.assertAlmostEqual(float(np.linalg.norm(quat)), 1.0, places=9)

    def test_identity_and_180_degree(self) -> None:
        np.testing.assert_allclose(matrix_to_quaternion(np.eye(3)), [0, 0, 0, 1], atol=1e-9)
        quat = matrix_to_quaternion(rpy_to_matrix([np.pi, 0.0, 0.0]))
        np.testing.assert_allclose(quaternion_to_matrix(quat), np.diag([1.0, -1.0, -1.0]), atol=1e-9)


class WorldJointOriginTests(unittest.TestCase):
    def test_parses_both_sides(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "driver.urdf"
            path.write_text(DRIVER_URDF)
            xyz, rpy = world_joint_origin(path, "right")
            self.assertEqual(xyz, [0.0, -0.18, 0.0])
            np.testing.assert_allclose(rpy, [np.pi / 2, 0.0, 0.0])
            xyz, rpy = world_joint_origin(path, "left")
            self.assertEqual(xyz, [0.0, 0.0, 0.0])
            np.testing.assert_allclose(rpy, [-np.pi / 2, 0.0, 0.0])

    def test_missing_file_or_joint(self) -> None:
        self.assertEqual(world_joint_origin("/nonexistent/driver.urdf", "left"), (None, None))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "driver.urdf"
            path.write_text('<robot name="x"><link name="world"/></robot>')
            self.assertEqual(world_joint_origin(path, "left"), (None, None))


class _Model:
    def __init__(self, pos, quat) -> None:
        self.pos = np.asarray(pos, dtype=float)
        self.quat = np.asarray(quat, dtype=float)

    def fk(self, q):
        return self.pos.copy(), self.quat.copy()


class _Solver:
    def __init__(self) -> None:
        self.pos = None
        self.quat = None

    def solve(self, seed, pos, quat):
        self.pos = np.asarray(pos, dtype=float).copy()
        self.quat = np.asarray(quat, dtype=float).copy()
        return np.asarray(seed, dtype=float).copy()


class RigFrameTests(unittest.TestCase):
    def _rig(self, base_frames=None) -> LinkerRig:
        rig = LinkerRig(LinkerRigConfig(preset_path="station/preset.json", verbose=False))
        if base_frames is not None:
            rig.config.base_frames = base_frames
        rig.robot = SimpleNamespace(
            config=SimpleNamespace(stale_timeout_s=1.0),
            _fk={"right": _Model([0.1, 0.2, 0.3], [0.0, 0.0, 0.0, 1.0])},
        )
        rig._arm_target = {"right": np.zeros(7)}
        rig._ik = {"right": _Solver()}
        return rig

    def test_ee_pose_is_transformed_to_world(self) -> None:
        rig = self._rig({"right": {"xyz": [0.0, -0.18, 0.0], "rpy": [np.pi / 2, 0.0, 0.0]}})
        rig._setup_frames("right")
        pose = rig.ee_pose("right", np.zeros(7))
        np.testing.assert_allclose(pose[:3], [0.1, -0.48, 0.2], atol=1e-9)
        np.testing.assert_allclose(pose[3:], [np.sqrt(0.5), 0.0, 0.0, np.sqrt(0.5)], atol=1e-9)

    def test_set_ee_target_converts_back_to_the_base_frame(self) -> None:
        rig = self._rig({"right": {"xyz": [0.0, -0.18, 0.0], "rpy": [np.pi / 2, 0.0, 0.0]}})
        rig._setup_frames("right")
        world_pose = rig.ee_pose("right", np.zeros(7))
        self.assertTrue(rig.set_ee_target("right", world_pose))
        np.testing.assert_allclose(rig._ik["right"].pos, [0.1, 0.2, 0.3], atol=1e-9)
        np.testing.assert_allclose(rig._ik["right"].quat, [0.0, 0.0, 0.0, 1.0], atol=1e-9)

    def test_identity_without_alignment(self) -> None:
        rig = self._rig()
        rig._t_world_base.pop("right", None)
        rig._t_base_world.pop("right", None)
        pose = rig.ee_pose("right", np.zeros(7))
        np.testing.assert_allclose(pose[:3], [0.1, 0.2, 0.3], atol=1e-9)
        np.testing.assert_allclose(pose[3:], [0.0, 0.0, 0.0, 1.0], atol=1e-9)

    def test_auto_detected_alignment_from_the_station_driver(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "models").mkdir()
            (root / "models" / "driver.urdf").write_text(DRIVER_URDF)
            rig = self._rig()  # no base_frames override
            rig.config.preset_path = str(root / "preset.json")
            rig._setup_frames("right")
            np.testing.assert_allclose(
                rig._t_world_base["right"][:3, :3], rpy_to_matrix([np.pi / 2, 0.0, 0.0]), atol=1e-9
            )
            pose = rig.ee_pose("right", np.zeros(7))
            np.testing.assert_allclose(pose[:3], [0.1, -0.48, 0.2], atol=1e-9)

    def test_identity_fallback_without_driver_or_override(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            rig = self._rig()  # no override
            rig.config.preset_path = str(Path(tmp) / "preset.json")  # no models/driver.urdf
            rig._setup_frames("right")
            np.testing.assert_allclose(rig._t_world_base["right"], np.eye(4))

    def test_left_base_rpy_minus_90_round_trip(self) -> None:
        rig = self._rig({"left": {"xyz": [0.0, 0.0, 0.0], "rpy": [-np.pi / 2, 0.0, 0.0]}})
        rig.robot._fk["left"] = _Model([0.1, 0.2, 0.3], [0.0, 0.0, 0.0, 1.0])
        rig._arm_target["left"] = np.zeros(7)
        rig._ik["left"] = _Solver()
        rig._setup_frames("left")
        pose = rig.ee_pose("left", np.zeros(7))
        np.testing.assert_allclose(pose[:3], [0.1, 0.3, -0.2], atol=1e-9)
        self.assertTrue(rig.set_ee_target("left", pose))
        np.testing.assert_allclose(rig._ik["left"].pos, [0.1, 0.2, 0.3], atol=1e-9)


if __name__ == "__main__":
    unittest.main()
