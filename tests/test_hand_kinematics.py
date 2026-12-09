"""Hand lowest-point FK: URDF parsing, mimic joints, the TCP mount and orientation.

The synthetic-URDF tests pin the transform math exactly; the O6 test (skipped when the
linker_lerobot primitive submodule is absent) pins the numbers the linker hand guard
relies on: an open hand reaches ~7 cm lower than a fist.
"""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from core.linker.hand_kinematics import (
    HandKinematics,
    hand_floor_entry,
    hand_floor_ready,
    quaternion_to_matrix,
    rpy_to_matrix,
)

TRIANGLE_Z0 = """solid t
facet normal 0 0 1
 outer loop
  vertex 0 0 0
  vertex 0.01 0 0
  vertex 0 0.01 0
 endloop
endfacet
endsolid t
"""

TIP_TRIANGLE = """solid t
facet normal 0 0 1
 outer loop
  vertex 0 0 0
  vertex 0.1 0 0
  vertex 0 0 0.02
 endloop
endfacet
endsolid t
"""

SYNTHETIC_URDF = """<?xml version="1.0"?>
<robot name="test_hand">
  <link name="base">
    <visual>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <geometry><mesh filename="meshes/base.stl"/></geometry>
    </visual>
  </link>
  <joint name="rh_j1" type="revolute">
    <origin xyz="0 0 0.05" rpy="0 0 0"/>
    <parent link="base"/>
    <child link="l1"/>
    <axis xyz="0 1 0"/>
    <limit lower="0" upper="1.6" effort="1" velocity="1"/>
  </joint>
  <link name="l1">
    <visual>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <geometry><mesh filename="meshes/tip.stl"/></geometry>
    </visual>
  </link>
  <joint name="rh_j2" type="revolute">
    <origin xyz="0 0 0.03" rpy="0 0 0"/>
    <parent link="l1"/>
    <child link="l2"/>
    <axis xyz="0 1 0"/>
    <limit lower="0" upper="2.0" effort="1" velocity="1"/>
    <mimic joint="rh_j1" multiplier="2.0" offset="0"/>
  </joint>
  <link name="l2"/>
</robot>
"""

O6_URDF = (
    Path(__file__).resolve().parents[2]
    / "primitive"
    / "data"
    / "urdf"
    / "o6"
    / "right"
    / "linkerhand_o6_right.urdf"
)

IDENTITY_POSE = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
HAND_DOWN_POSE = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])  # 180 deg about x


class SyntheticKinematicsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory()
        root = Path(cls._tmp.name)
        (root / "meshes").mkdir()
        (root / "meshes" / "base.stl").write_text(TRIANGLE_Z0)
        (root / "meshes" / "tip.stl").write_text(TIP_TRIANGLE)
        (root / "hand.urdf").write_text(SYNTHETIC_URDF)
        cls.urdf = root / "hand.urdf"
        cls.kin = HandKinematics(cls.urdf, active_joint_names=("j1",))

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def test_active_joints_bind_by_suffix_and_mimic_expands(self) -> None:
        angles = self.kin.joint_angles([0.5])
        self.assertAlmostEqual(angles["rh_j1"], 0.5)
        self.assertAlmostEqual(angles["rh_j2"], 1.0)  # 2.0 x rh_j1
        self.assertEqual(self.kin.base_link, "base")

    def test_open_and_rotated_drop(self) -> None:
        # q=0: the tip sits at z>=0.05, the base triangle at z=0 -> 0 is lowest.
        self.assertAlmostEqual(self.kin.lowest_z(IDENTITY_POSE, [0.0]), 0.0, places=6)
        # q=1.6 about +y swings the 0.1 m tip to z = 0.05 - 0.1*sin(1.6)
        expected = 0.05 - 0.1 * np.sin(1.6)
        self.assertAlmostEqual(self.kin.lowest_z(IDENTITY_POSE, [1.6]), expected, places=4)
        self.assertAlmostEqual(self.kin.drop(IDENTITY_POSE, [1.6]), -expected, places=4)
        # Hand +Z pointing down: the 0.07 m tip is the lowest point.
        self.assertAlmostEqual(self.kin.drop(HAND_DOWN_POSE, [0.0]), 0.07, places=6)

    def test_tcp_mount_shifts_the_lowest_point(self) -> None:
        mounted = HandKinematics(
            self.urdf, mount_xyz=(0.0, 0.0, 0.05), active_joint_names=("j1",)
        )
        # The mount offset is expressed in the TCP frame; with the hand upside down
        # (+Z down) a +0.05 m TCP-z offset lowers every point by 5 cm.
        self.assertAlmostEqual(
            mounted.lowest_z(HAND_DOWN_POSE, [0.0]),
            self.kin.lowest_z(HAND_DOWN_POSE, [0.0]) - 0.05,
            places=6,
        )

    def test_pose_z_enters_the_floor(self) -> None:
        raised = HAND_DOWN_POSE.copy()
        raised[2] = 0.4
        self.assertAlmostEqual(self.kin.drop(raised, [0.0]), 0.07, places=6)
        self.assertAlmostEqual(self.kin.lowest_z(raised, [0.0]), 0.33, places=6)

    def test_extent_along_hand_axis(self) -> None:
        self.assertAlmostEqual(self.kin.extent_along_hand_z([0.0]), 0.07, places=6)

    def test_drop_hand_down_applies_the_mount(self) -> None:
        # The offline preview uses drop_hand_down; unlike extent_along_hand_z it must
        # include the TCP->hand mount.
        self.assertAlmostEqual(self.kin.drop_hand_down([0.0]), 0.07, places=6)
        mounted = HandKinematics(
            self.urdf, mount_xyz=(0.0, 0.0, 0.05), active_joint_names=("j1",)
        )
        self.assertAlmostEqual(mounted.drop_hand_down([0.0]), 0.12, places=6)

    def test_support_point_is_the_lowest_point(self) -> None:
        point = self.kin.support_point_hand(HAND_DOWN_POSE, [0.0])
        rotation = quaternion_to_matrix(HAND_DOWN_POSE[3:]) @ np.eye(3)
        self.assertAlmostEqual(float((rotation @ point)[2]), self.kin.lowest_z(HAND_DOWN_POSE, [0.0]))

    def test_rpy_matches_urdf_fixed_axis_convention(self) -> None:
        # R = Rz(yaw) Ry(pitch) Rx(roll): a pure pitch about +y by 90 deg maps +z to +x.
        matrix = rpy_to_matrix([0.0, np.pi / 2, 0.0])
        np.testing.assert_allclose(matrix @ np.array([0.0, 0.0, 1.0]), [1.0, 0.0, 0.0], atol=1e-9)


@unittest.skipUnless(O6_URDF.is_file(), "linker_lerobot O6 right-hand URDF not present")
class O6KinematicsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.kin = HandKinematics(O6_URDF)

    def test_open_reaches_much_lower_than_fist(self) -> None:
        open_drop = self.kin.drop(HAND_DOWN_POSE, np.zeros(6))
        fist = np.array([0.58, 0.79, 1.6, 1.6, 1.6, 1.6])
        fist_drop = self.kin.drop(HAND_DOWN_POSE, fist)
        # Measured from the mesh: ~0.177 m open, ~0.114 m fist.
        self.assertGreater(open_drop, 0.15)
        self.assertLess(open_drop, 0.20)
        self.assertGreater(open_drop, fist_drop + 0.04)

    def test_orientation_changes_the_drop(self) -> None:
        open_drop = self.kin.drop(HAND_DOWN_POSE, np.zeros(6))
        up_drop = self.kin.drop(IDENTITY_POSE, np.zeros(6))
        self.assertLess(up_drop, 0.01)  # hand points up: nothing hangs below the TCP
        self.assertGreater(open_drop, up_drop + 0.15)

    def test_drop_hand_down_matches_the_down_pose(self) -> None:
        self.assertAlmostEqual(
            self.kin.drop_hand_down(np.zeros(6)),
            self.kin.drop(HAND_DOWN_POSE, np.zeros(6)),
            places=6,
        )

    def test_mimic_couplings_are_applied(self) -> None:
        angles = self.kin.joint_angles([0.5, 0.3, 0.8, 0.8, 0.8, 0.8])
        self.assertAlmostEqual(angles["rh_thumb_ip"], 1.86 * 0.5, places=6)
        self.assertAlmostEqual(angles["rh_index_dip"], 0.89 * 0.8, places=6)
        self.assertAlmostEqual(angles["rh_thumb_cmc_yaw"], 0.3, places=6)

    def test_all_fingertip_links_have_geometry(self) -> None:
        links = self.kin.geometry_links
        for name in ("thumb", "index", "middle", "ring", "pinky"):
            self.assertTrue(any(link.endswith(f"{name}_distal") for link in links), links)

    def test_support_point_matches_lowest_z(self) -> None:
        q = np.array([0.3, 0.5, 0.7, 0.7, 0.7, 0.7])
        pose = np.array([0.4, 0.2, 0.3, 0.0, 0.0, 0.7071068, 0.7071068])
        point = self.kin.support_point_hand(pose, q)
        rotation = quaternion_to_matrix(pose[3:]) @ self.kin.mount_rotation
        base_z = (rotation @ point + quaternion_to_matrix(pose[3:]) @ self.kin.mount_xyz + pose[:3])[2]
        self.assertAlmostEqual(float(base_z), self.kin.lowest_z(pose, q), places=9)


class HandFloorConfigTests(unittest.TestCase):
    def test_entry_and_ready_flags(self) -> None:
        cfg = {"hand": {"floor": {"right": {"urdf": "/x.urdf", "table_z_m": 0.01}}}}
        self.assertEqual(hand_floor_entry(cfg, "right")["table_z_m"], 0.01)
        self.assertTrue(hand_floor_ready(cfg, "right"))
        self.assertFalse(hand_floor_ready(cfg, "left"))
        self.assertIsNone(hand_floor_entry(cfg, "left"))
        cfg["hand"]["floor"]["right"]["table_z_m"] = None
        self.assertFalse(hand_floor_ready(cfg, "right"))


if __name__ == "__main__":
    unittest.main()
