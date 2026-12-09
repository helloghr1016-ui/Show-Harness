"""Projection and calibration-readiness checks use synthetic cameras and saved files only."""

from __future__ import annotations

import json
import threading
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

from core.linker.dual_session import DualLinkerSession
from core.linker.view_geometry import CameraCalibration, sensor_to_observation
from scripts.linker.check_view_dataset import audit_rollout, evaluate

POSE = np.array([0, 0, 0, 0, 0, 0, 1.0])


def calibration(mount="wrist", extrinsic=None):
    return {
        "camera": "synthetic_only",
        "version": "test-1",
        "mount": mount,
        "image_size_wh": [640, 400],
        "intrinsic": [[200, 0, 320], [0, 200, 200], [0, 0, 1]],
        "distortion": [0, 0, 0, 0, 0],
        "parent_T_camera": np.eye(4).tolist() if extrinsic is None else extrinsic.tolist(),
        "depth_range_m": [0.1, 2],
        "reference_tool_pose": POSE.tolist(),
        "max_translation_m": 0.5,
        "max_rotation_rad": np.pi / 2,
    }


class ViewGeometryTests(unittest.TestCase):
    def test_stationary_target_moves_opposite_eye_in_hand_translation(self):
        model = CameraCalibration.from_dict(calibration())
        moved = POSE.copy()
        moved[0] = 0.02
        np.testing.assert_allclose(model.displacement([0, 0, 1], POSE, moved), [-4, 0], atol=1e-9)
        fixed = CameraCalibration.from_dict(calibration("fixed"))
        np.testing.assert_allclose(fixed.displacement([0, 0, 1], POSE, moved), [0, 0])
        np.testing.assert_allclose(fixed.project([0.02, 0, 1]) - fixed.project([0, 0, 1]), [4, 0])

    def test_left_and_right_mounts_have_independent_motion_signs(self):
        rotated = np.eye(4)
        rotated[:3, :3] = Rotation.from_euler("z", 180, degrees=True).as_matrix()
        left = CameraCalibration.from_dict(calibration())
        right = CameraCalibration.from_dict(calibration(extrinsic=rotated))
        moved = POSE.copy()
        moved[0] = 0.02
        np.testing.assert_allclose(left.displacement([0, 0, 1], POSE, moved), [-4, 0], atol=1e-9)
        np.testing.assert_allclose(right.displacement([0, 0, 1], POSE, moved), [4, 0], atol=1e-9)

    def test_each_world_rotation_updates_projection_from_full_measured_pose(self):
        model = CameraCalibration.from_dict(calibration())
        yaw = POSE.copy()
        yaw[3:] = Rotation.from_euler("z", 90, degrees=True).as_quat()
        np.testing.assert_allclose(model.project([0.1, 0, 1], yaw), [320, 180], atol=1e-9)
        pitch = POSE.copy()
        pitch[3:] = Rotation.from_euler("y", 10, degrees=True).as_quat()
        roll = POSE.copy()
        roll[3:] = Rotation.from_euler("x", 10, degrees=True).as_quat()
        shift = 200 * np.tan(np.deg2rad(10))
        np.testing.assert_allclose(model.project([0, 0, 1], pitch), [320 - shift, 200], atol=1e-9)
        np.testing.assert_allclose(model.project([0, 0, 1], roll), [320, 200 + shift], atol=1e-9)

    def test_tool_camera_translation_is_rotated_with_tool(self):
        extrinsic = np.eye(4)
        extrinsic[0, 3] = 0.1
        model = CameraCalibration.from_dict(calibration(extrinsic=extrinsic))
        yaw = POSE.copy()
        yaw[3:] = Rotation.from_euler("z", 90, degrees=True).as_quat()
        np.testing.assert_allclose(model.world_T_camera(yaw)[:3, 3], [0, 0.1, 0], atol=1e-9)

    def test_bounds_missing_depth_and_invalid_extrinsics_are_rejected(self):
        model = CameraCalibration.from_dict(calibration())
        for point in ([0, 0, -1], [0, 0, 3], [10, 0, 1], [np.nan, 0, 1]):
            with self.subTest(point=point), self.assertRaises(ValueError):
                model.project(point, POSE)
        far = POSE.copy()
        far[0] = 1
        with self.assertRaises(ValueError):
            model.project([0, 0, 1], far)
        tilted = POSE.copy()
        tilted[3:] = Rotation.from_euler("y", 120, degrees=True).as_quat()
        with self.assertRaises(ValueError):
            model.project([0, 0, 1], tilted)
        reflected = np.eye(4)
        reflected[0, 0] = -1
        with self.assertRaises(ValueError):
            CameraCalibration.from_dict(calibration(extrinsic=reflected))
        with self.assertRaises(ValueError):
            model.project([0, 0, 1], [0] * 7)

    def test_letterbox_roundtrip_uses_pixel_centers_and_integer_resize(self):
        metadata = {"scale_xy": [0.4, 157 / 394], "padding_xy": [0, 49]}
        pixel = np.array([319.5, 196.5])
        observation = sensor_to_observation(pixel, metadata)
        np.testing.assert_allclose(observation, [127.5, 127.0])
        np.testing.assert_allclose(sensor_to_observation(observation, metadata, inverse=True), pixel)

    def test_session_reports_real_image_shapes_but_does_not_claim_capture_sync(self):
        session = object.__new__(DualLinkerSession)
        session.config = SimpleNamespace(
            use_mock_cameras=False,
            front_camera="front-id",
            wrist_cameras={"left": "left-id", "right": "right-id"},
            observation_resolution=256,
        )
        session._connected = True
        session._obs_lock = threading.Lock()
        frames = {
            "front-id": np.zeros((394, 640, 3), np.uint8),
            "left-id": np.ones((400, 640, 3), np.uint8),
            "right-id": np.full((400, 640, 3), 2, np.uint8),
        }
        session.rig = SimpleNamespace(read_camera=lambda name: frames[name])
        session.robots = {
            side: SimpleNamespace(
                get_ee_pose=lambda: POSE.copy(), get_gripper_position=lambda: [0.08], hand_feedback=lambda: {}
            )
            for side in ("left", "right")
        }
        obs = session.get_observation()
        meta = obs["image_metadata"]
        self.assertEqual(meta["agentview"]["resized_shape"], [157, 256])
        self.assertEqual(meta["agentview"]["padding_xy"], [0, 49])
        self.assertEqual(meta["wrist_left"]["camera"], "left-id")
        self.assertFalse(meta["wrist_right"]["capture_time_known"])
        self.assertIsNone(meta["wrist_right"]["capture_timestamp"])
        self.assertIn("pose_sample", obs["left"])
        single = session.get_arm_observation("right")
        self.assertEqual(single["image_metadata"]["wrist"]["camera"], "right-id")

    def test_old_logs_are_not_mistaken_for_complete_calibration_data(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "steps.jsonl"
            path.write_text(json.dumps({"left": {"eef": [0, 0, 1], "act": "MV_FWD"}}) + "\n")
            report = audit_rollout(path)
            self.assertFalse(report["ready_for_hand_eye_calibration"])
            self.assertEqual(report["issues"]["left.observed_pose.missing_or_invalid"], 1)

    def test_evaluation_catches_wrong_mount_and_does_not_authorize_deployment(self):
        moved = POSE.copy()
        moved[0] = 0.02
        sample = {
            "camera": "right",
            "target_stationary": True,
            "pixel_frame": "sensor",
            "point_world_m": [0, 0, 1],
            "before_pose": POSE.tolist(),
            "after_pose": moved.tolist(),
            "before_uv": [320, 200],
            "after_uv": [316, 200],
        }
        result = evaluate({"right": calibration()}, [sample], 0.1)
        self.assertTrue(result["all_supplied_samples_pass"])
        self.assertFalse(result["deployment_validated"])
        rotated = np.eye(4)
        rotated[:3, :3] = Rotation.from_euler("z", 180, degrees=True).as_matrix()
        result = evaluate({"right": calibration(extrinsic=rotated)}, [sample], 0.1)
        self.assertFalse(result["all_supplied_samples_pass"])


if __name__ == "__main__":
    unittest.main()
