"""Offline camera projection for calibration evaluation; never emits robot commands.

A_T_B maps coordinates in B into A. Wrist calibration stores tool_T_camera;
fixed calibration stores world_T_camera. Poses are measured world xyz + xyzw.
Pixels use original sensor coordinates, x right/y down; depth is optical Z in meters.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from scipy.spatial.transform import Rotation


def _array(value: Any, shape: tuple[int, ...], name: str) -> np.ndarray:
    result = np.asarray(value, dtype=float)
    if result.shape != shape or not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must be finite with shape {shape}")
    return result


def pose_matrix(pose: Any) -> np.ndarray:
    values = _array(pose, (7,), "measured pose xyz+xyzw")
    if abs(np.linalg.norm(values[3:]) - 1) > 1e-3:
        raise ValueError("measured pose quaternion must be normalized")
    matrix = np.eye(4)
    matrix[:3, :3] = Rotation.from_quat(values[3:]).as_matrix()
    matrix[:3, 3] = values[:3]
    return matrix


def transform_matrix(value: Any) -> np.ndarray:
    matrix = _array(value, (4, 4), "parent_T_camera")
    rotation = matrix[:3, :3]
    if (
        not np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-8)
        or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6)
        or not np.isclose(np.linalg.det(rotation), 1, atol=1e-6)
    ):
        raise ValueError("camera extrinsic must be a rigid proper transform, not a reflection")
    return matrix


@dataclass(frozen=True)
class CameraCalibration:
    """An explicitly bounded camera model, separate for every physical camera."""

    camera: str
    version: str
    mount: str
    image_size_wh: tuple[int, int]
    intrinsic: np.ndarray
    distortion: np.ndarray
    parent_T_camera: np.ndarray
    depth_range_m: tuple[float, float]
    reference_tool_pose: np.ndarray | None
    max_translation_m: float
    max_rotation_rad: float

    @classmethod
    def from_dict(cls, value: dict) -> CameraCalibration:
        camera, version, mount = value["camera"], value["version"], value["mount"]
        if not camera or not version or mount not in ("fixed", "wrist"):
            raise ValueError("camera identity, version and fixed/wrist mount are required")
        size = _array(value["image_size_wh"], (2,), "image_size_wh")
        if np.any(size <= 0) or np.any(size != np.floor(size)):
            raise ValueError("image dimensions must be positive integers")
        intrinsic = _array(value["intrinsic"], (3, 3), "intrinsic")
        if (
            intrinsic[0, 0] <= 0
            or intrinsic[1, 1] <= 0
            or intrinsic[0, 1] != 0
            or intrinsic[1, 0] != 0
            or not np.allclose(intrinsic[2], [0, 0, 1])
        ):
            raise ValueError("intrinsic must use the OpenCV zero-skew pinhole convention")
        distortion = np.asarray(value["distortion"], dtype=float)
        if (
            distortion.ndim != 1
            or distortion.size not in (4, 5, 8, 12, 14)
            or not np.all(np.isfinite(distortion))
        ):
            raise ValueError("explicit finite OpenCV distortion coefficients are required")
        depth = _array(value["depth_range_m"], (2,), "depth_range_m")
        if not 0 < depth[0] < depth[1]:
            raise ValueError("depth range must be positive and ordered")
        reference = None
        translation, rotation = 0.0, 0.0
        if mount == "wrist":
            reference = _array(value["reference_tool_pose"], (7,), "reference_tool_pose")
            pose_matrix(reference)
            translation = float(value["max_translation_m"])
            rotation = float(value["max_rotation_rad"])
            if not np.isfinite(translation) or translation <= 0 or not 0 < rotation <= np.pi:
                raise ValueError("wrist calibration requires finite positive position/orientation bounds")
        return cls(
            camera,
            version,
            mount,
            tuple(size.astype(int)),
            intrinsic,
            distortion,
            transform_matrix(value["parent_T_camera"]),
            tuple(depth),
            reference,
            translation,
            rotation,
        )

    def world_T_camera(self, measured_pose: Any = None) -> np.ndarray:
        if self.mount == "fixed":
            return self.parent_T_camera.copy()
        tool = pose_matrix(measured_pose)
        reference = pose_matrix(self.reference_tool_pose)
        distance = np.linalg.norm(tool[:3, 3] - reference[:3, 3])
        angle = Rotation.from_matrix(tool[:3, :3] @ reference[:3, :3].T).magnitude()
        if distance > self.max_translation_m or angle > self.max_rotation_rad:
            raise ValueError("measured tool pose is outside the calibrated range")
        return tool @ self.parent_T_camera

    def project(self, point_world: Any, measured_pose: Any = None) -> np.ndarray:
        point = _array(point_world, (3,), "point_world")
        transform = self.world_T_camera(measured_pose)
        camera_point = transform[:3, :3].T @ (point - transform[:3, 3])
        if not self.depth_range_m[0] <= camera_point[2] <= self.depth_range_m[1]:
            raise ValueError("target depth is outside the calibrated range or behind the camera")
        pixels, _ = cv2.projectPoints(
            camera_point.reshape(1, 3), np.zeros(3), np.zeros(3), self.intrinsic, self.distortion
        )
        uv = pixels.reshape(2)
        width, height = self.image_size_wh
        if not (np.all(np.isfinite(uv)) and 0 <= uv[0] < width and 0 <= uv[1] < height):
            raise ValueError("projected target leaves the image")
        return uv

    def displacement(self, point_world: Any, before_pose: Any, after_pose: Any) -> np.ndarray:
        """Predict apparent motion of a STATIONARY target between measured tool poses."""
        return self.project(point_world, after_pose) - self.project(point_world, before_pose)


def sensor_to_observation(uv: Any, metadata: dict, *, inverse: bool = False) -> np.ndarray:
    """Map pixel centers through the actual OpenCV resize and padding (or undo it)."""
    pixel = _array(uv, (2,), "pixel")
    scale = _array(metadata["scale_xy"], (2,), "scale_xy")
    padding = _array(metadata["padding_xy"], (2,), "padding_xy")
    if np.any(scale <= 0) or metadata.get("rotation_degrees", 0) or metadata.get("flip"):
        raise ValueError("only positive scale with unrotated, unmirrored padding is supported")
    if inverse:
        return (pixel - padding + 0.5) / scale - 0.5
    return (pixel + 0.5) * scale - 0.5 + padding
