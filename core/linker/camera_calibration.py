"""Read calibrated camera geometry without importing ROS or a robot driver.

T_A_B maps B to A. Wrist parents are SDK flanges, never implicitly the runtime TCP.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from core.linker.view_geometry import transform_matrix

CAMERAS = {"agentview": "head", "wrist_left": "wrist_left", "wrist_right": "wrist_right"}


def rotation_transform(rotation):
    result = np.eye(4)
    result[:3, :3] = rotation
    return transform_matrix(result)


@dataclass
class StereoCalibration:
    camera: str
    size: tuple[int, int]
    K: tuple[np.ndarray, np.ndarray]
    D: tuple[np.ndarray, np.ndarray]
    R: tuple[np.ndarray, np.ndarray]
    P: tuple[np.ndarray, np.ndarray]
    parent_T_rect_left: np.ndarray
    parent_frame: str

    @property
    def baseline_m(self):
        return float(-self.P[1][0, 3] / self.P[1][0, 0])

    def rectified_pixel(self, raw_uv, eye: int, width: int):
        scale = width / self.size[0]
        size = (width, round(self.size[1] * scale))
        affine = np.array(
            [
                [scale, 0, (scale - 1) / 2],
                [0, size[1] / self.size[1], (size[1] / self.size[1] - 1) / 2],
                [0, 0, 1],
            ]
        )
        intrinsic = affine @ self.P[eye][:, :3]
        uv = cv2.undistortPoints(
            np.asarray(raw_uv, float).reshape(1, 1, 2), self.K[eye], self.D[eye], R=self.R[eye], P=intrinsic
        ).reshape(2)
        return uv


class CalibrationBundle:
    def __init__(self, root: str | Path, extrinsic_frame: str):
        if extrinsic_frame not in ("raw_left", "rectified_left"):
            raise ValueError("Calibration extrinsic_frame must explicitly be raw_left or rectified_left")
        self.root = Path(root).expanduser().resolve()
        manifest_path = self.root / "intrinsics/joint_session_manifest.json"
        self.manifest = json.loads(manifest_path.read_text())
        if self.manifest.get("coordinate_convention") != "T_A_B: B→A; translation=m; ee=flange":
            raise ValueError("Unsupported calibration transform, units or flange convention")
        result_path = self.root / "extrinsics" / self.manifest["session_id"] / "full_calibration_result.npz"
        self.digest = hashlib.sha256(manifest_path.read_bytes() + result_path.read_bytes()).hexdigest()
        with np.load(result_path, allow_pickle=False) as data:
            self.transforms = {k: transform_matrix(data[k]) for k in data.files if k.startswith("T_")}
        self.extrinsic_frame = extrinsic_frame
        self.cameras = {}
        for logical, key in CAMERAS.items():
            value = self.manifest["cameras"][key]
            infos = [value[eye + "_info"] for eye in ("left", "right")]
            size = tuple(int(infos[0][k]) for k in ("width", "height"))
            if min(size) <= 0 or size != tuple(int(infos[1][k]) for k in ("width", "height")):
                raise ValueError(f"{key}: invalid stereo image sizes")
            K = tuple(np.array(info["k"], float).reshape(3, 3) for info in infos)
            D = tuple(np.array(info["d"], float).reshape(-1) for info in infos)
            R = tuple(np.array(info["r"], float).reshape(3, 3) for info in infos)
            P = tuple(np.array(info["p"], float).reshape(3, 4) for info in infos)
            for i in range(2):
                if (
                    not all(np.isfinite(a).all() for a in (K[i], D[i], R[i], P[i]))
                    or K[i][0, 0] <= 0
                    or K[i][1, 1] <= 0
                    or P[i][0, 0] <= 0
                    or P[i][1, 1] <= 0
                    or not np.allclose(K[i][2], [0, 0, 1])
                    or not np.allclose(P[i][2], [0, 0, 1, 0])
                    or not np.allclose([K[i][0, 1], K[i][1, 0], P[i][0, 1], P[i][1, 0]], 0)
                    or D[i].size not in (4, 5, 8, 12, 14)
                ):
                    raise ValueError(f"{key}: invalid camera matrices")
                rotation_transform(R[i])
            if not np.allclose(P[0][:, :3], P[1][:, :3]) or not np.allclose(P[0][:, 3], 0):
                raise ValueError(f"{key}: requires rectified stereo with a shared intrinsic matrix")
            if not np.allclose(P[1][1:, 3], 0) or P[1][0, 3] >= 0:
                raise ValueError(f"{key}: requires a positive horizontal stereo baseline")
            if -P[1][0, 3] / P[1][0, 0] > 0.5:
                raise ValueError(f"{key}: stereo baseline must use meters and be at most 0.5 m")
            transform = self.transforms[
                "T_world_headcam" if key == "head" else "T_ee_" + key.replace("wrist_", "wristcam_")
            ]
            if extrinsic_frame == "raw_left":
                transform = transform @ rotation_transform(R[0].T)
            self.cameras[logical] = StereoCalibration(
                logical, size, K, D, R, P, transform, "calibration_world" if key == "head" else "sdk_flange"
            )

    def validate_audit(self, path):
        path = Path(path).expanduser()
        if not path.is_file():
            raise ValueError(
                "Run scripts/linker/audit_camera_calibration.py before enabling calibrated depth"
            )
        audit = json.loads(path.read_text())
        if (
            audit.get("schema_version") != 1
            or audit.get("calibration_digest") != self.digest
            or audit.get("extrinsic_frame") != self.extrinsic_frame
            or audit.get("passed") is not True
        ):
            raise ValueError("Calibration requires a matching successful offline projection audit")


def load_observation_bundle(path):
    """Decode the calibration archive's JSON/array format; never unpickle input."""
    with np.load(path, allow_pickle=False) as arrays:
        schema = json.loads(str(arrays["schema_json"]))
        if schema["version"] != 1:
            raise ValueError("Unsupported observation archive")

        def decode(value):
            if not isinstance(value, dict):
                return value
            if "array" in value:
                return arrays[value["array"]].copy()
            if "dict" in value:
                return {k: decode(v) for k, v in value["dict"].items()}
            if "tuple" in value:
                return tuple(decode(v) for v in value["tuple"])
            return [decode(v) for v in value["list"]]

        return decode(schema["value"])
