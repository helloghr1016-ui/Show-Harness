"""Show-Harness adapter for the Linker calibrated stereo perception module.

Calibration loading, camera-profile validation and the live preview stay here;
stereo capture, rectification, depth backends, filtering and sampling live in
``linker_lerobot.perception``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, fields
from pathlib import Path

import cv2
import numpy as np

from core.linker.camera_calibration import CalibrationBundle
from core.linker.depth_preview import DepthPreview

# Re-exported so existing call sites and tests keep one implementation.
from linker_lerobot.perception import (  # noqa: F401
    CalibratedStereo,
    Calibration,
    DepthScene,
    StereoConfig,
    StereoMatcher,
    policy_image,
    policy_to_raw,
)


@dataclass(frozen=True)
class DepthConfig:
    export_dir: str
    validation_path: str
    camera_profile: str
    extrinsic_frame: str = "rectified_left"
    compute_width: int = 640
    min_depth_m: float = 0.12
    max_depth_m: float = 1.2
    max_pair_skew_s: float = 0.005
    max_age_s: float = 0.5
    capture_timeout_s: float = 1.0
    max_surface_spread_m: float = 0.02
    max_depth_uncertainty_m: float = 0.015
    close_height_tolerance_m: float = 0.025
    matcher: str = "sgbm"
    foundation_python: str | None = None
    foundation_module: str | None = None
    foundation_source: str | None = None
    foundation_checkpoint: str | None = None
    foundation_valid_iters: int = 16
    foundation_startup_timeout_s: float = 180.0
    foundation_timeout_s: float = 60.0
    preview_enabled: bool = True
    preview_fps: float = 1.0

    @classmethod
    def from_dict(cls, value):
        if value is None or value == {"enabled": False}:
            return None
        if not isinstance(value, dict) or type(value.get("enabled")) is not bool:
            raise ValueError("calibrated_depth requires an explicit boolean enabled")
        if not value["enabled"]:
            return None
        try:
            cfg = cls(**{k: v for k, v in value.items() if k != "enabled"})
        except TypeError as exc:
            raise ValueError(f"Invalid calibrated_depth settings: {exc}") from exc
        for name in ("export_dir", "validation_path", "camera_profile"):
            if not isinstance(getattr(cfg, name), str) or not getattr(cfg, name):
                raise ValueError(f"calibrated_depth.{name} is required")
        if type(cfg.compute_width) is not int or not 320 <= cfg.compute_width <= 1280:
            raise ValueError("calibrated_depth.compute_width must be an integer from 320 to 1280")
        if type(cfg.preview_enabled) is not bool:
            raise ValueError("calibrated_depth.preview_enabled must be boolean")
        if cfg.matcher not in ("sgbm", "foundation_stereo"):
            raise ValueError("calibrated_depth.matcher must be sgbm or foundation_stereo")
        if cfg.matcher == "foundation_stereo":
            for name in (
                "foundation_python",
                "foundation_module",
                "foundation_source",
                "foundation_checkpoint",
            ):
                if not isinstance(getattr(cfg, name), str) or not getattr(cfg, name):
                    raise ValueError(f"calibrated_depth.{name} is required for FoundationStereo")
        if type(cfg.foundation_valid_iters) is not int or not 1 <= cfg.foundation_valid_iters <= 64:
            raise ValueError("foundation_valid_iters must be an integer from 1 to 64")
        for name in (
            "min_depth_m",
            "max_depth_m",
            "max_pair_skew_s",
            "max_age_s",
            "capture_timeout_s",
            "max_surface_spread_m",
            "max_depth_uncertainty_m",
            "close_height_tolerance_m",
            "foundation_startup_timeout_s",
            "foundation_timeout_s",
            "preview_fps",
        ):
            v = getattr(cfg, name)
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not np.isfinite(v) or v <= 0:
                raise ValueError(f"calibrated_depth.{name} must be finite and positive")
        if not (
            cfg.min_depth_m < cfg.max_depth_m <= 3
            and cfg.max_pair_skew_s <= 0.02
            and cfg.max_age_s <= 1
            and cfg.capture_timeout_s <= 5
            and cfg.close_height_tolerance_m <= 0.05
            and cfg.foundation_startup_timeout_s <= 300
            and cfg.foundation_timeout_s <= 120
            and cfg.preview_fps <= 5
        ):
            raise ValueError("Invalid depth range, freshness limit or closing tolerance")
        return cfg

    def stereo_config(self) -> StereoConfig:
        names = {field.name for field in fields(StereoConfig)}
        return StereoConfig(**{name: getattr(self, name) for name in names})


class CalibratedDepth:
    """Calibration/profile adapter over :class:`CalibratedStereo`."""

    def __init__(self, config: DepthConfig):
        self.config = config
        self.bundle = CalibrationBundle(config.export_dir, config.extrinsic_frame)
        self.bundle.validate_audit(config.validation_path)
        routing = self._build_routing(config, self.bundle)
        calibration = Calibration(
            cameras=dict(self.bundle.cameras),
            digest=self.bundle.digest,
            extrinsic_frame=self.bundle.extrinsic_frame,
        )
        # CalibratedStereo limits OpenCV exactly once, before any capture.
        self._stereo = CalibratedStereo(calibration, routing, config.stereo_config())

    @staticmethod
    def _build_routing(config: DepthConfig, bundle: CalibrationBundle) -> dict:
        profile = json.loads(Path(config.camera_profile).expanduser().read_text())
        routing = {}
        for item in profile["cameras"]:
            view = "agentview" if item["role"] == "head" else "wrist_" + item["role"]
            if view not in bundle.cameras:
                continue
            if view in routing:
                raise ValueError("Duplicate camera role in camera profile")
            eye = item.get("eye", "left")
            if eye not in ("left", "right") or type(item.get("rotate_180", False)) is not bool:
                raise ValueError("Invalid physical eye or image rotation in camera profile")
            key = "head" if view == "agentview" else view
            source = bundle.manifest["cameras"][key]["name"]
            if source != "clawbot_cam_" + item["role"]:
                raise ValueError("Calibration camera identity does not match the camera profile")
            if item["role"] in ("left", "right"):
                candidates = list(
                    (bundle.root / "intrinsics").glob(f"*_{item['serial']}_{item['role']}.yaml")
                )
                if len(candidates) != 1:
                    raise ValueError("Wrist camera serial does not match an exported stereo calibration")
                storage = cv2.FileStorage(str(candidates[0]), cv2.FILE_STORAGE_READ)
                try:
                    for index, eye_name in enumerate(("left", "right")):
                        K = storage.getNode("K_" + eye_name).mat()
                        D = storage.getNode("D_" + eye_name).mat()
                        expected = bundle.cameras[view]
                        if K is None or D is None or not np.allclose(K, expected.K[index]):
                            raise ValueError("Wrist stereo calibration disagrees with session intrinsics")
                        D = D.reshape(-1)
                        if (
                            D.size < expected.D[index].size
                            or not np.allclose(D[: expected.D[index].size], expected.D[index])
                            or not np.allclose(D[expected.D[index].size :], 0)
                        ):
                            raise ValueError("Wrist distortion coefficients disagree with the session")
                finally:
                    storage.release()
            routing[view] = {
                "eye": 0 if eye == "left" else 1,
                "rotate_180": item.get("rotate_180", False),
                "source": source,
                "expected_serial": item["serial"],
                "sensor_size_wh": list(bundle.cameras[view].size),
            }
        if set(routing) != set(bundle.cameras):
            raise ValueError("Depth requires a profile for all three calibrated cameras")
        return routing

    @property
    def source(self):
        return self._stereo.source

    @source.setter
    def source(self, value):
        self._stereo.source = value

    @property
    def preview(self):
        return self._stereo.preview

    @preview.setter
    def preview(self, value):
        self._stereo.preview = value

    @property
    def matchers(self):
        return self._stereo.matchers

    @property
    def routing(self):
        return self._stereo.routing

    @property
    def disparity_backend(self):
        return self._stereo.disparity_backend

    @property
    def inference_gate(self):
        return self._stereo.inference_gate

    def compute_depth(self, view, images):
        return self._stereo.compute_depth(view, images)

    def start_preview(self, is_active):
        if (
            self.config.preview_enabled
            and self._stereo.source is not None
            and self._stereo.preview is None
        ):
            preview = DepthPreview(self._stereo, is_active)
            self._stereo.preview = preview
            preview.start()

    def preview_snapshot(self):
        return self._stereo.preview.snapshot() if self._stereo.preview is not None else None

    def prepare(self):
        self._stereo.prepare()

    def connect(self):
        self._stereo.connect()

    def close(self):
        self._stereo.close()

    def capture(self, resolution, sizes, *, views=None):
        return self._stereo.capture(resolution, sizes, views=views)
