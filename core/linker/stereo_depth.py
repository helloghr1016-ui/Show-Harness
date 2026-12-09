"""Calibrated stereo surface measurements; no robot actions or inferred grasp success."""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from core.linker.camera_calibration import CalibrationBundle, StereoCalibration
from core.linker.depth_preview import DepthInferenceGate, DepthPreview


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


def policy_image(raw, *, rotate_180, size_wh, resolution):
    """Preserve the existing display orientation, retaining the full pixel mapping."""
    h, w = raw.shape[:2]
    frame = np.rot90(raw, 2).copy() if rotate_180 else raw
    if size_wh is not None:
        frame = cv2.resize(frame, size_wh, interpolation=cv2.INTER_AREA)
    ih, iw = frame.shape[:2]
    scale = min(resolution / iw, resolution / ih) if resolution else 1
    ow, oh = int(iw * scale), int(ih * scale)
    pad = [(resolution - ow) // 2, (resolution - oh) // 2] if resolution else [0, 0]
    resized = cv2.resize(frame, (ow, oh), interpolation=cv2.INTER_AREA)
    if resolution:
        frame = np.zeros((resolution, resolution, 3), np.uint8)
        frame[pad[1] : pad[1] + oh, pad[0] : pad[0] + ow] = resized
    else:
        frame = resized
    return np.ascontiguousarray(frame), {
        "sensor_size_wh": [w, h],
        "original_shape": [h, w],
        "output_shape": list(frame.shape[:2]),
        "resized_shape": [oh, ow],
        "content_size_wh": [ow, oh],
        "scale_xy": [ow / w, oh / h],
        "padding_xy": pad,
        "rotation_degrees": 180 if rotate_180 else 0,
        "flip": None,
    }


def policy_to_raw(uv, mapping):
    uv = np.asarray(uv, float)
    if uv.shape != (2,) or not np.isfinite(uv).all() or np.any(uv < 0) or np.any(uv > 1):
        raise ValueError("Surface point must be finite normalized image coordinates")
    h, w = mapping["output_shape"]
    pixel = uv * [w - 1, h - 1]
    local = pixel - mapping["padding_xy"]
    if np.any(local < 0) or np.any(local >= mapping["content_size_wh"]):
        raise ValueError("Surface point is in image padding")
    raw = (local + 0.5) / mapping["scale_xy"] - 0.5
    if mapping["rotation_degrees"] == 180:
        raw = np.asarray(mapping["sensor_size_wh"]) - 1 - raw
    return raw


class StereoMatcher:
    def __init__(self, calibration: StereoCalibration, config: DepthConfig, disparity_backend=None):
        self.calibration, self.config = calibration, config
        self.disparity_backend = disparity_backend
        if config.matcher == "foundation_stereo" and disparity_backend is None:
            raise ValueError("FoundationStereo requires an initialized disparity backend")
        width = min(config.compute_width, calibration.size[0])
        height = round(calibration.size[1] * width / calibration.size[0])
        self.size = width, height
        sx, sy = width / calibration.size[0], height / calibration.size[1]
        scale = np.array([[sx, 0, (sx - 1) / 2], [0, sy, (sy - 1) / 2], [0, 0, 1]])
        self.K = scale @ calibration.P[0][:, :3]
        self.maps = [
            cv2.initUndistortRectifyMap(
                calibration.K[i], calibration.D[i], calibration.R[i], self.K, self.size, cv2.CV_32FC1
            )
            for i in range(2)
        ]
        disparities = int(np.ceil(self.K[0, 0] * calibration.baseline_m / config.min_depth_m / 16)) * 16
        # Excessive search width removes the center of the usable stereo overlap.
        # Very near points outside this search are unavailable, never extrapolated.
        self.disparities = max(16, min(disparities, (width // 3 // 16) * 16))
        self.matchers = (
            []
            if disparity_backend is not None
            else [
                cv2.StereoSGBM_create(
                    minDisparity=minimum,
                    numDisparities=self.disparities,
                    blockSize=5,
                    P1=8 * 25,
                    P2=32 * 25,
                    disp12MaxDiff=1,
                    uniquenessRatio=12,
                    speckleWindowSize=50,
                    speckleRange=2,
                    mode=cv2.STEREO_SGBM_MODE_SGBM,
                )
                for minimum in (0, -self.disparities)
            ]
        )
        if disparity_backend is not None:
            self.disparities = width

    def compute(self, pair):
        images = []
        for eye, raw in enumerate(pair):
            if raw.shape[:2] != self.calibration.size[::-1]:
                raise ValueError("Stereo image size differs from calibration")
            image = raw if self.disparity_backend is not None else cv2.cvtColor(raw, cv2.COLOR_RGB2GRAY)
            images.append(cv2.remap(image, *self.maps[eye], interpolation=cv2.INTER_LINEAR))
        if self.disparity_backend is not None:
            ds = self.disparity_backend.compute(images)
            images = [cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) for image in images]
        else:
            ds = [
                self.matchers[i].compute(images[i], images[1 - i]).astype(np.float32) / 16 for i in range(2)
            ]
        output = []
        yy, xx = np.indices(ds[0].shape)
        for eye, disparity in enumerate(ds):
            finite = np.isfinite(disparity) & (np.abs(disparity) < self.size[0])
            other_x = np.rint(xx - np.where(finite, disparity, 0)).astype(int)
            inside = (other_x >= 0) & (other_x < self.size[0])
            other = ds[1 - eye][yy, np.clip(other_x, 0, self.size[0] - 1)]
            d = disparity if eye == 0 else -disparity
            depth = self.K[0, 0] * self.calibration.baseline_m / np.maximum(d, 0.01)
            texture = cv2.boxFilter(images[eye].astype(np.float32) ** 2, -1, (5, 5))
            texture -= cv2.boxFilter(images[eye].astype(np.float32), -1, (5, 5)) ** 2
            valid = (
                inside
                & finite
                & np.isfinite(other)
                & (d > 0)
                & (d < self.disparities)
                & (np.abs(disparity + other) <= 1)
                & (depth >= self.config.min_depth_m)
                & (depth <= self.config.max_depth_m)
                & (texture >= 8)
            )
            output.append(np.where(valid, depth, np.nan))
        return output

    def sample(self, depths, raw_uv, eye):
        uv = self.calibration.rectified_pixel(raw_uv, eye, self.size[0])
        x, y = np.rint(uv).astype(int)
        if not (3 <= x < self.size[0] - 3 and 3 <= y < self.size[1] - 3):
            return {"valid": False, "reason": "point outside stereo overlap"}
        patch = depths[eye][y - 2 : y + 3, x - 2 : x + 3]
        finite = patch[np.isfinite(patch)]
        if len(finite) < 15:
            return {"valid": False, "reason": "insufficient consistent stereo matches"}
        z = float(np.median(finite))
        spread = float(np.percentile(finite, 90) - np.percentile(finite, 10))
        uncertainty = z * z / (self.K[0, 0] * self.calibration.baseline_m)
        if spread > self.config.max_surface_spread_m or uncertainty > self.config.max_depth_uncertainty_m:
            return {"valid": False, "reason": "surface depth is too dispersed or imprecise"}
        point = np.array(
            [(uv[0] - self.K[0, 2]) * z / self.K[0, 0], (uv[1] - self.K[1, 2]) * z / self.K[1, 1], z]
        )
        if eye == 1:
            point[0] += self.calibration.baseline_m
        result = {
            "valid": True,
            "depth_m": z,
            "rect_left_point_m": point.tolist(),
            "surface_spread_m": spread,
            "one_pixel_depth_error_m": uncertainty,
            "valid_fraction": len(finite) / patch.size,
        }
        if self.calibration.parent_frame == "calibration_world":
            T = self.calibration.parent_T_rect_left
            result["world_point_m"] = (T[:3, :3] @ point + T[:3, 3]).tolist()
        return result


class DepthScene:
    """One immutable capture: model pixels and depth always come from the same pair."""

    def __init__(self, provider, pairs, mapping, errors):
        self.provider, self.pairs, self.mapping, self.errors = provider, pairs, mapping, errors
        self.depths = {}
        receipts = [t for pair in pairs.values() for t in pair.get("metadata", {}).get("received_monotonic_s", [])]
        self.captured_at = min(receipts, default=time.monotonic())

    def sample(self, view, uv):
        if view not in self.pairs:
            return {"valid": False, "reason": self.errors.get(view, "stereo capture unavailable")}
        try:
            raw_uv = policy_to_raw(uv, self.mapping[view])
            matcher = self.provider.matchers[view]
            if view not in self.depths:
                self.depths[view] = self.provider.compute_depth(view, self.pairs[view]["images"])
            result = matcher.sample(self.depths[view], raw_uv, self.provider.routing[view]["eye"])
            return {
                **result,
                "capture": self.pairs[view]["metadata"],
                "policy_uv": list(uv),
                "raw_uv": raw_uv.tolist(),
                "calibration_digest": self.provider.bundle.digest,
            }
        except (ValueError, RuntimeError, cv2.error) as exc:
            return {"valid": False, "reason": str(exc)}

    def publish_evidence(self, record, frames):
        preview = getattr(self.provider, "preview", None)
        if preview is not None:
            try:
                preview.publish_measurement(record, frames, self.captured_at)
            except Exception:
                logging.getLogger(__name__).exception("Unable to display depth measurements")

    @property
    def metadata(self):
        return {
            "calibration_digest": self.provider.bundle.digest,
            "extrinsic_frame": self.provider.bundle.extrinsic_frame,
            "captures": {view: pair["metadata"] for view, pair in self.pairs.items()},
            "pixel_mapping": self.mapping,
            "errors": self.errors,
            "depth_method": getattr(getattr(self.provider, "config", None), "matcher", "sgbm"),
            "backend_info": getattr(getattr(self.provider, "disparity_backend", None), "info", {}),
            "capture_transport": getattr(getattr(self.provider, "source", None), "info", {}),
        }


class CalibratedDepth:
    def __init__(self, config: DepthConfig):
        # OpenCV otherwise creates a machine-sized pool in the control process.
        # Rectification/filtering must leave CPU capacity for feedback and validation.
        cv2.setNumThreads(1)
        self.config = config
        self.bundle = CalibrationBundle(config.export_dir, config.extrinsic_frame)
        self.bundle.validate_audit(config.validation_path)
        profile = json.loads(Path(config.camera_profile).expanduser().read_text())
        self.routing = {}
        for item in profile["cameras"]:
            view = "agentview" if item["role"] == "head" else "wrist_" + item["role"]
            if view not in self.bundle.cameras:
                continue
            if view in self.routing:
                raise ValueError("Duplicate camera role in camera profile")
            eye = item.get("eye", "left")
            if eye not in ("left", "right") or type(item.get("rotate_180", False)) is not bool:
                raise ValueError("Invalid physical eye or image rotation in camera profile")
            key = "head" if view == "agentview" else view
            source = self.bundle.manifest["cameras"][key]["name"]
            if source != "clawbot_cam_" + item["role"]:
                raise ValueError("Calibration camera identity does not match the camera profile")
            if item["role"] in ("left", "right"):
                candidates = list(
                    (self.bundle.root / "intrinsics").glob(f"*_{item['serial']}_{item['role']}.yaml")
                )
                if len(candidates) != 1:
                    raise ValueError("Wrist camera serial does not match an exported stereo calibration")
                storage = cv2.FileStorage(str(candidates[0]), cv2.FILE_STORAGE_READ)
                try:
                    for i, eye_name in enumerate(("left", "right")):
                        K = storage.getNode("K_" + eye_name).mat()
                        D = storage.getNode("D_" + eye_name).mat()
                        expected = self.bundle.cameras[view]
                        if K is None or D is None or not np.allclose(K, expected.K[i]):
                            raise ValueError("Wrist stereo calibration disagrees with session intrinsics")
                        D = D.reshape(-1)
                        if (
                            D.size < expected.D[i].size
                            or not np.allclose(D[: expected.D[i].size], expected.D[i])
                            or not np.allclose(D[expected.D[i].size :], 0)
                        ):
                            raise ValueError("Wrist distortion coefficients disagree with the session")
                finally:
                    storage.release()
            self.routing[view] = {
                "eye": 0 if eye == "left" else 1,
                "rotate_180": item.get("rotate_180", False),
                "source": source,
                "expected_serial": item["serial"],
                "sensor_size_wh": list(self.bundle.cameras[view].size),
            }
        if set(self.routing) != set(self.bundle.cameras):
            raise ValueError("Depth requires a profile for all three calibrated cameras")
        self.disparity_backend = None
        if config.matcher == "foundation_stereo":
            from core.linker.foundation_depth import FoundationDisparity

            self.disparity_backend = FoundationDisparity(config)
        self.matchers = {
            view: StereoMatcher(cal, config, self.disparity_backend)
            for view, cal in self.bundle.cameras.items()
        }
        self.source = None
        self.inference_gate = DepthInferenceGate()
        self.preview = None

    def compute_depth(self, view, images):
        """Control measurements have priority over queued preview work."""
        with self.inference_gate.use():
            return self.matchers[view].compute(images)

    def start_preview(self, is_active):
        if self.config.preview_enabled and self.source is not None and self.preview is None:
            self.preview = DepthPreview(self, is_active)
            self.preview.start()

    def preview_snapshot(self):
        return self.preview.snapshot() if self.preview is not None else None

    def prepare(self):
        """Load the optional model before connecting robot hardware or homing."""
        if self.disparity_backend is not None:
            self.disparity_backend.start()

    def connect(self):
        from core.linker.stereo_source import StereoSource

        self.source = StereoSource(self.config, self.routing)
        self.source.connect()

    def close(self):
        try:
            if self.preview is not None:
                self.preview.close()
                self.preview = None
            if self.source is not None:
                self.source.close()
                self.source = None
        finally:
            if self.disparity_backend is not None:
                self.disparity_backend.close()

    def capture(self, resolution, sizes, *, views=None):
        if views is not None:
            views = tuple(views)
            missing = [view for view in views if view not in self.routing]
            if missing:
                raise ValueError(f"unknown stereo views: {missing}")
        if self.source:
            pairs, errors = (
                self.source.capture(views) if views is not None else self.source.capture()
            )
        else:
            selected = views if views is not None else tuple(self.routing)
            pairs, errors = {}, {view: "stereo source disconnected" for view in selected}
        images, mapping = {}, {}
        for view, pair in list(pairs.items()):
            if any(image.shape[:2] != self.bundle.cameras[view].size[::-1] for image in pair["images"]):
                errors[view] = "source image dimensions differ from calibrated sensor dimensions"
                del pairs[view]
                continue
            route = self.routing[view]
            images[view], mapping[view] = policy_image(
                pair["images"][route["eye"]],
                rotate_180=route["rotate_180"],
                size_wh=sizes.get(view),
                resolution=resolution,
            )
        return images, DepthScene(self, pairs, mapping, errors)
