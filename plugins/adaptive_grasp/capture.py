"""Export aligned metric RGB-D from the harness's existing stereo capture."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from core.linker.view_geometry import transform_matrix

CAMERA_FRAME = "show_harness_head_rectified_left"


def _view_age_s(scene, view):
    """Age of one view's own stereo pair, or None when the scene cannot report it.

    ``DepthScene.captured_at`` is the oldest receipt across every camera, so a
    slow wrist stream can make a fresh front pair look stale. Grasp capture only
    consumes the front pair, so measure that pair by itself.
    """
    try:
        receipts = scene.pairs[view]["metadata"]["received_monotonic_s"]
        return time.monotonic() - min(receipts)
    except (KeyError, TypeError, ValueError):
        return None


def _require_fresh_front(scene, message):
    age = _view_age_s(scene, "agentview")
    if age is None:
        # Mock/legacy scenes may not expose per-pair receipts; keep the scene-wide
        # timestamp as the conservative fallback.
        age = time.monotonic() - scene.captured_at
    if not 0 <= age <= scene.provider.config.max_age_s:
        raise ValueError(message)
    return age


def _rectified_front(obs):
    scene = obs.get("depth_scene")
    if scene is None or "agentview" not in scene.pairs:
        reason = getattr(scene, "errors", {}).get("agentview") if scene is not None else None
        detail = f": {reason}" if reason else ""
        raise ValueError(
            "ADAPTIVE_GRASP requires a current calibrated front stereo capture" + detail
        )
    _require_fresh_front(scene, "Grasp capture is stale; acquire a fresh observation")
    matcher = scene.provider.matchers["agentview"]
    if matcher.calibration.parent_frame != "calibration_world":
        raise ValueError("Grasp capture requires the fixed head camera")
    rgb = cv2.remap(scene.pairs["agentview"]["images"][0], *matcher.maps[0], cv2.INTER_LINEAR)
    return scene, matcher, rgb


def verify_current_image(obs, reference, rect):
    """Fast final check after VLM latency, with no additional model/depth inference."""
    scene, _matcher, rgb = _rectified_front(obs)
    if rgb.shape != reference.rgb.shape or scene.provider.bundle.digest != reference.metadata["calibration_digest"]:
        raise ValueError("Grasp image geometry changed before execution")
    x, y, w, h = rect
    difference = np.max(cv2.absdiff(rgb, reference.rgb), axis=2)
    local = difference[max(0, y - 5):y + h + 5, max(0, x - 5):x + w + 5]
    changed_fraction = float(np.mean(local > 20))
    if changed_fraction > 0.05 or float(np.mean(local)) > 8:
        raise ValueError("Target image changed while grounding; discard this plan")
    age = _view_age_s(scene, "agentview")
    if age is None:
        age = time.monotonic() - scene.captured_at
    if not 0 <= age <= scene.provider.config.max_age_s:
        raise ValueError("Final grasp image is stale")
    return {"capture_age_s": age, "changed_fraction": changed_fraction,
            "source": scene.pairs["agentview"]["metadata"]}


@dataclass
class GraspCapture:
    rgb: np.ndarray
    depth_m: np.ndarray
    intrinsic: np.ndarray
    world_T_camera: np.ndarray
    metadata: dict
    baseline_m: float
    max_surface_spread_m: float
    max_depth_uncertainty_m: float

    @classmethod
    def from_observation(cls, obs, runtime_T_calibration):
        scene, matcher, rgb = _rectified_front(obs)
        provider = scene.provider
        cal = matcher.calibration
        # Always use physical left, irrespective of policy display eye/rotation/padding.
        images = scene.pairs["agentview"]["images"]
        depths = scene.depths.get("agentview")
        if depths is None:
            depths = provider.compute_depth("agentview", images)
            scene.depths["agentview"] = depths
        depth = np.asarray(depths[0], dtype=float)
        if rgb.ndim != 3 or rgb.shape[2] != 3 or depth.shape != rgb.shape[:2]:
            raise ValueError("Grasp RGB and depth must share a rectified pixel grid")
        world_T_camera = transform_matrix(runtime_T_calibration) @ transform_matrix(cal.parent_T_rect_left)
        metadata = {
            "anchor_frame": CAMERA_FRAME,
            "rectified": True,
            # The generated calibration already names the rectified capture frame.
            "T_anchor_capture": np.eye(4).tolist(),
            "calibration_digest": provider.bundle.digest,
            "T_runtime_world_calibration_world": np.asarray(runtime_T_calibration).tolist(),
            "source": scene.pairs["agentview"]["metadata"],
            "depth_unit": "mm",
        }
        return cls(
            rgb, depth.copy(), np.array(matcher.K, copy=True), world_T_camera, metadata,
            cal.baseline_m, provider.config.max_surface_spread_m,
            provider.config.max_depth_uncertainty_m,
        )

    def cropped_square(self, left: int, top: int, edge: int) -> "GraspCapture":
        """Return a square sub-view whose principal point is shifted with the crop.

        The camera frame, depth scale and calibration are unchanged; only ``cx``/``cy``
        move by the crop offset. This is exactly what HUG's own center crop does to its
        intrinsics, so a shifted square remains a valid HUG input window.
        """
        height, width = self.depth_m.shape
        left, top, edge = int(left), int(top), int(edge)
        if edge <= 0 or left < 0 or top < 0 or left + edge > width or top + edge > height:
            raise ValueError("crop window must be a positive square inside the capture")
        intrinsic = np.array(self.intrinsic, copy=True)
        if intrinsic.shape == (3, 3):
            intrinsic[0, 2] -= left
            intrinsic[1, 2] -= top
        elif intrinsic.shape == (4,):
            intrinsic[2] -= left
            intrinsic[3] -= top
        else:
            raise ValueError("capture intrinsics must be a 3x3 matrix or [fx, fy, cx, cy]")
        return GraspCapture(
            rgb=self.rgb[top:top + edge, left:left + edge].copy(),
            depth_m=self.depth_m[top:top + edge, left:left + edge].copy(),
            intrinsic=intrinsic,
            world_T_camera=np.array(self.world_T_camera, copy=True),
            metadata=dict(self.metadata),
            baseline_m=self.baseline_m,
            max_surface_spread_m=self.max_surface_spread_m,
            max_depth_uncertainty_m=self.max_depth_uncertainty_m,
        )

    def save(self, directory: Path):
        directory.mkdir(parents=True, exist_ok=False)
        valid = np.isfinite(self.depth_m) & (self.depth_m > 0) & (self.depth_m < 65.535)
        mm = np.rint(np.where(valid, self.depth_m, 0) * 1000).astype(np.uint16)
        for name, pixels in (("rgb.png", cv2.cvtColor(self.rgb, cv2.COLOR_RGB2BGR)), ("depth.png", mm)):
            if not cv2.imwrite(str(directory / name), pixels):
                raise OSError(f"Could not save grasp capture {name}")
        np.savetxt(directory / "intrinsics.txt", self.intrinsic)
        (directory / "capture_metadata.json").write_text(json.dumps(self.metadata, indent=2) + "\n")
        calibration = directory / "calibration"
        calibration.mkdir()
        np.savez(calibration / "full_calibration_result.npz", T_world_headcam=self.world_T_camera)

    def target_point(self, pixel):
        x, y = pixel
        h, w = self.depth_m.shape
        if not 2 <= x < w - 2 or not 2 <= y < h - 2:
            raise ValueError("Target is outside the usable depth image")
        patch = self.depth_m[y - 2:y + 3, x - 2:x + 3]
        values = patch[np.isfinite(patch) & (patch > 0)]
        if values.size < 15 or np.ptp(np.percentile(values, [10, 90])) > self.max_surface_spread_m:
            raise ValueError("Target has insufficient consistent stereo depth")
        z = float(np.median(values))
        K = self.intrinsic
        uncertainty = z * z / (K[0, 0] * self.baseline_m)
        if not np.isfinite(uncertainty) or uncertainty > self.max_depth_uncertainty_m:
            raise ValueError("Target stereo depth uncertainty exceeds the calibrated limit")
        point = np.array([(x - K[0, 2]) * z / K[0, 0], (y - K[1, 2]) * z / K[1, 1], z])
        return self.world_T_camera[:3, :3] @ point + self.world_T_camera[:3, 3]


def ground_target(client, capture: GraspCapture, subgoal):
    """Ground a single named object in the exact RGB grid consumed by HUG."""
    coordinates = lambda count: {
        "type": "array", "items": {"type": "number", "minimum": 0, "maximum": 1},
        "minItems": count, "maxItems": count,
    }
    schema = {
        "type": "object",
        "properties": {
            "visible": {"type": "boolean"}, "point_uv": coordinates(2),
            "bbox_xyxy": coordinates(4), "reason": {"type": "string"},
        },
        "required": ["visible", "point_uv", "bbox_xyxy", "reason"],
        "additionalProperties": False,
    }
    prompt = (
        "Locate exactly the stage target in this rectified front RGB image for grasp planning. "
        "Return visible=false if occluded, ambiguous, outside the image, or inseparable from another object. "
        "Provide a tight bounding box bbox_xyxy=[left,top,right,bottom] around the whole selected object "
        "and point_uv=[x,y] on its visible graspable surface, away from edges. Coordinates are normalized "
        "by image width-1 and height-1. Do not include fingers, background or another object. "
        "Never guess hidden geometry. Return JSON only. Stage: " + json.dumps(subgoal.to_prompt_dict())
    )
    response = client.complete_json(
        prompt, capture.rgb, schema=schema, temperature=0.0, max_tokens=512,
        chat_template_kwargs={}, debug=False,
    )
    value = (response.payload or {}).get("json")
    if not isinstance(value, dict) or value.get("visible") is not True:
        raise ValueError("Grasp target is not unambiguously visible")
    arrays = []
    for key, length in (("point_uv", 2), ("bbox_xyxy", 4)):
        raw = value.get(key)
        if (not isinstance(raw, list) or len(raw) != length
                or any(type(v) not in (int, float) for v in raw)):
            raise ValueError(f"Invalid grasp grounding {key}")
        array = np.asarray(raw, float)
        if not np.isfinite(array).all() or np.any(array < 0) or np.any(array > 1):
            raise ValueError(f"Invalid grasp grounding {key}")
        arrays.append(array)
    uv, box = arrays
    if not (box[0] < uv[0] < box[2] and box[1] < uv[1] < box[3]):
        raise ValueError("Grasp point must be strictly inside its object box")
    h, w = capture.rgb.shape[:2]
    point = tuple(np.rint(uv * [w - 1, h - 1]).astype(int).tolist())
    x0, y0, x1, y1 = np.rint(box * [w - 1, h - 1, w - 1, h - 1]).astype(int)
    rect = int(x0), int(y0), int(x1 - x0 + 1), int(y1 - y0 + 1)
    if min(rect[2:]) < 4:
        raise ValueError("Grasp object box is too small")
    return point, rect, {**value, "raw_text": response.raw_text, "prompt": prompt}
