#!/usr/bin/env python3
"""Compare offline stereo on archived board images; no ROS or model API calls."""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from core.config import load_yaml
from core.linker.camera_calibration import load_observation_bundle
from core.linker.stereo_depth import CalibratedDepth, DepthConfig


def error_summary(values):
    values = np.asarray(values, float)
    return {
        "valid_points": len(values),
        "median_abs_error_mm": float(np.median(np.abs(values)) * 1000) if values.size else None,
        "p90_abs_error_mm": float(np.percentile(np.abs(values), 90) * 1000) if values.size else None,
        "median_bias_mm": float(np.median(values) * 1000) if values.size else None,
    }


def archived_pair_skew_s(data):
    headers = data.get("metadata", {}).get("image_headers", {})
    try:
        stamps = [
            int(headers[eye]["sec"]) * 1_000_000_000 + int(headers[eye]["nanosec"])
            for eye in ("left", "right")
        ]
    except (KeyError, TypeError, ValueError):
        return None
    return abs(stamps[0] - stamps[1]) / 1e9 if min(stamps) > 0 else None


def compare(config, session, per_camera):
    providers = {
        name: CalibratedDepth(replace(config, matcher=name)) for name in ("sgbm", "foundation_stereo")
    }
    records = []
    selection = {}
    totals = {backend: {view: [[], []] for view in providers[backend].matchers} for backend in providers}
    try:
        start = time.monotonic()
        providers["foundation_stereo"].prepare()
        startup_s = time.monotonic() - start
        for view, cal in providers["foundation_stereo"].bundle.cameras.items():
            camera = "head" if view == "agentview" else view
            candidates = sorted((session / "frames" / camera).glob("*/frame.npz"))
            candidates = [p for p in candidates if (p.parent / "right.png").is_file()]
            eligible = []
            for path in candidates:
                data = load_observation_bundle(path)
                skew = archived_pair_skew_s(data)
                if (
                    data["metadata"]["accepted"]
                    and data["corners"] is not None
                    and skew is not None
                    and skew <= config.max_pair_skew_s
                ):
                    eligible.append((path, data, skew))
            selection[view] = {
                "archived_pairs": len(candidates),
                "eligible_pairs": len(eligible),
                "max_pair_skew_s": config.max_pair_skew_s,
            }
            if not eligible:
                raise ValueError(f"{camera}: no accepted stereo pairs within the runtime timestamp tolerance")
            indices = np.linspace(0, len(eligible) - 1, min(per_camera, len(eligible)), dtype=int)
            for index in indices:
                path, data, skew = eligible[index]
                uv, obj = (np.asarray(x, float) for x in data["corners"])
                pose = data["pose"]
                predicted = cv2.projectPoints(
                    obj, cv2.Rodrigues(pose[:3, :3])[0], pose[:3, 3], cal.K[0], cal.D[0]
                )[0].reshape(-1, 2)
                rms = float(np.sqrt(np.mean(np.sum((predicted - uv.reshape(-1, 2)) ** 2, axis=1))))
                if rms > 2:
                    raise ValueError(
                        f"{camera}/{path.parent.name}: archived pose is not a reliable raw-left PnP reference ({rms} px)"
                    )
                raw_points = obj @ pose[:3, :3].T + pose[:3, 3]
                rect_points = raw_points @ cal.R[0].T
                right_rect = rect_points.copy()
                right_rect[:, 0] -= cal.baseline_m
                right_raw = right_rect @ cal.R[1]
                uv_right = cv2.projectPoints(right_raw, np.zeros(3), np.zeros(3), cal.K[1], cal.D[1])[
                    0
                ].reshape(-1, 2)
                images = [
                    cv2.cvtColor(cv2.imread(str(path.parent / (eye + ".png"))), cv2.COLOR_BGR2RGB)
                    for eye in ("left", "right")
                ]
                measurements = {}
                record = {
                    "camera": view,
                    "frame_id": path.parent.name,
                    "corners": len(obj),
                    "pnp_rms_px": rms,
                    "reference_z_range_m": [float(rect_points[:, 2].min()), float(rect_points[:, 2].max())],
                    "capture_headers": data["metadata"].get("image_headers", {}),
                    "pair_skew_s": skew,
                    "backends": {},
                }
                for backend, provider in providers.items():
                    matcher = provider.matchers[view]
                    start = time.monotonic()
                    depths = matcher.compute(images)
                    elapsed = time.monotonic() - start
                    measured = [[], []]
                    errors = [[], []]
                    for eye, pixels in enumerate((uv.reshape(-1, 2), uv_right)):
                        for pixel, expected in zip(pixels, rect_points[:, 2]):
                            result = matcher.sample(depths, pixel, eye)
                            z = result["depth_m"] if result["valid"] else float("nan")
                            measured[eye].append(z)
                            if result["valid"]:
                                errors[eye].append(z - expected)
                        totals[backend][view][eye].extend(errors[eye])
                    measurements[backend] = np.array(measured)
                    record["backends"][backend] = {
                        "elapsed_s": elapsed,
                        "left": error_summary(errors[0]),
                        "right": error_summary(errors[1]),
                        "valid_fraction": [float(np.isfinite(d).mean()) for d in depths],
                    }
                # Also compare only points accepted by BOTH algorithms, avoiding coverage bias.
                record["common_points"] = {}
                for eye, name in enumerate(("left", "right")):
                    mask = np.isfinite(measurements["sgbm"][eye]) & np.isfinite(
                        measurements["foundation_stereo"][eye]
                    )
                    record["common_points"][name] = {
                        backend: error_summary(measured[eye, mask] - rect_points[mask, 2])
                        for backend, measured in measurements.items()
                    }
                records.append(record)
                print(json.dumps(record, allow_nan=False), flush=True)
        return {
            "schema_version": 1,
            "calibration_digest": providers["foundation_stereo"].bundle.digest,
            "compute_width": config.compute_width,
            "model_startup_s": startup_s,
            "backend_info": providers["foundation_stereo"].disparity_backend.info,
            "selection": selection,
            "scope": "archived calibration board samples within runtime pair-skew tolerance compared with raw-left PnP; not independent ground truth or durian grasp accuracy",
            "summary": {
                backend: {
                    view: {eye: error_summary(values[i]) for i, eye in enumerate(("left", "right"))}
                    for view, values in cameras.items()
                }
                for backend, cameras in totals.items()
            },
            "frames": records,
        }
    finally:
        for provider in providers.values():
            provider.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot-config", type=Path, required=True)
    parser.add_argument("--session", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--frames-per-camera", type=int, default=3)
    args = parser.parse_args()
    if args.frames_per_camera < 1:
        parser.error("--frames-per-camera must be positive")
    config = DepthConfig.from_dict(load_yaml(args.robot_config)["calibrated_depth"])
    result = compare(config, args.session, args.frames_per_camera)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    print(json.dumps(result["summary"], allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
