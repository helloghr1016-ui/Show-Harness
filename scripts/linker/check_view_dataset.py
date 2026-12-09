#!/usr/bin/env python3
"""Audit saved observations for calibration readiness without devices or model calls."""

# ruff: noqa: E402 -- runnable directly from the checkout without installation
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from core.linker.view_geometry import CameraCalibration, pose_matrix


def audit_rollout(path: Path) -> dict:
    counts = Counter()
    actions = {side: Counter() for side in ("left", "right")}
    steps = 0
    with path.open() as stream:
        for line in stream:
            record = json.loads(line)
            steps += 1
            for side in actions:
                arm = record.get(side) or {}
                actions[side][arm.get("act", "missing")] += 1
                for key in ("observed_pose", "pre_pose", "post_pose"):
                    try:
                        pose_matrix(arm.get(key))
                    except (ValueError, TypeError):
                        counts[f"{side}.{key}.missing_or_invalid"] += 1
            for camera in ("agentview", "wrist_left", "wrist_right"):
                meta = (record.get("image_metadata") or {}).get(camera, {})
                if not meta.get("capture_time_known") or meta.get("capture_timestamp") is None:
                    counts[f"{camera}.capture_time_unknown"] += 1
            if not record.get("request_media"):
                counts["request_media_missing"] += 1
    return {
        "steps": steps,
        "issues": dict(counts),
        "actions": {s: dict(v) for s, v in actions.items()},
        "ready_for_hand_eye_calibration": False,
        "note": "Pose/image fields alone do not supply calibration target correspondences, depth or synchronization.",
    }


def evaluate(calibrations: dict, samples: list[dict], tolerance_px: float) -> dict:
    """Evaluate explicit held-out stationary-target correspondences in SENSOR pixels."""
    import numpy as np

    if not np.isfinite(tolerance_px) or tolerance_px <= 0:
        raise ValueError("tolerance-px must be positive and finite")
    models = {key: CameraCalibration.from_dict(value) for key, value in calibrations.items()}
    results = []
    for index, sample in enumerate(samples):
        try:
            model = models[sample["camera"]]
            if sample.get("target_stationary") is not True or sample.get("pixel_frame") != "sensor":
                raise ValueError("samples require a stationary target and original sensor pixel coordinates")
            observed = np.asarray([sample["before_uv"], sample["after_uv"]], dtype=float)
            if observed.shape != (2, 2) or not np.all(np.isfinite(observed)):
                raise ValueError("before_uv and after_uv must be finite pixel pairs")
            before = model.project(sample["point_world_m"], sample["before_pose"])
            after = model.project(sample["point_world_m"], sample["after_pose"])
            errors = np.linalg.norm(np.array([before, after]) - observed, axis=1)
            results.append(
                {
                    "index": index,
                    "camera": sample["camera"],
                    "version": model.version,
                    "predicted_delta_px": (after - before).tolist(),
                    "observed_delta_px": (observed[1] - observed[0]).tolist(),
                    "max_projection_error_px": float(max(errors)),
                    "pass": bool(max(errors) <= tolerance_px),
                }
            )
        except (KeyError, TypeError, ValueError) as exc:
            results.append({"index": index, "pass": False, "error": str(exc)})
    return {
        "samples": results,
        "all_supplied_samples_pass": bool(results) and all(r["pass"] for r in results),
        "tolerance_px": tolerance_px,
        "deployment_validated": False,
        "note": "This checks supplied samples only; coverage, synchronization and target localization remain separate.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    audit = commands.add_parser("audit")
    audit.add_argument("steps", type=Path)
    evaluate_parser = commands.add_parser("evaluate")
    evaluate_parser.add_argument("calibrations", type=Path)
    evaluate_parser.add_argument("samples", type=Path)
    evaluate_parser.add_argument("--tolerance-px", required=True, type=float)
    args = parser.parse_args()
    if args.command == "audit":
        report = audit_rollout(args.steps)
    else:
        report = evaluate(
            json.loads(args.calibrations.read_text()), json.loads(args.samples.read_text()), args.tolerance_px
        )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
