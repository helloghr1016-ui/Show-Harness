#!/usr/bin/env python3
"""Compare raw/rectified interpretations against archived corners; no hardware imports."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from core.linker.camera_calibration import CalibrationBundle, load_observation_bundle


def audit(root, session, max_rms_px=2.0):
    bundle = CalibrationBundle(root, "rectified_left")
    session = Path(session)
    errors = {mode: {view: [] for view in bundle.cameras} for mode in ("raw_left", "rectified_left")}
    for side in ("left", "right"):
        observations = load_observation_bundle(session / "inputs" / f"{side}.npz")
        if len(observations["T_base_ee_list"]) != len(observations["wrist_corners_list"]):
            raise ValueError("Pose and corner counts differ in calibration archive")
        result_path = (
            bundle.root
            / "extrinsics"
            / bundle.manifest["session_id"]
            / f"joint_calibration_result_{side}.npz"
        )
        with np.load(result_path, allow_pickle=False) as result:
            board = result["T_base_board"]
            wrist = result["T_ee_wristcam"]
            if not np.allclose(
                wrist, bundle.transforms[f"T_ee_wristcam_{side}"], atol=1e-10
            ) or not np.allclose(
                bundle.transforms[f"T_world_{side}base"] @ result["T_base_headcam"],
                bundle.transforms["T_world_headcam"],
                atol=1e-10,
            ):
                raise ValueError("Per-arm and full calibration results do not agree")
            samples = [
                (f"wrist_{side}", np.linalg.inv(wrist) @ np.linalg.inv(pose) @ board, corners)
                for pose, corners in zip(observations["T_base_ee_list"], observations["wrist_corners_list"])
            ]
            if side == "left":
                samples.extend(
                    ("agentview", np.linalg.inv(result["T_base_headcam"]) @ board, corners)
                    for corners in observations["head_corners"]
                )
        for view, transform, corners in samples:
            if corners is None:
                continue
            image_points, object_points = corners
            camera = bundle.cameras[view]
            for mode in errors:
                K, D, observed = camera.K[0], camera.D[0], image_points
                if mode == "rectified_left":
                    K, D = camera.P[0][:, :3], np.zeros(5)
                    observed = cv2.undistortPoints(
                        np.asarray(image_points, float).reshape(-1, 1, 2),
                        camera.K[0],
                        camera.D[0],
                        R=camera.R[0],
                        P=K,
                    ).reshape(-1, 2)
                predicted, _ = cv2.projectPoints(
                    np.asarray(object_points, float),
                    cv2.Rodrigues(transform[:3, :3])[0],
                    transform[:3, 3],
                    K,
                    D,
                )
                errors[mode][view].extend(
                    np.linalg.norm(predicted.reshape(-1, 2) - observed, axis=1).tolist()
                )
    metrics = {
        mode: {
            view: {
                "points": len(values),
                "rms_px": float(np.sqrt(np.mean(np.square(values)))),
                "max_px": float(max(values)),
            }
            for view, values in cameras.items()
        }
        for mode, cameras in errors.items()
    }
    winner = min(metrics, key=lambda mode: sum(v["rms_px"] for v in metrics[mode].values()))
    other = "raw_left" if winner == "rectified_left" else "rectified_left"
    passed = all(
        v["points"] >= 30 and v["rms_px"] < max_rms_px and v["rms_px"] * 2 < metrics[other][k]["rms_px"]
        for k, v in metrics[winner].items()
    )
    return {
        "schema_version": 1,
        "calibration_digest": bundle.digest,
        "extrinsic_frame": winner,
        "passed": passed,
        "max_rms_px": max_rms_px,
        "metrics": metrics,
        "scope": "archived calibration corners; does not validate object depth or runtime TCP alignment",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export")
    parser.add_argument("session")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.export, args.session)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result, ensure_ascii=False))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
