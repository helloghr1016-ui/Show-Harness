"""Planning worker for LinkerGrasp's mirrored-scene O6 left-hand pipeline.

Run with LinkerGrasp's Python and PYTHONPATH. No ROS, CAN or arm SDK imports.
The upstream offline intermediates remain untouched; only this explicit export
produces the side-tagged Harness contract, with no arm motion or hardware commands.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil

import numpy as np


LEFT_PLAN_SCHEMA = "show-harness/o6-left-grasp-plan/v1"


def prepare(source: Path, cloud: Path, output: Path, point: tuple[int, int]):
    from dexHandRetarget.pipelines.hug.left_grasp import prepare_scene

    # prepare_scene expects the selected cloud beside the frozen capture. Stage
    # copies in a new directory, keeping the original capture/calibration intact.
    output.mkdir(parents=True, exist_ok=False)
    staged = output / "source"
    staged.mkdir()
    for name in ("rgb.png", "depth.png", "intrinsics.txt", "capture_metadata.json"):
        shutil.copy2(source / name, staged / name)
    shutil.copy2(cloud, staged / "object_pointcloud.npz")
    virtual, pixel, report = prepare_scene(staged, output / "experiment", point)
    (output / "preparation.json").write_text(json.dumps(report, indent=2) + "\n")
    return virtual, pixel


def export_plan(candidate: Path, source: Path, output: Path) -> dict:
    """Export genuine left retargeting in the original capture's anchor frame."""
    from dexHandRetarget.planning.hand_grasp_plan import checked_transform
    from dexHandRetarget.retargeting import get_hand

    metadata = json.loads((source / "capture_metadata.json").read_text())
    frame = metadata.get("anchor_frame")
    if not isinstance(frame, str) or not frame.strip() or "virtual" in frame.lower():
        raise ValueError("Left export requires the original physical capture frame")
    if metadata.get("rectified") and "T_anchor_capture" not in metadata:
        raise ValueError("Rectified left export requires T_anchor_capture")
    anchor_capture = checked_transform(metadata.get("T_anchor_capture", np.eye(4)), "T_anchor_capture")
    hand = get_hand("o6")
    with np.load(candidate / "retarget_joints.npz", allow_pickle=False) as data:
        if (data["schema"].item() != "linkergrasp/offline-left-retarget/v1"
                or data["robot"].item() != "o6" or data["hand_side"].item() != "left"
                or data["method"].item() != "dexpilot" or data["offline_only"].item() is not True
                or data["arm_motion_planned"].item() is not False):
            raise ValueError("Left export requires an offline O6 left DexPilot result")
        names = data["joint_names"].tolist()
        q = np.asarray(data["qpos_rad"], dtype=float)
        if (not isinstance(names, list) or len(names) != 11 or len(set(names)) != 11
                or set(names) != set(hand.joint_names_for("left"))
                or any(not name.startswith("lh_") for name in names)
                or q.shape != (11,) or not np.isfinite(q).all()):
            raise ValueError("Left export joint names/values do not match the left O6 model")
        pose = checked_transform(data["T_capture_hand"], "T_capture_left_hand")
    with np.load(candidate / "left_geometry.npz", allow_pickle=False) as geometry:
        if (geometry["schema"].item() != "linkergrasp/left-geometry/v1"
                or geometry["handedness"].item() != "left" or geometry["offline_only"].item() is not True):
            raise ValueError("Left export requires restored left-hand geometry")
    pose = checked_transform(anchor_capture @ pose, "T_anchor_left_palm")
    plan = {
        "schema": LEFT_PLAN_SCHEMA, "robot": "o6", "hand_side": "left",
        "planning_method": "mirrored_rgbd_hug_left_dexpilot", "retarget_backend": "dexpilot",
        "candidate_count": 1, "candidate_id": candidate.name,
        "camera_frame": frame, "palm_frame": "lh_hand_base_link",
        "length_unit": "m", "joint_unit": "rad",
        "transform_convention": "T_target_source maps column vectors",
        "T_camera_palm_grasp": pose.tolist(), "joint_names": names, "grasp_qpos_rad": q.tolist(),
        "arm_motion_planned": False, "hardware_commands_generated": False,
        "gradient_guidance": {"strength": 0, "reason": "upstream mirrored left-hand pipeline"},
        "source_retarget": str((candidate / "retarget_joints.npz").resolve()),
        "source_geometry": str((candidate / "left_geometry.npz").resolve()),
    }
    output.write_text(json.dumps(plan, indent=2, allow_nan=False) + "\n")
    return plan


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--pointcloud", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--plan-output", required=True, type=Path)
    parser.add_argument("--point", required=True, type=int, nargs=2)
    parser.add_argument("--sampling-steps", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    from dexHandRetarget.pipelines.hug.left_grasp import export_left_candidate
    from dexHandRetarget.runtime.invoke import invoke

    virtual, point = prepare(args.input, args.pointcloud, args.output, tuple(args.point))
    candidates = args.output / "virtual_right_candidates"
    arguments = [
        "--rgb", str(virtual / "rgb.png"), "--depth", str(virtual / "depth.png"),
        "--intrinsics", str(virtual / "intrinsics.txt"), "--pointcloud", str(virtual / "object_pointcloud.npz"),
        "--point", *map(str, point), "--candidates", "1", "--seed-start", str(args.seed),
        "--sampling-steps", str(args.sampling_steps), "--device", args.device,
        "--gradient-strength", "0", "--output", str(candidates),
    ]
    if args.checkpoint:
        arguments.extend(["--checkpoint", str(args.checkpoint)])
    code = invoke("dexHandRetarget.pipelines.hug.generate_candidates", arguments)
    if code:
        raise RuntimeError(f"Left HUG candidate generation failed: exit {code}")
    generated = list(candidates.glob("candidate_*/canonical_grasp.npz"))
    if len(generated) != 1:
        raise ValueError("Left planning requires exactly one generated HUG candidate")
    candidate = args.output / "left_candidates" / generated[0].parent.name
    export_left_candidate(generated[0], candidate, robot="o6", method="dexpilot")
    export_plan(candidate, args.input, args.plan_output)
    print(f"Left O6 plan exported: {args.plan_output}", flush=True)


if __name__ == "__main__":
    main()
