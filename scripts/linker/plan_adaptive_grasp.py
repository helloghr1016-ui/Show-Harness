#!/usr/bin/env python3
"""Run the LinkerGrasp skill's planning half on a saved RGB-D snapshot; no hardware."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from plugins.adaptive_grasp.backend import LinkerGraspPlanner


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--point", nargs=2, type=int, required=True, metavar=("U", "V"))
    parser.add_argument("--rect", nargs=4, type=int, required=True, metavar=("X", "Y", "W", "H"))
    parser.add_argument("--python", required=True, help="Python in the LinkerGrasp model environment")
    parser.add_argument("--repo", type=Path, default=ROOT.parent / "LinkerGrasp")
    parser.add_argument("--timeout-s", type=float, default=180)
    args = parser.parse_args()
    planner = LinkerGraspPlanner(
        repo_path=args.repo, python_executable=args.python, timeout_s=args.timeout_s,
        calib_dir=args.input_dir / "calibration", anchor_camera="head",
    )
    planner.plan(args.input_dir, args.output_dir, tuple(args.point), tuple(args.rect))
    print(args.output_dir / "hand_grasp_plan.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
