#!/usr/bin/env python3
"""Preview merged view policy and controller direction blocks without connecting devices."""

# ruff: noqa: E402 -- runnable directly from the checkout without installation
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from core.config import load_yaml, resolve_vlm_config
from core.linker.grasp_recovery import resolve_visual_grasp_config
from core.piper.config import arm_config
from core.prompting.prompt_loader import load_prompt_dir
from core.view_guidance import (
    prepare_controller_prompt,
    resolve_view_guidance,
    validate_motion_conventions,
)


def preview(path: str | Path, prompts_dir: str | Path = ROOT / "prompts") -> dict:
    cfg = load_yaml(path)
    cfg["vlm"] = resolve_vlm_config(cfg)
    policy = resolve_view_guidance(cfg)
    visual_grasp = resolve_visual_grasp_config(cfg, mode="B")
    prompts = load_prompt_dir(prompts_dir)
    result = {
        "view_guidance": policy.metadata() if policy else None,
        "visual_grasp_recovery": vars(visual_grasp) if visual_grasp else None,
        "cameras": (cfg.get("linker") or {}).get("cameras"),
        "arms": {},
    }
    for side in ("left", "right"):
        per_arm = arm_config(cfg, side)
        if resolve_visual_grasp_config(per_arm, mode="B") != visual_grasp:
            raise ValueError("Unified visual grasp recovery settings must agree across both arms")
        primitive_path = Path(cfg.get("primitives_config", "configs/primitives_linker.yaml"))
        if not primitive_path.is_absolute():
            primitive_path = ROOT / primitive_path
        validate_motion_conventions(per_arm, load_yaml(primitive_path))
        rendered = {}
        for key, template in prompts.items():
            if key.startswith("controller") and isinstance(template, str):
                text = prepare_controller_prompt(per_arm, template)
                start = text.index("DIRECTION")
                end = min(
                    (
                        text.index(marker, start)
                        for marker in ("COORDINATION:", "ATTENTION:")
                        if marker in text[start:]
                    ),
                    default=len(text),
                )
                rendered[key] = text[start:end].strip()
        result["arms"][side] = {"motion_frame": per_arm.get("motion_frame", "base"), "directions": rendered}
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot-config", required=True)
    parser.add_argument("--prompts-dir", default=ROOT / "prompts")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    rendered = json.dumps(preview(args.robot_config, args.prompts_dir), indent=2, ensure_ascii=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)


if __name__ == "__main__":
    main()
