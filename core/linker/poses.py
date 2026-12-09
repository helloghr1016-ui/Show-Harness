"""BEGIN joint poses for the linker rig, read from the station's initial-pose files.

A linker station keeps one ``{side}_initial_pose.json`` per arm (written by
``linker-lerobot-initial-pose``). The BEGIN pose of a Show-Harness rollout is that
file's arm block. Files are validated with linker_lerobot's own ``validate_pose``
(the right side uses schema ``linker_right_initial_pose_v1``, the left
``linker_side_initial_pose_v1``). The files are only read here; to change the pose,
re-capture it with the linker tooling.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional


def side_pose_path(station_dir: str | Path, side: str) -> Path:
    return Path(station_dir) / f"{side}_initial_pose.json"


def load_begin_joints(
    station_dir: str | Path, side: str, joint_names: Optional[list[str]] = None
) -> list[float]:
    """The arm joints (rad) of ``{side}_initial_pose.json``, checked against ``joint_names``."""
    from linker_lerobot.scripts.right_initial_pose import validate_pose

    path = side_pose_path(station_dir, side)
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    try:
        validate_pose(data, side=side)
    except ValueError as exc:
        raise ValueError(f"{path.name}: {exc}") from exc
    names = list(data["arm"]["joint_names"])
    if joint_names is not None and names != list(joint_names):
        raise ValueError(f"{path.name}: joints {names} do not match the preset's {list(joint_names)}")
    return [float(v) for v in data["arm"]["positions"]]
