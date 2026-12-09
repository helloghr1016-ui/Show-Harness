"""Explicit camera guidance; reporting a view never changes the execution frame."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from plugins.ego import EgoPlugin
from plugins.wrist_frame import WristFramePlugin

PROFILE = "linker_front_base_v1"
REFERENCE_VIEWS = ("FRONT", "WRIST", "BOTH", "NONE")
PLANAR_MOVES = frozenset(("MV_FWD", "MV_BACK", "MV_LEFT", "MV_RIGHT"))
_DIRECTION = re.compile(r"^DIRECTION[^\n]*\n.*?(?=^(?:COORDINATION|ATTENTION):)", re.M | re.S)
_PROMPT = Path(__file__).resolve().parents[1] / "prompts/direction_linker_front_base.txt"


@dataclass(frozen=True)
class ViewGuidance:
    """Validated policy for the measured front-camera mounting, with uncalibrated wrists."""

    profile: str = PROFILE

    def apply(self, template: str) -> str:
        if len(_DIRECTION.findall(template)) != 1:
            raise ValueError("View guidance requires one DIRECTION block ending at COORDINATION or ATTENTION")
        # Single-arm rotation guidance used to be embedded inside DIRECTION.
        block = _PROMPT.read_text(encoding="utf-8").strip()
        if "{rotation}" in _DIRECTION.search(template).group():
            block += "\n{rotation}"
        return _DIRECTION.sub(lambda _: block + "\n\n", template, count=1)

    def metadata(self) -> dict[str, Any]:
        return {
            "profile": self.profile,
            "motion_frame": "base",
            "front": "planar_direction",
            "wrist_left": "contact_only",
            "wrist_right": "contact_only",
            "wrist_calibrated": False,
        }


def resolve_view_guidance(cfg: dict[str, Any]) -> ViewGuidance | None:
    """Validate the fully merged config before opening a hardware session."""
    if str(cfg.get("hardware", "")).lower() != "linker":
        return None
    settings = cfg.get("view_guidance") or {}
    expected = {"profile": PROFILE, "wrist_left": "contact_only", "wrist_right": "contact_only"}
    if not isinstance(settings, dict) or any(settings.get(k) != v for k, v in expected.items()):
        raise ValueError(f"Linker requires explicit view_guidance: {expected}; wrists are not calibrated")
    if str(cfg.get("motion_frame", "base")).lower() != "base":
        raise ValueError(
            "Linker view guidance requires motion_frame: base; wrist heading is not a camera frame"
        )
    plugins = cfg.get("plugins") or {}
    for name in ("view_select", "coords", "mcq", "action_chunk", "variable_step"):
        if plugins.get(name, False):
            raise ValueError(f"Linker {PROFILE} has not validated plugins.{name}; disable it")
    if str(cfg.get("action_ablation_mode", "off") or "off") != "off":
        raise ValueError("Linker view guidance cannot combine with action_ablation_mode")
    if not cfg.get("use_wrist_image", True):
        raise ValueError("Linker contact guidance requires use_wrist_image: true")
    if (cfg.get("vlm") or {}).get("execution_token_swap"):
        raise ValueError("Linker view guidance requires unswapped world action tokens")
    cameras = (cfg.get("linker") or {}).get("cameras") or {}
    names = [cameras.get(k) for k in ("front", "wrist_left", "wrist_right")]
    if any(not isinstance(n, str) or not n.strip() for n in names) or len(set(names)) != 3:
        raise ValueError(
            "Linker guidance requires three distinct named cameras: front, wrist_left, wrist_right"
        )
    return ViewGuidance()


def validate_motion_conventions(cfg: dict[str, Any], primitives: dict[str, Any]) -> None:
    """Ensure a selected camera profile cannot silently disagree with per-arm primitives."""
    if resolve_view_guidance(cfg) is None:
        return
    actual = {**primitives.get("atomic_primitives", {}), **(cfg.get("atomic_primitives") or {})}
    expected = {
        "MV_FWD": [1, 0, 0],
        "MV_BACK": [-1, 0, 0],
        "MV_LEFT": [0, 1, 0],
        "MV_RIGHT": [0, -1, 0],
        "MV_UP": [0, 0, 1],
        "MV_DOWN": [0, 0, -1],
    }
    for token, vector in expected.items():
        if actual.get(token) != vector:
            raise ValueError(f"{PROFILE} requires {token} = {vector} in the aligned world frame")


def prepare_controller_prompt(cfg: dict[str, Any], template: str) -> str:
    """Render one named direction section, keeping legacy hardware conventions intact."""
    policy = resolve_view_guidance(cfg)
    if policy is not None:
        return policy.apply(template)
    prompt = WristFramePlugin(str(cfg.get("motion_frame", "base")).lower() == "wrist").apply(template)
    return EgoPlugin(bool(cfg.get("is_ego", False))).apply(prompt)


def reference_rejection(token: str | None, view: str | None, allowed: tuple[str, ...]) -> str | None:
    if token not in allowed:
        return "missing or invalid action"
    if view not in REFERENCE_VIEWS:
        return "missing or invalid reference view"
    if token != "STILL" and view == "NONE":
        return "a visual action requires a reference view"
    if token in PLANAR_MOVES and view != "FRONT":
        return "world X/Y movement requires FRONT; wrist geometry is not calibrated"
    return None
