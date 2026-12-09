"""Legacy view-driven choice between base and tool-heading motion frames.

FRONT -> base; WRIST -> tool heading projected into the horizontal plane.
This is not a calibrated camera transform: the wrist optical axes, target depth,
and pitch/roll must be validated separately. Linker's explicit front-base profile
rejects this plugin and records reference views without switching execution frames.
The legacy missing-view fallback is retained for other hardware.
"""
from __future__ import annotations

import re
from typing import Any, Optional

VIEW_WRIST = "WRIST"
VIEW_FRONT = "FRONT"
VIEW_TOKENS = (VIEW_WRIST, VIEW_FRONT)

_SIDES = ("left", "right")

# Legacy view -> motion frame; optical alignment must be validated for the rig.
_FRAME_BY_VIEW = {VIEW_WRIST: "wrist", VIEW_FRONT: "base"}

# Per-side recovery of the view from free text, covering both emit styles:
#   '"left_view": "WRIST"'  (malformed-JSON salvage)   'LEFT=MV_DOWN@WRIST'  (CoT FINAL)
_VIEW_ALTS = "|".join(VIEW_TOKENS)
_VIEW_PATTERNS = {
    side: re.compile(
        rf'(?:"?{side}_view"?\s*[=:]\s*"?\s*|{side.upper()}\s*=\s*[A-Z_]+\s*@\s*)'
        rf"({_VIEW_ALTS})\b",
        re.IGNORECASE,
    )
    for side in _SIDES
}


class ViewSelectPlugin:
    """Per-arm, per-step guiding-view report driving the executed motion frame."""

    def __init__(self, enabled: bool = False) -> None:
        self.enabled = bool(enabled)

    # -- output-contract contributions (consumed by core.vlm.dual_roles) --------------
    def json_example_field(self, side: str) -> str:
        """Fragment inserted after ``side``'s action in the JSON contract example."""
        if not self.enabled:
            return ""
        return f'"{side}_view":"{VIEW_WRIST}|{VIEW_FRONT}",'

    def schema_fields(self) -> dict[str, Any]:
        """Extra guided-JSON properties (added as required fields when enabled)."""
        if not self.enabled:
            return {}
        return {
            f"{side}_view": {"type": "string", "enum": list(VIEW_TOKENS)}
            for side in _SIDES
        }

    def cot_final_line(self) -> str:
        """The FINAL-line format replacing the default one in CoT mode."""
        return "FINAL: LEFT=<ACTION>@<VIEW> RIGHT=<ACTION>@<VIEW>"

    def contract_note(self, field_label: str) -> str:
        """One definition line tying the output field to the DIRECTION rules.

        ``field_label`` names the field as the surrounding contract spells it:
        ``left_view/right_view`` (JSON) or ``<VIEW>`` (CoT).
        """
        if not self.enabled:
            return ""
        return (
            f"{field_label} = which view guided that arm: "
            f"{VIEW_WRIST} (rule A) or {VIEW_FRONT} (rule B)."
        )

    # -- recovery of the views from the model output ----------------------------
    def views_from_payload(self, payload: dict[str, Any]) -> dict[str, Optional[str]]:
        """Per-arm views from a parsed decision JSON; invalid/missing -> ``None``."""
        if not self.enabled or not isinstance(payload, dict):
            return {}
        views: dict[str, Optional[str]] = {}
        for side in _SIDES:
            value = str(payload.get(f"{side}_view", "") or "").strip().upper()
            views[side] = value if value in VIEW_TOKENS else None
        return views

    def parse_views(self, text: str) -> dict[str, Optional[str]]:
        """Per-arm views from free text (CoT reasoning / malformed-JSON salvage).

        Uses the LAST match per side so the FINAL line wins over views quoted
        mid-reasoning; a side with no marker maps to ``None`` (no frame override).
        """
        if not self.enabled or not text:
            return {}
        views: dict[str, Optional[str]] = {}
        for side, pattern in _VIEW_PATTERNS.items():
            matches = pattern.findall(str(text))
            views[side] = matches[-1].upper() if matches else None
        return views

    # -- view -> executed motion frame -------------------------------------------
    def frame_for(self, view: Optional[str]) -> Optional[str]:
        """Motion frame realizing ``view`` exactly; ``None`` -> keep the configured frame."""
        if not self.enabled or not view:
            return None
        return _FRAME_BY_VIEW.get(str(view).strip().upper())
