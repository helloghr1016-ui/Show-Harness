"""Gesture plugin: configurable hand-gesture words for dexterous hands.

A two-finger gripper only needs GRASP / RELEASE. A dexterous hand can also pinch a cloth
corner, make a fist around a bunched fold or press the cloth flat with an open palm. This
plugin adds one parameterless controller word per gesture (``HAND_PINCH``, ``HAND_FLAT``,
...). Which gestures exist is chosen in the robot config, not in code::

    plugins: { gesture: true }
    gestures:
      HAND_PINCH: {primitive: pinch, closes: true,  hint: "grab a thin cloth edge"}
      HAND_FLAT:  {primitive: named_pose:flat_palm, closes: false, hint: "press cloth flat"}

``primitive`` names the hand primitive the backend runs (a built-in name such as ``pinch``
or ``fist``, or ``named_pose:<name>`` for a recorded pose). ``closes`` says whether the
hand holds something afterwards; the controller and runner treat a closing gesture like
GRASP and an opening one like RELEASE. ``hint`` tells the VLM when to use it.

Disabled -> :meth:`action_tokens` and both prompt blocks are empty, so the VLM is never
offered a HAND_* word and the loop is unchanged. The backend checks that each primitive
exists on the hand (see core/linker); this module only validates the config shape.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional

from core.action_units import (
    ATOMIC_ACTIONS,
    DONE_ATOM,
    GESTURE_PREFIX,
    GRIPPER_ATOMS,
    RT_ATOMS,
    STILL_ATOM,
)

PROMPT_PATH = Path(__file__).with_name("gesture.txt")

TOKEN_RE = re.compile(r"^" + re.escape(GESTURE_PREFIX) + r"[A-Z0-9_]+$")
BUILTIN_TOKENS = frozenset(ATOMIC_ACTIONS + RT_ATOMS + GRIPPER_ATOMS + (DONE_ATOM, STILL_ATOM))


@dataclass(frozen=True)
class GestureSpec:
    """One configured gesture word."""

    token: str
    primitive: str
    closes: bool
    hint: str = ""
    timeout_s: Optional[float] = None  # None -> the backend's hand.gesture_timeout_s


class GesturePlugin:
    """Offer the configured HAND_* words to the controller and map each to a primitive."""

    def __init__(
        self,
        enabled: bool = False,
        gestures: Mapping[str, GestureSpec] | None = None,
        prompt_template: str | None = None,
    ) -> None:
        self.gestures: dict[str, GestureSpec] = dict(gestures or {})
        # Enabled with nothing configured is the same as disabled.
        self.enabled = bool(enabled) and bool(self.gestures)
        self._prompt = prompt_template

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any] | None, enabled: bool = True) -> "GesturePlugin":
        """Parse the ``gestures:`` block of a robot config (raises ValueError on bad entries)."""
        raw = (cfg or {}).get("gestures") or {}
        if not isinstance(raw, Mapping):
            raise ValueError(f"gestures: must be a mapping of HAND_* -> spec, got {raw!r}")
        specs: dict[str, GestureSpec] = {}
        for key, value in raw.items():
            token = str(key).strip().upper()
            if not TOKEN_RE.match(token):
                raise ValueError(
                    f"gesture word {key!r} must match {GESTURE_PREFIX}[A-Z0-9_]+ "
                    "(e.g. HAND_PINCH)"
                )
            if token in BUILTIN_TOKENS:
                raise ValueError(f"gesture word {token} collides with a built-in action unit")
            if token in specs:
                raise ValueError(f"gesture word {token} is declared twice")
            if isinstance(value, str):
                value = {"primitive": value}
            if not isinstance(value, Mapping):
                raise ValueError(f"gestures.{token} must be a mapping, got {value!r}")
            primitive = str(value.get("primitive") or "").strip()
            if not primitive:
                raise ValueError(f"gestures.{token}.primitive is required")
            timeout = value.get("timeout_s")
            specs[token] = GestureSpec(
                token=token,
                primitive=primitive,
                closes=bool(value.get("closes", False)),
                hint=str(value.get("hint") or "").strip(),
                timeout_s=None if timeout is None else float(timeout),
            )
        return cls(enabled=enabled, gestures=specs)

    def action_tokens(self) -> tuple[str, ...]:
        """The extra controller tokens to offer the VLM (empty when disabled)."""
        return tuple(self.gestures) if self.enabled else ()

    def is_gesture(self, token: str) -> bool:
        return self.enabled and str(token).strip().upper() in self.gestures

    def spec(self, token: str) -> GestureSpec:
        token = str(token).strip().upper()
        try:
            return self.gestures[token]
        except KeyError:
            raise KeyError(
                f"{token} is not a configured gesture (configured: {sorted(self.gestures)})"
            ) from None

    def closing_tokens(self) -> tuple[str, ...]:
        """Gesture words after which the hand holds something (grasp-like)."""
        return tuple(t for t, s in self.gestures.items() if s.closes) if self.enabled else ()

    def _lines(self) -> str:
        out = []
        for token, spec in self.gestures.items():
            tag = "close" if spec.closes else "open"
            hint = f": {spec.hint}" if spec.hint else ""
            out.append(f"- {token} [{tag}]{hint}")
        return "\n".join(out)

    def render_prompt(self) -> str:
        """The controller-prompt block listing the gesture words, or '' when disabled."""
        if not self.enabled:
            return ""
        if self._prompt is None:
            self._prompt = PROMPT_PATH.read_text(encoding="utf-8").strip()
        return self._prompt.format(gesture_lines=self._lines())

    def render_planner_prompt(self) -> str:
        """The planner-prompt block: which gesture words a stage may name, or ''."""
        if not self.enabled:
            return ""
        return (
            "Hand gestures available to each arm (a stage may name one in its `motion`, "
            "e.g. a PRESS stage that uses a flat palm):\n" + self._lines()
        )
