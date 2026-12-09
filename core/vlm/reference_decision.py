"""Bounded view-reporting protocol shared by Linker's single and dual policies."""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from typing import Any

from core.linker.grasp_recovery import GRASP_OBSERVATIONS
from core.view_guidance import REFERENCE_VIEWS, reference_rejection


def output_contract(
    tokens_by_side: dict[str, tuple[str, ...]], cot: bool, *, grasp_observations: bool = False
) -> str:
    parts = ["Allowed actions: " + "; ".join(f"{s}: {', '.join(t)}" for s, t in tokens_by_side.items())]
    parts.append(
        "reference_view = FRONT, WRIST, BOTH or NONE. This reports evidence only, never changes the motion frame. "
        "X/Y movement requires FRONT; contact/rotation may use BOTH or WRIST; STILL may use NONE."
    )
    if grasp_observations:
        parts.append(
            "Report each arm's grasp_observation from the front AND its own wrist: "
            "UNKNOWN = unclear/occluded/not applicable; EMPTY = a previous close visibly missed, "
            "the hand is empty and the object is separate on a support; "
            "CONTACT = fingers visibly enclose the grasp region at its actual height (not just XY overlap); "
            "HELD = after a measured verification lift, the object visibly moved with the hand off its support. "
            "A completed hand gesture or pseudo width proves none of these. "
            "PROBE_READY is an independent check state, not an allowed grasp_observation. "
            "If a current PROBE_READY check and recovery budget permit an extra verification lift, "
            "report UNKNOWN with MV_UP@BOTH while remaining in GRASP. "
            "EMPTY requests reopening and a return to GRASP, including from LIFT. "
            "When reporting EMPTY use STILL@BOTH; never report EMPTY merely because retention is uncertain."
        )
    if cot:
        parts.append(
            "End with exactly one line:\nFINAL: "
            + " ".join(f"{s.upper()}=<ACTION>@<REFERENCE_VIEW>" for s in tokens_by_side)
            + (
                " " + " ".join(f"{s.upper()}_GRASP=<UNKNOWN|EMPTY|CONTACT|HELD>" for s in tokens_by_side)
                if grasp_observations
                else ""
            )
        )
    else:
        example = {}
        for side in tokens_by_side:
            example[side] = "ONE_ACTION"
            example[f"{side}_reference_view"] = "FRONT|WRIST|BOTH|NONE"
            if grasp_observations:
                example[f"{side}_grasp_observation"] = "UNKNOWN|EMPTY|CONTACT|HELD"
        example["reasoning"] = "one visual sentence"
        parts.append("Return JSON only: " + json.dumps(example))
    return "\n".join(parts)


@dataclass
class ReferenceDecision:
    tokens: dict[str, str]
    views: dict[str, str | None]
    raw_text: str
    reasoning: str
    payload: dict[str, Any]
    prompt: str


def complete_reference_decision(
    client: Any,
    prompt: str,
    tokens_by_side: dict[str, tuple[str, ...]],
    front: Any,
    wrists: Any,
    *,
    cot: bool,
    debug: bool = False,
    grasp_observations: bool = False,
) -> ReferenceDecision:
    """Retry once on invalid evidence, then hold only invalid arms; never repeat a prior move."""
    properties = {}
    for side, tokens in tokens_by_side.items():
        properties[side] = {"type": "string", "enum": list(tokens)}
        properties[f"{side}_reference_view"] = {"type": "string", "enum": list(REFERENCE_VIEWS)}
        if grasp_observations:
            properties[f"{side}_grasp_observation"] = {"type": "string", "enum": list(GRASP_OBSERVATIONS)}
    properties["reasoning"] = {"type": "string"}
    schema = {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }
    started = time.monotonic()
    attempts = []
    rejections = {}
    tokens, views = {}, {}
    raw, reasoning = "", ""
    for attempt in range(2):
        actual_prompt = prompt
        if attempt:
            actual_prompt += "\n\nPrevious output rejected: " + json.dumps(rejections)
            actual_prompt += "\nReassess the same images. Use STILL if a valid direction is unavailable.\n"
            actual_prompt += output_contract(tokens_by_side, cot, grasp_observations=grasp_observations)
        if cot:
            directive = str(getattr(client, "reasoning_directive", "") or "").strip()
            if directive and not attempt:
                actual_prompt += "\n\n" + directive
        tokens, views, reasoning, raw = {}, {}, "", ""
        grasp_states = {}
        error = None
        try:
            if cot:
                response = client.complete_text(
                    actual_prompt,
                    front,
                    wrist_image=wrists,
                    temperature=0.0,
                    debug=debug,
                    max_tokens=max(
                        1024,
                        int(getattr(client, "cot_max_tokens", 0) or 0),
                        int(getattr(client, "max_tokens", 0) or 0),
                    ),
                    chat_template_kwargs={},
                    strip_reasoning=False,
                )
                raw = response.raw_text or ""
                # Only the final commit line supplies actions and views, never an earlier example.
                lines = [line.strip() for line in raw.splitlines() if line.strip()]
                final = lines[-1] if lines and lines[-1].startswith("FINAL:") else ""
                for side in tokens_by_side:
                    matches = re.findall(rf"\b{side.upper()}=([A-Z][A-Z0-9_]*)@([A-Z_]+)(?=\s|$)", final)
                    if len(matches) == 1:
                        tokens[side], views[side] = matches[0]
                    if grasp_observations:
                        states = re.findall(rf"\b{side.upper()}_GRASP=([A-Z_]+)(?=\s|$)", final)
                        if len(states) == 1:
                            grasp_states[side] = states[0]
                reasoning = raw
            else:
                response = client.complete_json(
                    actual_prompt,
                    front,
                    wrist_image=wrists,
                    schema=schema,
                    max_tokens=None,
                    temperature=0.0,
                    chat_template_kwargs={"enable_thinking": False, "thinking": False},
                    debug=debug,
                )
                raw = response.raw_text or ""
                value = response.payload.get("json")
                if not isinstance(value, dict):
                    raise RuntimeError("missing decision JSON object")
                tokens = {s: value.get(s) for s in tokens_by_side}
                views = {s: value.get(f"{s}_reference_view") for s in tokens_by_side}
                if grasp_observations:
                    grasp_states = {s: value.get(f"{s}_grasp_observation") for s in tokens_by_side}
                reasoning = str(value.get("reasoning") or "")
        except RuntimeError as exc:
            error = str(exc)
            raw = str(getattr(exc, "raw_text", "") or "")
        # Malformed structured values must also be rejected rather than crashing a control loop.
        tokens = {s: v if isinstance(v, str) else None for s, v in tokens.items()}
        views = {s: v if isinstance(v, str) else None for s, v in views.items()}
        rejections = {
            s: reason
            for s, allowed in tokens_by_side.items()
            if (reason := reference_rejection(tokens.get(s), views.get(s), allowed))
        }
        if grasp_observations:
            for side in tokens_by_side:
                if grasp_states.get(side) not in GRASP_OBSERVATIONS:
                    rejections[side] = "missing or invalid grasp observation"
                elif grasp_states[side] == "EMPTY" and (tokens.get(side), views.get(side)) != (
                    "STILL",
                    "BOTH",
                ):
                    rejections[side] = "visual EMPTY requires STILL@BOTH to request guarded reopening"
        attempts.append(
            {
                "prompt": actual_prompt,
                "raw_text": raw,
                "model_tokens": dict(tokens),
                "reference_views": dict(views),
                **({"grasp_observations": dict(grasp_states)} if grasp_observations else {}),
                "rejections": dict(rejections),
                "error": error,
            }
        )
        if not rejections:
            break
    executed = {s: tokens[s] if s not in rejections else "STILL" for s in tokens_by_side}
    return ReferenceDecision(
        executed,
        views,
        raw,
        reasoning,
        {
            "model_tokens": tokens,
            "reference_views": views,
            **({"grasp_observations": grasp_states} if grasp_observations else {}),
            "view_rejections": rejections,
            "decision_attempts": attempts,
            "latency_s": time.monotonic() - started,
        },
        actual_prompt,
    )
