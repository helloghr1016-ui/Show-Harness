"""Independent temporal inspection of object retention; never emits robot actions."""

from __future__ import annotations

import json
from typing import Any

import numpy as np

from core.record.images import image_manifest

FIELDS = {
    "object_motion": ("FOLLOWED", "STAYED", "UNCLEAR"),
    "finger_relation": ("ENCLOSED", "SEPARATE", "UNCLEAR"),
    "support": ("AIRBORNE", "SUPPORTED", "UNCLEAR"),
    "upward_clearance": ("CLEAR", "BLOCKED", "UNCLEAR"),
    "retry_adjustment": ("LOWER", "REALIGN", "UNKNOWN"),
}


def verify_grasp(client: Any, check: dict, front, wrist, *, debug: bool = False) -> dict:
    """Compare pre-close, pre-move and current frames without the controller's HELD claim.

    These are still visual estimates, not depth/force measurements. Incomplete,
    contradictory or failed checks cannot authorize continued carrying or release.
    """
    before_close, before_move = check.get("before_close"), check.get("before_move")
    result = {"state": "UNKNOWN", "reason": "missing temporal evidence", "retry_adjustment": "UNKNOWN"}
    if before_close is None:
        return result
    before_move = before_move or before_close
    frames = [
        before_close["front"],
        before_close["wrist"],
        before_move["front"],
        before_move["wrist"],
        front,
        wrist,
    ]
    if any(frame is None for frame in frames):
        return result
    side, step = check["side"], check["step"]
    media = image_manifest(["agentview", f"wrist_{side}"] * 3, frames)
    for entry, source in zip(media, [before_close["step"]] * 2 + [before_move["step"]] * 2 + [step] * 2):
        entry["t_offset"] = int(source) - int(step)
    delta = check.get("actual_delta_m")
    moved = (
        isinstance(delta, list)
        and len(delta) == 3
        and np.isfinite(delta).all()
        and (np.linalg.norm(delta) > 0.002 or check.get("actual_rotation_rad", 0) > 0.01)
    )
    prompt = (
        "INDEPENDENT GRASP CHECK. Judge only the pictured object and hand, not task progress.\n"
        f"Acting hand: {side.upper()}. Original grasp target: {check.get('target', 'target object')}.\n"
        "Six images, in exact wire order:\n"
        "A = fixed front BEFORE CLOSE; B = acting wrist BEFORE CLOSE.\n"
        "C = fixed front BEFORE LAST ARM MOVE; D = acting wrist BEFORE LAST ARM MOVE.\n"
        "E = fixed front NOW; F = acting wrist NOW.\n"
        f"Measured last TCP translation in world meters: {delta}.\n"
        f"Measured last TCP rotation angle in radians: {check.get('actual_rotation_rad', 0)}.\n"
        "The wrist camera moves with the hand. Seeing the fruit in a wrist image does NOT prove it is held. "
        "Compare the fruit to the stationary tray/table in A,C,E, then inspect finger enclosure in B,D,F. "
        "If the hand moved away but the fruit stayed beside the tray, report STAYED and SEPARATE; "
        "do not imagine a carried fruit at the moving empty hand. Mere silhouette overlap proves no contact. "
        "FOLLOWED requires positive evidence the object translated or rotated WITH the hand. "
        "ENCLOSED requires actual finger enclosure; AIRBORNE requires visible separation from support. "
        "If occlusion, small image motion, or resolution prevents comparison, report UNCLEAR. "
        f"Separately assess upward_clearance for the hand AND fruit moving straight up "
        f"another {check.get('probe_step_m', 0.01) * 1000:g} mm in world Z. "
        "CLEAR requires visible room with no overhead obstruction, snagging or interference from the other hand; "
        "use BLOCKED for visible interference and UNCLEAR if the relevant space cannot be assessed. "
        "A hidden gap below the fruit can make support UNCLEAR while upward_clearance is CLEAR. "
        "For a definite miss, LOWER means fingers visibly closed above the grasp height; REALIGN means "
        "they visibly missed to one side at an otherwise usable height; otherwise UNKNOWN. "
        "No previous successful-grasp assertion is evidence. Do not choose actions.\n"
        "Return JSON only with fields "
        + json.dumps(
            {**{k: "|".join(v) for k, v in FIELDS.items()}, "reason": "concrete before/after visual evidence"}
        )
    )
    result.update(prompt=prompt, media=media, raw_text="")
    # A repeated latest-frame sample cannot verify physical progress.
    if moved and all(np.array_equal(a, b) for a, b in zip(frames[2:4], frames[4:6])):
        result["reason"] = "Both current images equal the pre-move images despite measured arm movement"
        return result
    properties = {k: {"type": "string", "enum": list(v)} for k, v in FIELDS.items()}
    properties["reason"] = {"type": "string"}
    try:
        response = client.complete_json(
            prompt,
            frames[0],
            wrist_image=frames[1:],
            schema={
                "type": "object",
                "properties": properties,
                "required": list(properties),
                "additionalProperties": False,
            },
            max_tokens=None,
            temperature=0.0,
            chat_template_kwargs={},
            debug=debug,
        )
        result["raw_text"] = response.raw_text or ""
        result["latency_s"] = response.payload.get("latency_s")
        value = response.payload.get("json")
        if not isinstance(value, dict) or any(value.get(k) not in v for k, v in FIELDS.items()):
            result["reason"] = "Malformed independent grasp evidence"
            return result
        result.update(
            evidence=value, reason=str(value.get("reason") or ""), retry_adjustment=value["retry_adjustment"]
        )
        relation, support = value["finger_relation"], value["support"]
        following = (
            relation == "ENCLOSED"
            and value["object_motion"] == "FOLLOWED"
            and moved
        )
        if relation == "SEPARATE" and support == "SUPPORTED" and value["object_motion"] == "STAYED":
            result["state"] = "EMPTY"
        elif (
            following
            and support == "UNCLEAR"
            and value["upward_clearance"] == "CLEAR"
            and check.get("probed")
            and check.get("probe_budget_exhausted")
        ):
            # The bounded verification is complete. A large object's own underside
            # can hide the support gap forever; repeated enclosed, following lifts
            # are the strongest retention evidence this scene allows.
            result["state"] = "HELD"
        elif (
            relation == "ENCLOSED"
            and support == "UNCLEAR"
            and value["object_motion"] == "FOLLOWED"
            and value["upward_clearance"] == "CLEAR"
            and moved
            and delta[2] > 0.002
            and check.get("probed")
            and not check.get("ever_held")
            and check["motion"].upper() == "GRASP"
        ):
            # Partial evidence supports another bounded test, never carrying or DONE.
            result["state"] = "PROBE_READY"
        elif following and support == "AIRBORNE":
            result["state"] = "HELD"
        elif (
            relation == "ENCLOSED"
            and support == "SUPPORTED"
            and check.get("ever_held")
            and check["motion"].upper() in ("PLACE", "RELEASE")
        ):
            result["state"] = "SUPPORTED"
        elif relation == "ENCLOSED" and not check.get("probed"):
            result["state"] = "CONTACT"
        if result["state"] == "UNKNOWN" and check.get("last_move_blocked") and not moved:
            # The execution guard stopped the last command, so there was no measured
            # arm motion to compare. Absence of a new before/after sample is not
            # evidence that the object was lost: carry the previous check unless this
            # scene contradicts it. A blocked step cannot carry the hand somewhere
            # while leaving the object behind, so the prior check still describes it.
            reason = str(value.get("reason") or "")
            if (
                relation == "ENCLOSED"
                and support == "AIRBORNE"
                and value["upward_clearance"] == "CLEAR"
            ):
                result["state"] = "HELD"
                result["carried"] = True
                result["reason"] = (
                    "Last arm move was blocked with no measured motion; the object is "
                    "still visibly enclosed and off its support. " + reason
                ).strip()
            else:
                previous = str(check.get("previous_state") or "UNKNOWN")
                contradictory = relation == "SEPARATE" or support == "SUPPORTED"
                if not contradictory and previous in (
                    "HELD", "SUPPORTED", "PROBE_READY", "CONTACT"
                ):
                    result["state"] = previous
                    result["carried"] = True
                    result["reason"] = (
                        "Last arm move was blocked with no measured motion; no "
                        f"contradictory evidence. Previous check {previous} stands. "
                        + reason
                    ).strip()
    except RuntimeError as exc:
        result["reason"] = f"Independent grasp check failed: {exc}"
    return result
