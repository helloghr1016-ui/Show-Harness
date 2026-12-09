"""Ground visible surfaces, then measure them with stereo, without guessing metric depth."""

from __future__ import annotations

import json

import numpy as np

from core.record.images import image_manifest
from core.vlm.depth_grounding import (
    POINT_NAMES,
    DepthGroundingError,
    grounding_schema,
    normalize_grounding,
)
from core.vlm.vlm_client import VLMParseError


def _unavailable(record, active, kind, error):
    record["error_kind"] = kind
    record["error"] = error
    record["sides"] = {
        side: {name: {"valid": False, "reason": error} for name in POINT_NAMES} for side in active
    }


def _ground_points(client, record, active, frames, *, debug):
    """At most one format retry on the exact same captured images, before sampling."""
    schema = grounding_schema(active)
    record["grounding_schema"] = schema
    record["grounding_attempts"] = []
    prompt = record["grounding_prompt"]
    for index in range(2):
        attempt = {"attempt": index + 1, "prompt": prompt}
        record["grounding_attempts"].append(attempt)
        try:
            response = client.complete_json(
                prompt,
                frames[0],
                wrist_image=list(frames[1:]),
                schema=schema,
                max_tokens=None,
                temperature=0.0,
                chat_template_kwargs={},
                debug=debug,
            )
            attempt["raw_text"] = record["grounding_raw_text"] = response.raw_text or ""
            payload = response.payload if isinstance(response.payload, dict) else {}
            value, aliases = normalize_grounding(payload.get("json"), active)
            attempt["status"] = "normalized" if aliases else "accepted"
            record["grounding"] = value
            record["grounding_normalizations"] = aliases
            return value
        except (DepthGroundingError, VLMParseError) as exc:
            if isinstance(exc, VLMParseError):
                attempt["raw_text"] = record["grounding_raw_text"] = exc.raw_text
            attempt.update(status="invalid_format", error=str(exc))
            if index == 0:
                prompt = (
                    record["grounding_prompt"]
                    + "\nFORMAT CORRECTION: the previous response failed validation: "
                    + json.dumps(str(exc)[:500])
                    + ". Reinspect the SAME three images and return the complete flat JSON structure "
                    "for every requested arm. Use front_target, front_fingers, wrist_target, wrist_fingers "
                    "and reason. Do not omit a point: mark a truly unseen surface visible=false. "
                    "A format error says nothing about visibility. No movement occurred between these requests."
                )
                continue
            _unavailable(
                record,
                active,
                "grounding_schema",
                f"Depth grounding failed after 2 attempts: {exc}",
            )
        except (RuntimeError, ValueError, TypeError) as exc:
            # Transport retries already belong to the client. Do not multiply
            # those budgets or relabel an API failure as an unseen surface.
            attempt.update(status="request_failed", error=str(exc))
            _unavailable(
                record, active, "grounding_request", f"Depth grounding request failed: {exc}"
            )
        return None


def measure_depth_evidence(client, scene, subgoals, front, left, right, *, debug=False):
    active = {side: stage for side, stage in subgoals.items() if stage is not None}
    capture = scene.metadata
    method = capture.get("depth_method", "sgbm")
    record = {"sides": {}, "capture": capture, "method": f"stereo_{method}_lr_consistency"}
    if not active:
        return record
    # Localization needs the object/contact region, not the planner's full execution
    # and completion instructions. The policy still receives the complete stage.
    localization_stages = {
        side: {key: stage[key] for key in ("motion", "target", "affordance") if key in stage}
        for side, stage in active.items()
    }
    prompt = (
        "Locate VISIBLE SURFACE POINTS for independent stereo measurement. Do not estimate distances or actions. "
        "Images A/B/C are front/left wrist/right wrist. For each acting arm locate the stage target's visible "
        "intended contact region and one visible inner finger pad that would contact it. In GRASP use the "
        "fruit's visible side near its widest grasp band, not its stem/top, and the opposing finger pad. "
        "Use that arm's own wrist for wrist points. In MOVE use the destination support region the held object is being carried over. In PLACE use the intended tray support surface. "
        "Every point must lie INSIDE the visible physical surface, away from silhouette edges, gaps and occluders. "
        "If the intended surface is occluded, ambiguous, offscreen or cannot be distinguished from the fruit, "
        "set visible=false and uv=[0,0]; never place an imagined point behind an occluder. "
        "uv is [column/(image_width-1), row/(image_height-1)] in the supplied square image, including padding. "
        "Return JSON only, keyed by the acting arms listed in Stages. Each arm must have exactly four flat "
        "point fields: front_target, front_fingers, wrist_target, wrist_fingers; also include a reason string. "
        "Each point has visible (boolean) and uv (two finite numbers in [0,1]). front_* always uses image A; "
        "wrist_* uses image B for the left arm and image C for the right arm. Do not group points under "
        "front/wrist or A/B/C. Include every field even when visible=false. Stages: "
        + json.dumps(localization_stages, ensure_ascii=False)
    )
    record["grounding_prompt"] = prompt
    record["grounding_media"] = image_manifest(
        ["agentview", "wrist_left", "wrist_right"], [front, left, right]
    )
    value = _ground_points(client, record, active, (front, left, right), debug=debug)
    if value is None:
        return record
    try:
        for side in active:
            grounded = value[side]
            measured = {}
            for name in POINT_NAMES:
                point = grounded[name]
                if not point["visible"]:
                    measured[name] = {
                        "valid": False,
                        "reason": "contact surface not visibly localized",
                    }
                    continue
                measured[name] = scene.sample(
                    "agentview" if name.startswith("front_") else "wrist_" + side, point["uv"]
                )
            target, fingers = measured["front_target"], measured["front_fingers"]
            if target.get("valid") and fingers.get("valid"):
                delta = np.array(target["world_point_m"]) - np.array(fingers["world_point_m"])
                measured["target_minus_fingers_world_m"] = delta.tolist()
                # One-pixel disparity sensitivity only: not a bound on calibration
                # error or on the model's choice of visible surfaces.
                measured["height_uncertainty_estimate_m"] = (
                    target["one_pixel_depth_error_m"] + fingers["one_pixel_depth_error_m"]
                )
            record["sides"][side] = measured
    except (RuntimeError, ValueError, TypeError) as exc:
        _unavailable(record, active, "stereo_measurement", f"Depth measurement unavailable: {exc}")
    return record


CARRY_STAGES = ("MOVE", "PLACE")


def _finite_triple(value):
    return (
        isinstance(value, (list, tuple))
        and len(value) == 3
        and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in value)
        and np.isfinite(value).all()
    )


def _finite_quaternion(value):
    return (
        isinstance(value, (list, tuple))
        and len(value) == 4
        and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in value)
        and np.isfinite(value).all()
        and float(np.linalg.norm(value)) > 1e-9
    )


def carry_offset_context(measured, eef_pos, motion, eef_quat=None, fruit_offset_tcp=None):
    """Measured horizontal offset from the carried object to the visible target surface.

    A carried fruit can leave the front camera's field of view while the target
    remains visible. The policy is told to use the front view for X/Y direction, so
    without this measurement it can only hold and ask for a fresh observation that
    can never arrive. When the grasp skill recorded the TCP-frame vector to the
    fruit point it grounded, that point is used instead of the bare TCP: the hand
    mount offsets the fruit from the TCP by several centimetres, which otherwise
    makes a visually off-centre fruit look aligned. This is prompt context only: it
    adds no movement, proves no retention and does not advance a stage by itself.
    """
    if str(motion).upper() not in CARRY_STAGES:
        return ""
    target = (measured or {}).get("front_target") or {}
    point = target.get("world_point_m")
    if not target.get("valid") or not _finite_triple(point) or not _finite_triple(eef_pos):
        return ""
    world = np.array(point, dtype=float)
    hand = np.array(eef_pos, dtype=float)
    object_point = hand
    object_used = False
    if _finite_triple(fruit_offset_tcp) and _finite_quaternion(eef_quat):
        from scipy.spatial.transform import Rotation

        rotation = Rotation.from_quat(np.asarray(eef_quat, dtype=float))
        object_point = hand + rotation.apply(np.asarray(fruit_offset_tcp, dtype=float))
        object_used = True
    delta = world - object_point
    horizontal = float(np.hypot(delta[0], delta[1]))
    if object_used:
        head = (
            "CALIBRATED CARRY OFFSET (meters): hand_tcp_world_m="
            + json.dumps(hand.tolist())
            + ", held_object_point_world_m="
            + json.dumps(object_point.tolist())
            + ", target_surface_world_m="
            + json.dumps(world.tolist())
            + ", target_minus_object_world_m="
            + json.dumps(delta.tolist())
            + f", horizontal_distance_m={horizontal:.4f}. "
            "The held-object point is the fruit surface point the grasp skill grounded, "
            "carried rigidly with the hand; it is a better horizontal proxy than the bare "
            "TCP, because the hand mount offsets the fruit from the TCP by several "
            "centimetres. "
        )
    else:
        head = (
            "CALIBRATED CARRY OFFSET (meters): hand_tcp_world_m="
            + json.dumps(hand.tolist())
            + ", target_surface_world_m="
            + json.dumps(world.tolist())
            + ", target_minus_hand_world_m="
            + json.dumps(delta.tolist())
            + f", horizontal_distance_m={horizontal:.4f}. "
            "No grasped-object offset is available, so this uses the bare TCP; the fruit "
            "may sit several centimetres from the TCP. Prefer the wrist view when it shows "
            "the fruit clearly off the tray centre. "
        )
    return (
        head
        + "World tokens: +X MV_FWD, -X MV_BACK, +Y MV_LEFT, -Y MV_RIGHT. "
        "The held object may be outside the front view while this offset is still valid; "
        "the front view locates the target. In MOVE choose the horizontal token that reduces this "
        "offset, and do not hold merely because the fruit is not visible in the front view. "
        "Do not complete MOVE on the bare-TCP offset alone when the wrist or front view shows the "
        "fruit clearly off the tray centre; the images and the measured offset must agree. "
        "When the horizontal distance is no more than one fine step, stop lateral motion, "
        "confirm retention in the wrist view, and complete MOVE. In PLACE use the same offset "
        "before descending so the fruit stays over the interior; the vertical component is the "
        "object point's height above the sampled surface and does not measure the fruit's lower "
        "extent, so judge the placement height from the wrist view and the gripper height, not by "
        "descending that distance. This offset is measured from the grasped object point (or the "
        "TCP when unavailable) to a visible target surface point; it does not prove retention, "
        "does not authorize release and does not replace the images."
    )


def depth_context(
    record, side, *, eef_pos=None, motion=None, eef_quat=None, fruit_offset_tcp=None
):
    measured = record.get("sides", {}).get(side, {})
    unavailable = {
        "capture": record.get("capture", {}).get("errors", {}),
        "grounding": record.get("error"),
    }
    carry = carry_offset_context(
        measured, eef_pos, motion,
        eef_quat=eef_quat, fruit_offset_tcp=fruit_offset_tcp,
    )
    return (
        "CURRENT CALIBRATED STEREO SURFACE MEASUREMENTS (meters): " + json.dumps(measured) + "\n"
        "Unavailable evidence: " + json.dumps(unavailable) + "\n"
        "These points are visible surface samples, not the fruit center or a measured grasp success. "
        "height_uncertainty_estimate_m models one pixel of disparity error; it is not total measurement accuracy. "
        "target_minus_fingers_world_m is target contact surface minus finger-pad surface in a z-up world frame. "
        "A negative Z means the selected finger pad is higher than the selected target band. "
        "Use a small open-hand descent only when XY alignment and the full swept clearance are also visible. "
        "Do not close while the finger pad is still clearly above the grasp band. "
        "Wrist depth_m is optical camera distance, not world height; never use it as MV_DOWN distance. "
        "Invalid/missing measurements are UNKNOWN, never zero distance. Occluded contact bands cannot be "
        "measured by choosing a point on the fruit top. GRASP requires usable front contact-band and finger-pad "
        "measurements in addition to visual CONTACT. Geometry never overrides an EMPTY/UNKNOWN grasp check "
        "or proves that the object is HELD, and never authorizes a release."
        + ("\n" + carry if carry else "")
    )


def depth_action_rejection(token, motion, record, side, tolerance_m):
    """A close veto only; this never synthesizes a movement or advances a stage."""
    if token != "GRASP" or motion.upper() != "GRASP":
        return None
    measured = (record or {}).get("sides", {}).get(side, {})
    delta = measured.get("target_minus_fingers_world_m")
    error = measured.get("height_uncertainty_estimate_m")
    if (
        not isinstance(delta, list)
        or len(delta) != 3
        or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in delta)
        or not np.isfinite(delta).all()
        or isinstance(error, bool)
        or not isinstance(error, (float, int))
        or not np.isfinite(error)
        or error < 0
    ):
        return (
            "GRASP held: no reliable stereo measurement of the visible contact band and finger pad"
        )
    if -delta[2] - error > tolerance_m:
        return "GRASP held: stereo places the finger pad above the target contact band; reassess open-hand approach"
    return None
