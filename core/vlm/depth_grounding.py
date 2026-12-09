"""Validate surface landmarks before sampling stereo; normalize only known aliases."""

from __future__ import annotations

import math

POINT_NAMES = ("front_target", "front_fingers", "wrist_target", "wrist_fingers")


class DepthGroundingError(ValueError):
    def __init__(self, detail):
        super().__init__(f"Malformed depth grounding: {detail}")


def grounding_schema(sides):
    point = {
        "type": "object",
        "properties": {
            "visible": {"type": "boolean"},
            "uv": {
                "type": "array",
                "items": {"type": "number", "minimum": 0, "maximum": 1},
                "minItems": 2,
                "maxItems": 2,
            },
        },
        "required": ["visible", "uv"],
        "additionalProperties": False,
    }
    arm = {
        "type": "object",
        "properties": {**dict.fromkeys(POINT_NAMES, point), "reason": {"type": "string"}},
        "required": [*POINT_NAMES, "reason"],
        "additionalProperties": False,
    }
    return {
        "type": "object",
        "properties": dict.fromkeys(sides, arm),
        "required": list(sides),
        "additionalProperties": False,
    }


def _one_key(value, choices, path):
    found = [key for key in choices if key in value]
    if len(found) != 1:
        raise DepthGroundingError(f"{path}: expected exactly one of {choices}, found {found}")
    return found[0]


def _point(value, path):
    if not isinstance(value, dict) or set(value) != {"visible", "uv"}:
        raise DepthGroundingError(f"{path}: requires only visible and uv")
    uv = value["uv"]
    if type(value["visible"]) is not bool:
        raise DepthGroundingError(f"{path}.visible: must be a boolean")
    if (
        not isinstance(uv, list)
        or len(uv) != 2
        or any(type(v) not in (int, float) or not 0 <= v <= 1 or not math.isfinite(v) for v in uv)
    ):
        raise DepthGroundingError(f"{path}.uv: requires two finite numbers in [0, 1]")
    # Invisible points remain invisible and are never sampled. Do not coerce a
    # string/number visibility flag or clamp an invalid coordinate into the image.
    return {"visible": value["visible"], "uv": list(uv)}


def normalize_grounding(value, stages):
    """Return canonical points and an audit of alias paths, without changing pixels.

    Legacy nested names were observed in real responses to JSON-object-only
    providers. Ambiguous, partial, cross-arm or contradictory layouts are errors,
    including duplicate aliases even if their coordinates happen to agree.
    """
    if not isinstance(value, dict) or set(value) != set(stages):
        raise DepthGroundingError(f"top-level keys must be exactly {list(stages)}")
    result, aliases = {}, []
    for side, stage in stages.items():
        if side not in ("left", "right"):
            raise DepthGroundingError(f"unsupported arm {side}")
        points = value[side]
        if not isinstance(points, dict):
            raise DepthGroundingError(f"{side}: must be an object")
        reason = points.get("reason", "")
        if not isinstance(reason, str):
            raise DepthGroundingError(f"{side}.reason: must be a string")
        if "stage" in points and (
            not isinstance(points["stage"], str)
            or (stage.get("id") is not None and points["stage"] != stage["id"])
        ):
            raise DepthGroundingError(f"{side}.stage: does not match the current stage")
        canonical = {"reason": reason}
        metadata = {"stage", "reason"}
        if any(name in points for name in POINT_NAMES):
            if set(points) - metadata != set(POINT_NAMES):
                raise DepthGroundingError(
                    f"{side}: requires all four flat point keys without extra groups"
                )
            for name in POINT_NAMES:
                canonical[name] = _point(points[name], f"{side}.{name}")
        else:
            wrist_letter = "B" if side == "left" else "C"
            groups = {"front": ("front", "A"), "wrist": ("wrist", f"{side}_wrist", wrist_letter)}
            if set(points) - metadata - {key for choices in groups.values() for key in choices}:
                raise DepthGroundingError(f"{side}: unknown or wrong-arm image group")
            for view, choices in groups.items():
                key = _one_key(points, choices, f"{side}.{view}")
                group = points[key]
                if not isinstance(group, dict) or set(group) - {
                    "target",
                    "finger_pad",
                    "inner_finger_pad",
                    "image",
                    "view",
                }:
                    raise DepthGroundingError(f"{side}.{key}: invalid surface group")
                for label in ("image", "view"):
                    if label in group and group[label] not in choices:
                        raise DepthGroundingError(
                            f"{side}.{key}.{label}: does not identify the expected image"
                        )
                for suffix, names in (
                    ("target", ("target",)),
                    ("fingers", ("finger_pad", "inner_finger_pad")),
                ):
                    point_key = _one_key(group, names, f"{side}.{key}.{suffix}")
                    name = f"{view}_{suffix}"
                    original_path = f"{side}.{key}.{point_key}"
                    canonical[name] = _point(group[point_key], original_path)
                    aliases.append({"from": original_path, "to": f"{side}.{name}"})
        result[side] = canonical
    return result, aliases
