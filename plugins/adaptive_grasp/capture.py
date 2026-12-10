"""Grasp RGB-D export plus the model-facing target grounding call.

The RGB-D capture, freshness checks and image comparison live in
``linker_lerobot.perception.grasp``. This module keeps only the VLM prompt that
names the grasp target.
"""

from __future__ import annotations

import json

import numpy as np

from linker_lerobot.perception.grasp import GraspCapture, verify_current_image

__all__ = ["GraspCapture", "ground_target", "verify_current_image"]


def ground_target(client, capture: GraspCapture, subgoal):
    """Ground a single named object in the exact RGB grid consumed by the planner."""
    coordinates = lambda count: {
        "type": "array",
        "items": {"type": "number", "minimum": 0, "maximum": 1},
        "minItems": count,
        "maxItems": count,
    }
    schema = {
        "type": "object",
        "properties": {
            "visible": {"type": "boolean"},
            "point_uv": coordinates(2),
            "bbox_xyxy": coordinates(4),
            "reason": {"type": "string"},
        },
        "required": ["visible", "point_uv", "bbox_xyxy", "reason"],
        "additionalProperties": False,
    }
    prompt = (
        "Locate exactly the stage target in this rectified front RGB image for grasp planning. "
        "Return visible=false if occluded, ambiguous, outside the image, or inseparable from another object. "
        "Provide a tight bounding box bbox_xyxy=[left,top,right,bottom] around the whole selected object "
        "and point_uv=[x,y] on its visible graspable surface, away from edges. Coordinates are normalized "
        "by image width-1 and height-1. Do not include fingers, background or another object. "
        "Never guess hidden geometry. Return JSON only. Stage: "
        + json.dumps(subgoal.to_prompt_dict())
    )
    response = client.complete_json(
        prompt,
        capture.rgb,
        schema=schema,
        temperature=0.0,
        max_tokens=512,
        chat_template_kwargs={},
        debug=False,
    )
    value = (response.payload or {}).get("json")
    if not isinstance(value, dict) or value.get("visible") is not True:
        raise ValueError("Grasp target is not unambiguously visible")
    arrays = []
    for key, length in (("point_uv", 2), ("bbox_xyxy", 4)):
        raw = value.get(key)
        if (
            not isinstance(raw, list)
            or len(raw) != length
            or any(type(v) not in (int, float) for v in raw)
        ):
            raise ValueError(f"Invalid grasp grounding {key}")
        array = np.asarray(raw, float)
        if not np.isfinite(array).all() or np.any(array < 0) or np.any(array > 1):
            raise ValueError(f"Invalid grasp grounding {key}")
        arrays.append(array)
    uv, box = arrays
    if not (box[0] < uv[0] < box[2] and box[1] < uv[1] < box[3]):
        raise ValueError("Grasp point must be strictly inside its object box")
    h, w = capture.rgb.shape[:2]
    point = tuple(np.rint(uv * [w - 1, h - 1]).astype(int).tolist())
    x0, y0, x1, y1 = np.rint(box * [w - 1, h - 1, w - 1, h - 1]).astype(int)
    rect = int(x0), int(y0), int(x1 - x0 + 1), int(y1 - y0 + 1)
    if min(rect[2:]) < 4:
        raise ValueError("Grasp object box is too small")
    return point, rect, {**value, "raw_text": response.raw_text, "prompt": prompt}
