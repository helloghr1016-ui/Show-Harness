"""HUG's usable central-square region, shared by planning and the live view.

LinkerGrasp's HUG encoder crops the rectified front image to its largest centered
square. The planner rejects targets outside that square, so the live front view
outlines the same region: the operator can keep the target inside the area the
skill can actually plan from. The overlay is display-only and never feeds the
policy or the planner.
"""
from __future__ import annotations

from typing import Any

import numpy as np


def hug_crop_rect(width: int, height: int) -> tuple[int, int, int, int]:
    """Return ``(left, top, edge, edge)`` for HUG's centered square crop."""
    width, height = int(width), int(height)
    edge = min(width, height)
    if edge <= 0:
        raise ValueError("image dimensions must be positive")
    return (width - edge) // 2, (height - edge) // 2, edge, edge


def hug_target_window(
    width: int, height: int, point: tuple[int, int], rect: tuple[int, int, int, int]
) -> tuple[int, int, int] | None:
    """Return a HUG-sized square window shifted to contain the whole target.

    HUG's encoder center-crops its input to the largest centered square, so a target
    outside that fixed square cannot be planned. The encoder's input contract is a
    square window, not specifically the centered one: a same-size window shifted to
    contain the target keeps the camera frame unchanged (only the principal point
    moves with the crop). Return ``(left, top, edge)`` when the centered square does
    not contain the point and target rectangle with a small margin, or ``None`` when
    the centered square already fits or the target cannot fit inside one square.
    The caller keeps the existing rejection in the latter case.
    """
    width, height = int(width), int(height)
    left, top, edge, _ = hug_crop_rect(width, height)
    try:
        u, v = int(point[0]), int(point[1])
        x, y, box_width, box_height = (int(value) for value in rect)
    except (TypeError, ValueError, IndexError):
        return None
    if box_width <= 1 or box_height <= 1 or box_width > edge or box_height > edge:
        return None
    margin = max(4, edge // 40)

    def contains(win_left: int, win_top: int) -> bool:
        return (
            win_left <= u < win_left + edge
            and win_top <= v < win_top + edge
            and x - win_left >= margin
            and y - win_top >= margin
            and win_left + edge - (x + box_width) >= margin
            and win_top + edge - (y + box_height) >= margin
        )

    if contains(left, top):
        return None
    # Center the window on the target rectangle, then clamp it into the image.
    center_x = x + box_width / 2.0
    center_y = y + box_height / 2.0
    win_left = max(0, min(int(round(center_x - edge / 2.0)), width - edge))
    win_top = max(0, min(int(round(center_y - edge / 2.0)), height - edge))
    return (win_left, win_top, edge) if contains(win_left, win_top) else None


def hug_crop_polygon_raw(matcher: Any) -> np.ndarray | None:
    """Map HUG's rectified crop boundary back to raw-sensor pixels.

    ``matcher.maps[0]`` is the ``(map_x, map_y)`` pair returned by
    ``cv2.initUndistortRectifyMap`` for the physical left eye: it maps every
    rectified pixel to its raw sensor pixel. Sampling the crop boundary through
    it gives a polygon the caller can scale onto any preview of the same camera.
    """
    maps = getattr(matcher, "maps", None)
    if not maps:
        return None
    try:
        map_x, map_y = maps[0]
    except (TypeError, ValueError):
        return None
    if not isinstance(map_x, np.ndarray) or not isinstance(map_y, np.ndarray):
        return None
    if map_x.ndim != 2 or map_y.shape != map_x.shape:
        return None
    height, width = map_x.shape
    left, top, edge, _ = hug_crop_rect(width, height)
    right, bottom = left + edge, top + edge
    steps = max(2, edge // 4)
    xs = np.linspace(left, right - 1, steps)
    ys = np.linspace(top, bottom - 1, steps)
    boundary = [
        *((x, top) for x in xs),
        *((right - 1, y) for y in ys),
        *((x, bottom - 1) for x in xs[::-1]),
        *((left, y) for y in ys[::-1]),
    ]
    points = []
    for x, y in boundary:
        xi = min(max(int(round(float(x))), 0), width - 1)
        yi = min(max(int(round(float(y))), 0), height - 1)
        raw_x, raw_y = float(map_x[yi, xi]), float(map_y[yi, xi])
        if np.isfinite(raw_x) and np.isfinite(raw_y):
            points.append((raw_x, raw_y))
    return np.asarray(points, dtype=float) if points else None


def draw_hug_crop(
    frame: np.ndarray | None,
    polygon_raw: np.ndarray | None,
    sensor_size: tuple[int, int] | None,
    *,
    color: tuple[int, int, int] = (255, 220, 0),
    label: str = "LinkerGrasp usable",
) -> np.ndarray | None:
    """Draw HUG's usable region on a preview frame; returns a copy.

    ``polygon_raw`` is in raw-sensor pixels and ``sensor_size`` is that raw
    ``(width, height)``. ``frame`` is the operator's resized preview (the same
    camera, resized with aspect-preserving padding), so the polygon is mapped
    through that resize before drawing.
    """
    if frame is None or polygon_raw is None or sensor_size is None:
        return frame
    points = np.asarray(polygon_raw, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 2:
        return frame
    raw_width, raw_height = float(sensor_size[0]), float(sensor_size[1])
    if raw_width <= 0 or raw_height <= 0:
        return frame
    height, width = frame.shape[:2]
    scale = min(width / raw_width, height / raw_height)
    if scale <= 0:
        return frame
    content_width, content_height = int(raw_width * scale), int(raw_height * scale)
    pad_x, pad_y = (width - content_width) // 2, (height - content_height) // 2
    display = np.empty_like(points)
    display[:, 0] = pad_x + (points[:, 0] + 0.5) * scale - 0.5
    display[:, 1] = pad_y + (points[:, 1] + 0.5) * scale - 0.5
    display = np.rint(display).astype(np.int32).reshape(-1, 1, 2)
    out = np.array(frame, copy=True)
    import cv2  # noqa: PLC0415 - optional UI dependency

    # Dark under-stroke keeps the region readable over the green tabletop.
    cv2.polylines(
        out, [display], isClosed=True, color=(0, 0, 0), thickness=4,
        lineType=cv2.LINE_AA,
    )
    cv2.polylines(
        out, [display], isClosed=True, color=color, thickness=2,
        lineType=cv2.LINE_AA,
    )
    x = int(np.clip(display[:, 0, 0].min() + 3, 2, max(2, width - 110)))
    y = int(np.clip(display[:, 0, 1].min() + 12, 10, max(10, height - 4)))
    cv2.putText(
        out, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 0), 3,
        cv2.LINE_AA,
    )
    cv2.putText(
        out, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1,
        cv2.LINE_AA,
    )
    return out
