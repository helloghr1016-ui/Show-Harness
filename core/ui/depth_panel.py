"""Three-view display tabs for live RGB, depth and captured model landmarks."""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from core.linker.depth_preview import VIEWS, colorize_depth
from core.record.episode_logger import BG_HEADER, BG_PANEL, FAINT, FG, MUT, RULE_C

TOOLBAR_HEIGHT = 56
SUMMARY_HEIGHT = 112
_AMBER = (150, 85, 0)
_SELECTED = (215, 234, 245)
_MODES = (("rgb", "Live RGB"), ("depth", "Live depth"), ("measurement", "Decision sample"))


def _finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and np.isfinite(value)


def measurement_lines(record: dict, view: str) -> list[str]:
    """Human-readable millimeters; invalid evidence stays UNKNOWN, never zero."""
    sides = record.get("sides", {})
    if view == "agentview":
        lines = ["Finger above target:"]
        for side in ("left", "right"):
            data = sides.get(side, {})
            delta = data.get("target_minus_fingers_world_m")
            value = delta[2] if isinstance(delta, list) and len(delta) == 3 else None
            error = data.get("height_uncertainty_estimate_m")
            if _finite(value) and _finite(error):
                lines.append(f"{side[0].upper()} H {-value * 1000:+.1f} mm")
                lines.append(f"  1px estimate {error * 1000:.1f} mm")
            elif side in sides:
                lines.append(f"{side[0].upper()} H UNKNOWN")
            else:
                lines.append(f"{side[0].upper()} inactive")
        return lines
    side = view.removeprefix("wrist_")
    data = sides.get(side)
    if data is None:
        return ["No measurement", "for this arm"]
    lines = ["Optical distance Z:"]
    for name, label in (("wrist_target", "T"), ("wrist_fingers", "F")):
        point = data.get(name, {})
        value = point.get("depth_m")
        lines.append(
            f"{label} {value * 1000:.1f} mm"
            if point.get("valid") and _finite(value)
            else f"{label} UNKNOWN"
        )
    lines.append("Not a descent distance")
    return lines


def _blit(viewer, rgb, box, *, dim=False, smooth=False):
    pygame = viewer._pygame
    x, y, width, height = box
    array = np.asarray(rgb, dtype=np.uint8)
    surface = pygame.surfarray.make_surface(np.transpose(array, (1, 0, 2)))
    h, w = array.shape[:2]
    scale = min(width / w, height / h)
    size = max(1, round(w * scale)), max(1, round(h * scale))
    # Depth colors retain exact invalid-pixel boundaries; RGB can be smoothed.
    scale_image = pygame.transform.smoothscale if smooth else pygame.transform.scale
    surface = scale_image(surface, size)
    if dim:
        surface.set_alpha(90)
    origin = x + (width - size[0]) // 2, y + (height - size[1]) // 2
    viewer._screen.blit(surface, origin)
    return pygame.Rect(*origin, *size)


def _text(viewer, line, x, y, color=MUT, max_width=344):
    line = str(line).replace("\n", " ")
    while line and viewer._font_small.size(line)[0] > max_width:
        line = line[:-4] + "..." if len(line) > 4 else ""
    viewer._text(line, x, y, color, small=True)


def _sample_label(measured: dict) -> str:
    age = max(0.0, time.monotonic() - measured["captured_at"])
    return f"DECISION SAMPLE {measured['sequence']} | {age:.1f}s since capture"


def draw_preview_toolbar(viewer: Any, snapshot: dict, mode: str, y: int, width: int) -> dict:
    """Mouse tabs change only the display; no camera/model work or control keys."""
    pygame, screen = viewer._pygame, viewer._screen
    pygame.draw.rect(screen, BG_HEADER, (0, y, width, TOOLBAR_HEIGHT))
    tabs = {}
    for idx, (key, label) in enumerate(_MODES):
        rect = pygame.Rect(12 + idx * 170, y + 3, 160, 28)
        pygame.draw.rect(screen, _SELECTED if key == mode else BG_PANEL, rect, border_radius=4)
        if key == mode:
            pygame.draw.rect(screen, FG, rect, width=1, border_radius=4)
        _text(viewer, label, rect.x + 12, rect.y + 6, FG if key == mode else MUT, 140)
        tabs[key] = rect
    _text(viewer, "Click a tab to switch views", 540, y + 10, FAINT, width - 552)
    if mode == "depth":
        _text(
            viewer,
            "LIVE DEPTH | rectified | black = unknown | hover for Z (mm)",
            12,
            y + 36,
            FG,
            width - 380,
        )
        near, far = snapshot["near_m"], snapshot["far_m"]
        legend_x = width - 350
        ramp = np.repeat(np.linspace(near, far, 128, dtype=np.float32)[None, :], 8, axis=0)
        _blit(viewer, colorize_depth(ramp, near, far), (legend_x + 84, y + 39, 128, 8))
        _text(viewer, f"near {near:.2f} m", legend_x, y + 36, max_width=80)
        _text(viewer, f"far {far:.2f} m", legend_x + 221, y + 36, max_width=100)
    elif mode == "measurement":
        measured = snapshot.get("measurement")
        label = _sample_label(measured) if measured else "Waiting for GPT surface points"
        _text(
            viewer,
            f"CAPTURED IMAGES | {label} | T target / F finger / ? invalid",
            12,
            y + 36,
            _AMBER,
            width - 24,
        )
    else:
        _text(
            viewer,
            "LIVE RGB | Height and distance readings below belong to the last decision sample",
            12,
            y + 36,
            FAINT,
            width - 24,
        )
    return tabs


def draw_preview_tile(viewer: Any, snapshot: dict, mode: str, view: str, frame, box) -> None:
    """Reuse one tile for each camera. Live and captured images are never combined."""
    x, y, width, height = box
    if mode != "depth":
        if mode == "measurement":
            frame = (snapshot.get("measurement") or {}).get("images", {}).get(view)
        if frame is not None:
            _blit(viewer, frame, box, smooth=True)
        else:
            _text(
                viewer,
                "Waiting for captured sample" if mode == "measurement" else "Waiting for camera",
                x + 4,
                y + height // 2,
                FAINT,
                width - 8,
            )
        return

    pygame, screen = viewer._pygame, viewer._screen
    data = snapshot.get("views", {}).get(view, {})
    received = data.get("received_monotonic_s")
    age = max(0.0, time.monotonic() - received) if received is not None else None
    stale = age is not None and age > snapshot["stale_s"]
    error = data.get("error")
    age_label = f"{age:.1f}s old" if age is not None else "waiting"
    _text(
        viewer,
        f"eye {data.get('eye', '-')} | {age_label}" + (" STALE" if stale else ""),
        x + 4,
        y + 6,
        _AMBER if stale or error else FG,
        width - 8,
    )
    rgb, depth = data.get("rgb"), data.get("depth_m")
    hover = "Hover for Z (mm)"
    if rgb is not None:
        rect = _blit(viewer, rgb, (x, y + 26, width, height - 70), dim=stale or bool(error))
        mouse = pygame.mouse.get_pos()
        if depth is not None and rect.collidepoint(mouse):
            col = min(depth.shape[1] - 1, int((mouse[0] - rect.x) * depth.shape[1] / rect.width))
            row = min(depth.shape[0] - 1, int((mouse[1] - rect.y) * depth.shape[0] / rect.height))
            value = float(depth[row, col])
            hover = f"Z {value * 1000:.1f} mm" if np.isfinite(value) and value > 0 else "Z UNKNOWN"
            if stale or error:
                hover = "OLD " + hover
            pygame.draw.circle(screen, (255, 255, 255), mouse, 4, 1)
        _text(
            viewer,
            f"valid {data['valid_fraction']:.0%} | {hover}",
            x + 4,
            y + height - 37,
            max_width=width - 8,
        )
    else:
        _text(
            viewer,
            "Waiting for a synchronized stereo pair",
            x + 4,
            y + height // 2,
            FAINT,
            width - 8,
        )
    _text(
        viewer,
        error
        or ("Display is behind capture time" if stale else "Z: distance along camera optical axis"),
        x + 4,
        y + height - 17,
        _AMBER if error or stale else FAINT,
        width - 8,
    )


def draw_measurement_summary(
    viewer: Any,
    snapshot: dict,
    y: int,
    width: int,
    *,
    tile: int = 352,
    gap: int = 10,
    margin: int = 12,
) -> None:
    """Keep numeric evidence and its capture age visible in every display mode."""
    pygame, screen = viewer._pygame, viewer._screen
    pygame.draw.rect(screen, BG_HEADER, (0, y, width, SUMMARY_HEIGHT))
    pygame.draw.line(screen, RULE_C, (0, y), (width, y))
    measured = snapshot.get("measurement")
    if measured is None:
        _text(
            viewer,
            "DECISION MEASUREMENT | waiting for GPT surface points",
            margin,
            y + 6,
            MUT,
            width - 24,
        )
        return
    _text(
        viewer,
        _sample_label(measured) + " | Captured values; use Decision sample to inspect points",
        margin,
        y + 6,
        FG,
        width - 24,
    )
    record = measured["record"]
    for idx, view in enumerate(VIEWS):
        x = margin + idx * (tile + gap)
        lines = measurement_lines(record, view)
        if record.get("error"):
            lines = ["Measurement unavailable", record["error"]]
        for line_idx, line in enumerate(lines):
            _text(
                viewer,
                line,
                x + 4,
                y + 30 + line_idx * 16,
                _AMBER if record.get("error") else MUT,
                tile - 8,
            )
