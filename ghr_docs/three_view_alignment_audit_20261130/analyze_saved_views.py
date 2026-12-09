"""Offline inspection of saved camera/action pairs; never connects to hardware."""
from pathlib import Path
import json
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
RUNS = ROOT / "rollouts/real/Relay-CoT-dual/1130/task_0"
sys.path.insert(0, str(ROOT))
from plugins.ego import EgoPlugin
from plugins.wrist_frame import WristFramePlugin

cv2.setNumThreads(1)
FONT = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 16)
SMALL = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 14)


def records(run):
    return [json.loads(line) for line in (RUNS / run / "steps.jsonl").read_text().splitlines()]


def frame(run, index, view):
    category = "agentview" if view == "front" else "wrist"
    image = cv2.imread(str(RUNS / run / "images" / category / f"{index:04d}.png"))
    if view != "front":
        offset = 0 if view == "left" else 256
        image = image[:, offset:offset + 256]
    return image


def pil_image(bgr):
    return Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))


def yellow_center(image):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array([18, 110, 90]), np.array([38, 255, 255]))
    mask[:, :100] = 0
    n, labels, stats, centers = cv2.connectedComponentsWithStats(mask)
    k = max(range(1, n), key=lambda k: stats[k, 4])
    return centers[k].tolist()


def track_target(run, index, side, roi):
    images = [frame(run, k, side) for k in (index, index + 1)]
    gray = [cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) for image in images]
    mask = np.zeros_like(gray[0])
    x1, y1, x2, y2 = roi
    mask[y1:y2, x1:x2] = 255
    p = cv2.goodFeaturesToTrack(gray[0], 50, .003, 4, mask=mask)
    q, status, error = cv2.calcOpticalFlowPyrLK(
        gray[0], gray[1], p, None, winSize=(17, 17), maxLevel=2)
    back, status2, _ = cv2.calcOpticalFlowPyrLK(
        gray[1], gray[0], q, None, winSize=(17, 17), maxLevel=2)
    good = ((status[:, 0] > 0) & (status2[:, 0] > 0)
            & (np.linalg.norm(back[:, 0] - p[:, 0], axis=1) < .8)
            & (error[:, 0] < 15) & (np.linalg.norm((q - p)[:, 0], axis=1) > 1))
    p, q = p[:, 0][good], q[:, 0][good]
    rows = records(run)
    return {
        "run": run, "index": index, "side": side, "action": rows[index][side]["act"],
        "roi": roi, "feature_count": len(p),
        "median_duv_px": np.median(q - p, axis=0).astype(float).tolist(),
        "before_features": p.tolist(), "after_features": q.tolist(),
        "last_eef_before_m": rows[index - 1][side]["eef"],
        "eef_after_m": rows[index][side]["eef"],
    }


def pair_canvas(items, filename, mode):
    canvas = Image.new("RGB", (1024, 450 * len(items)), (22, 26, 32))
    draw = ImageDraw.Draw(canvas)
    for row, item in enumerate(items):
        run, index = item["run"], item["index"]
        side = item.get("side", "front")
        after = item.get("after_index", index + 1)
        title = f'{run} | {side.upper()} | step {index}: {item["action"]}'
        draw.text((20, row * 450 + 8), title, font=FONT, fill="white")
        for col, idx in enumerate((index, after)):
            image = frame(run, idx, side)
            if mode == "flow":
                points = item["before_features"] if col == 0 else item["after_features"]
                for u, v in points:
                    cv2.circle(image, (round(u), round(v)), 1, (60, 60, 255), -1)
                subtitle = f'{"BEFORE" if col == 0 else "AFTER"}: frame {idx:04d}'
                if col == 1:
                    du, dv = item["median_duv_px"]
                    subtitle += f" | target du={du:+.1f}, dv={dv:+.1f} px"
            elif mode == "front":
                u, v = yellow_center(image)
                cv2.drawMarker(image, (round(u), round(v)), (60, 60, 255),
                               cv2.MARKER_CROSS, 6, 1)
                subtitle = f'frame {idx:04d} | fruit ({u:.1f}, {v:.1f}) px'
            else:
                subtitle = f'{"BEFORE" if col == 0 else "AFTER"}: frame {idx:04d}'
            draw.text((col * 512 + 20, row * 450 + 36), subtitle, font=SMALL, fill="white")
            canvas.paste(pil_image(image).resize((384, 384)), (col * 512 + 64, row * 450 + 62))
    canvas.save(OUT / filename)


specs = [
    ("11-15-35", 1, "left", (25, 108, 125, 198)),
    ("11-15-35", 1, "right", (193, 120, 254, 198)),
    ("11-15-35", 5, "left", (5, 110, 110, 195)),
    ("11-15-35", 34, "left", (5, 135, 115, 198)),
    ("14-44-47", 1, "right", (130, 145, 235, 203)),
    ("15-30-33", 1, "right", (120, 128, 165, 175)),
]
flows = [track_target(*spec) for spec in specs]
pair_canvas(flows[:2] + flows[-2:], "wrist_motion_examples.png", "flow")

front = []
rows = records("14-44-47")
for start, end in [(35, 36), (59, 63), (44, 45), (52, 55), (55, 58), (58, 59)]:
    centers = [yellow_center(frame("14-44-47", i, "front")) for i in (start, end)]
    front.append({
        "run": "14-44-47", "index": start, "after_index": end,
        "action": rows[start]["right"]["act"], "steps": list(range(start, end)),
        "last_eef_before_m": rows[start - 1]["right"]["eef"],
        "eef_after_m": rows[end - 1]["right"]["eef"],
        "centers_uv_px": centers,
        "delta_uv_px": (np.array(centers[1]) - centers[0]).tolist(),
    })
pair_canvas(front[2:], "front_lateral_and_height.png", "front")

rotations = []
for i in (65, 79):
    record = rows[i]["right"]
    rotations.append({"run": "14-44-47", "index": i, "side": "right",
                      **{k: record[k] for k in ("requested_rotation_deg", "travelled_rotation_deg",
                                                "rotation_axis_world")},
                      "action": record["act"]})
pair_canvas(rotations, "wrist_rotation_examples.png", "rotation")

overview = Image.new("RGB", (1152, 840), (22, 26, 32))
draw = ImageDraw.Draw(overview)
for row, run in enumerate(("11-15-35", "15-30-33")):
    for col, view in enumerate(("front", "left", "right")):
        draw.text((col * 384 + 8, row * 420 + 8), f"{run} #0000 {view.upper()}",
                  font=FONT, fill="white")
        overview.paste(pil_image(frame(run, 0, view)).resize((384, 384)),
                       (col * 384, row * 420 + 36))
overview.save(OUT / "three_view_overview.png")

prompt = (ROOT / "prompts/controller_dual.txt").read_text()
base = EgoPlugin(True).apply(WristFramePlugin(False).apply(prompt))
wrist = EgoPlugin(True).apply(WristFramePlugin(True).apply(prompt))
checks = {
    "active_base_front_rules": [s for s in base.splitlines() if "TARGET closer to image" in s],
    "alternative_wrist_front_rules": [s for s in wrist.splitlines() if "TARGET closer to image" in s],
    "alternative_wrist_heading_intro_present": "Moves follow the GRIPPER HEADING" in wrist,
    "alternative_wrist_unchanged_image_rule_count": wrist.count("TARGET closer to image"),
}
cloth_images = [cv2.cvtColor(frame("11-15-35", i, "front"), cv2.COLOR_BGR2GRAY) for i in (1, 2)]
cloth_mask = np.zeros_like(cloth_images[0])
cloth_mask[65:195, 20:240] = 255
p = cv2.goodFeaturesToTrack(cloth_images[0], 100, .01, 5, mask=cloth_mask)
q, status, error = cv2.calcOpticalFlowPyrLK(
    *cloth_images, p, None, winSize=(15, 15), maxLevel=2)
good = (status[:, 0] > 0) & (error[:, 0] < 15)
cloth_delta = (q - p)[:, 0][good]
cloth_check = {"run": "11-15-35", "frames": [1, 2], "feature_count": len(cloth_delta),
               "median_duv_px": np.median(cloth_delta, axis=0).astype(float).tolist(),
               "median_displacement_px": float(np.median(np.linalg.norm(cloth_delta, axis=1)))}
(OUT / "measurements.json").write_text(json.dumps({
    "scope": "Saved 256x256 observations; no robot access. Pixel u right, v down.",
    "method": "Wrist: manually selected target ROI, LK feature tracking, backward error <0.8px, "
              "photometric error <15, displacement >1px; componentwise medians. Local appearance "
              "measurements, not global camera calibration. Front: visible yellow component centroid.",
    "wrists": flows, "front": front, "rotations": rotations, "prompt_checks": checks,
    "cloth_stationary_cross_check": cloth_check,
}, indent=2) + "\n")
for item in flows:
    print(item["run"], item["index"], item["side"], item["action"],
          item["feature_count"], np.round(item["median_duv_px"], 2).tolist())
print(json.dumps(checks, indent=2))
