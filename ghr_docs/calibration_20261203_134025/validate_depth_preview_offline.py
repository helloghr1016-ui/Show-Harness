"""Local acceptance replay: archived camera images, real depth model, no hardware/API."""

from __future__ import annotations

import json
import os
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from core.config import load_yaml
from core.linker.camera_calibration import load_observation_bundle
from core.linker.stereo_depth import CalibratedDepth, DepthConfig, policy_image
from core.ui.live_view import LiveView
from scripts.linker.compare_stereo_backends import archived_pair_skew_s

ARCHIVE = Path(
    "/home/evolabs/luban_framework/src/perception/tools/calibration/"
    "joint_calibration_sessions/cam2joint_20261203_134025_evolabs-lerobot"
)
OUTPUT = Path(__file__).resolve().parent


class ArchiveReplay:
    """Synthetic transport clocks around preserved, explicitly identified archive pairs."""

    def __init__(self, pairs):
        self.pairs = pairs
        self.closed = False

    def peek(self, view, previous_stamp=None):
        now = time.monotonic()
        stamp = time.monotonic_ns()
        return {
            "images": self.pairs[view],
            "metadata": {
                "source_stamp_ns": [stamp, stamp],
                "received_monotonic_s": [now, now],
            },
        }, None

    def close(self):
        self.closed = True


def main():
    os.environ["SDL_VIDEODRIVER"] = "dummy"
    os.environ["SDL_AUDIODRIVER"] = "dummy"
    config = DepthConfig.from_dict(
        load_yaml(ROOT / "configs/robot_linker_pick_place_depth.yaml")["calibrated_depth"]
    )
    assert config.matcher == "foundation_stereo" and config.preview_enabled
    provider = CalibratedDepth(config)
    viewer = LiveView(always_on_top=False)
    report = {
        "scope": "offline archived board replay with synthetic transport clocks; no live sensors, hardware or GPT",
        "calibration_digest": provider.bundle.digest,
        "matcher": config.matcher,
        "compute_width": config.compute_width,
        "preview_target_sweeps_per_s": config.preview_fps,
        "selected_archive_pairs": {},
    }
    pairs, frames, timings = {}, {}, []
    timing_lock = threading.Lock()
    screenshot_requested, screenshot_saved = threading.Event(), threading.Event()
    rendered = []
    process = preview_thread = source = None
    try:
        for view in provider.routing:
            role = "head" if view == "agentview" else view
            for path in sorted((ARCHIVE / "frames" / role).glob("*/frame.npz")):
                observation = load_observation_bundle(path)
                skew = archived_pair_skew_s(observation)
                if (
                    observation["metadata"]["accepted"]
                    and skew is not None
                    and skew <= config.max_pair_skew_s
                ):
                    break
            else:
                raise ValueError(f"No synchronized archived pair for {view}")
            pairs[view] = tuple(
                cv2.cvtColor(cv2.imread(str(path.parent / f"{eye}.png")), cv2.COLOR_BGR2RGB)
                for eye in ("left", "right")
            )
            route = provider.routing[view]
            frames[view], _ = policy_image(
                pairs[view][route["eye"]],
                rotate_180=route["rotate_180"],
                size_wh=(640, 394 if view == "agentview" else 400),
                resolution=256,
            )
            report["selected_archive_pairs"][view] = {
                "path": str(path),
                "pair_skew_s": skew,
                "physical_eye": route["eye"],
                "rotation_degrees": 180 if route["rotate_180"] else 0,
                "archived_headers": observation["metadata"]["image_headers"],
            }
            matcher = provider.matchers[view]
            original_compute = matcher.compute

            def timed_compute(images, view=view, compute=original_compute):
                start = time.monotonic()
                result = compute(images)
                with timing_lock:
                    timings.append(
                        {
                            "view": view,
                            "thread": threading.current_thread().name,
                            "start": start,
                            "elapsed_s": time.monotonic() - start,
                        }
                    )
                return result

            matcher.compute = timed_compute
        started = time.monotonic()
        print("Loading configured FoundationStereo worker...", flush=True)
        provider.prepare()
        report["model_startup_s"] = time.monotonic() - started
        report["backend_info"] = provider.disparity_backend.info
        process = provider.disparity_backend.process
        source = ArchiveReplay(pairs)
        provider.source = source
        original_render = viewer._render

        def capture_render(rgb_frames, status):
            original_render(rgb_frames, status)
            rendered.append(time.monotonic())
            if viewer.active and screenshot_requested.is_set() and not screenshot_saved.is_set():
                viewer._pygame.image.save(
                    viewer._screen, str(OUTPUT / "depth_dashboard_archive_20261204.png")
                )
                screenshot_saved.set()

        viewer._render = capture_render
        provider.start_preview(lambda: viewer.active)
        preview_thread = provider.preview.thread
        viewer.start_stream(lambda: frames, depth_source=provider.preview_snapshot)
        viewer.show_dual(
            step=0,
            arms={},
            task="OFFLINE ARCHIVE REPLAY - calibration board, no robot control",
            phase="OFFLINE REPLAY",
            reason="Real model depth; archived images; no GPT surface measurement.",
        )
        print("Streaming all three depth maps with the real model...", flush=True)
        deadline = time.monotonic() + 45
        control_checked = False
        while time.monotonic() < deadline:
            snapshot = provider.preview_snapshot()
            if not viewer.active:
                raise RuntimeError("Preview window disabled while replaying")
            errors = {view: value["error"] for view, value in snapshot["views"].items() if value.get("error")}
            if errors:
                raise RuntimeError(f"Depth preview errors: {errors}")
            if len(snapshot["views"]) == 3 and not control_checked:
                started = time.monotonic()
                measured = provider.compute_depth("agentview", pairs["agentview"])
                assert any(np.isfinite(depth).any() for depth in measured)
                assert provider.disparity_backend.process is process
                report["foreground_call_including_wait_s"] = time.monotonic() - started
                control_checked = True
            with timing_lock:
                counts = {
                    view: sum(t["view"] == view and t["thread"] == "depth-preview" for t in timings)
                    for view in pairs
                }
            if control_checked and all(count >= 3 for count in counts.values()):
                screenshot_requested.set()
                if screenshot_saved.wait(2):
                    break
            time.sleep(0.02)
        else:
            raise TimeoutError("Three-camera preview failed to complete three updates per camera")
        report["preview"] = {
            view: {
                "completed_updates": counts[view],
                "valid_fraction": value["valid_fraction"],
                "physical_eye": value["eye"],
                "shape_hw": list(value["depth_m"].shape),
            }
            for view, value in snapshot["views"].items()
        }
        assert all(value["valid_fraction"] > 0 for value in report["preview"].values())
        report["same_model_process_for_preview_and_control"] = provider.disparity_backend.process is process
        report["rendered_frames"] = len(rendered)
        report["render_rate_hz"] = (len(rendered) - 1) / (rendered[-1] - rendered[0])
        report["passed"] = True
    except BaseException as exc:
        report["passed"] = False
        report["error"] = str(exc)
        raise
    finally:
        viewer.close()
        provider.close()
        report["cleanup"] = {
            "preview_thread_stopped": preview_thread is None or not preview_thread.is_alive(),
            "model_process_reaped": process is None or process.poll() is not None,
            "source_closed": source is None or source.closed,
        }
        report["timings"] = timings
        (OUTPUT / "depth_preview_offline_20261204.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n"
        )
    assert all(report["cleanup"].values())
    print(
        json.dumps(
            {
                key: report[key]
                for key in ("passed", "preview", "model_startup_s", "render_rate_hz", "cleanup")
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
