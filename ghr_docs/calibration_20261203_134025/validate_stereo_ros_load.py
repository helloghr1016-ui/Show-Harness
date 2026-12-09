"""Isolated ROS load acceptance with archived stereo, real model, and fake joints.

Run only through ci_run.py + runtime_resources.py compute. No robot/SDK is used.
All publishers use a UUID namespace; archived pixels receive synthetic timestamps.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import sys
import threading
import time
import uuid
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
ARCHIVE = Path(
    "/home/evolabs/luban_framework/src/perception/tools/calibration/"
    "joint_calibration_sessions/cam2joint_20261203_134025_evolabs-lerobot"
)
JOINT_NAMES = {
    "arms": [f"{side}_joint_{i}" for side in ("l", "r") for i in range(7)],
    "hand_left": [f"l_hand_{i}" for i in range(6)],
    "hand_right": [f"r_hand_{i}" for i in range(6)],
}


def publisher(connection, prefix, role, pair_dir, hz):
    """Each camera and the feedback publisher have independent Python/ROS contexts."""
    import rclpy
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Image, JointState

    rclpy.init()
    node = rclpy.create_node("stereo_probe_pub_" + role)
    streams = []
    if pair_dir is None:
        for name, joints in JOINT_NAMES.items():
            msg = JointState(name=joints, position=[0.0] * len(joints))
            pub = node.create_publisher(JointState, prefix + "/joint_states", qos_profile_sensor_data)
            streams.append((name, pub, msg))
    else:
        import cv2

        cv2.setNumThreads(1)
        for eye in ("left", "right"):
            rgb = cv2.cvtColor(cv2.imread(str(Path(pair_dir) / f"{eye}.png")), cv2.COLOR_BGR2RGB)
            msg = Image(height=rgb.shape[0], width=rgb.shape[1], encoding="rgb8", step=rgb.shape[1] * 3)
            msg.data = rgb.tobytes()
            pub = node.create_publisher(
                Image, f"{prefix}/{role}/{eye}_color/image_raw", qos_profile_sensor_data
            )
            streams.append((eye, pub, msg))
    counts = Counter()
    connection.send("ready")
    due = time.monotonic()
    try:
        while True:
            if connection.poll():
                command = connection.recv()
                if command == "stop":
                    break
                connection.send((time.monotonic(), dict(counts)))
            stamp = time.time_ns()
            for name, pub, msg in streams:
                msg.header.stamp.sec, msg.header.stamp.nanosec = divmod(stamp, 1_000_000_000)
                pub.publish(msg)
                counts[name] += 1
            due = max(due + 1 / hz, time.monotonic())
            time.sleep(max(0, due - time.monotonic()))
    finally:
        node.destroy_node()
        rclpy.shutdown()
        connection.close()


def snapshot_publishers(publishers):
    for _, connection in publishers.values():
        connection.send("snapshot")
    result = {}
    for name, (_, connection) in publishers.items():
        assert connection.poll(5), f"{name} mock publisher did not respond"
        result[name] = connection.recv()
    return result


def stats(values):
    import numpy as np

    return {
        key: float(value)
        for key, value in zip(("p50", "p95", "p99", "max"), np.percentile(values, [50, 95, 99, 100]))
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=float, default=30)
    parser.add_argument("--image-hz", type=float, default=30)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    assert args.seconds >= 10 and args.image_hz > 0
    assert os.environ.get("LINKER_CI_RUNTIME"), "CI isolation wrapper is required"
    assert os.environ.get("ROS_DOMAIN_ID") == os.environ.get("LINKER_TEST_ROS_DOMAIN_ID") == "89"
    assert os.environ.get("ROS_LOCALHOST_ONLY") == "1"
    os.environ["SDL_VIDEODRIVER"] = "dummy"
    os.environ["SDL_AUDIODRIVER"] = "dummy"

    import cv2
    import numpy as np
    from linker_lerobot.ros2.context import Ros2Context
    from sensor_msgs.msg import JointState

    from core.config import load_yaml
    from core.linker.camera_calibration import load_observation_bundle
    from core.linker.stereo_depth import CalibratedDepth, DepthConfig, policy_image
    from core.ui.live_view import LiveView
    from scripts.linker.compare_stereo_backends import archived_pair_skew_s

    config = DepthConfig.from_dict(
        load_yaml(ROOT / "configs/robot_linker_pick_place_depth.yaml")["calibrated_depth"]
    )
    assert config.matcher == "foundation_stereo" and config.preview_enabled
    provider = CalibratedDepth(config)
    viewer = LiveView(always_on_top=False)
    prefix = "/stereo_load_" + uuid.uuid4().hex
    report = {
        "scope": "isolated real ROS; archived full-resolution pixels with synthetic clocks; fake joints; real FoundationStereo and preview; no hardware/SDK/GPT",
        "ros_domain_id": os.environ["ROS_DOMAIN_ID"],
        "namespace": prefix,
        "requested_image_hz_per_eye": args.image_hz,
        "requested_feedback_hz_per_source": 100,
        "calibration_digest": provider.bundle.digest,
        "opencv_threads": cv2.getNumThreads(),
        "archive": {},
    }
    publishers, frames, timings = {}, {}, []
    process_context = multiprocessing.get_context("spawn")
    context = monitor = preview_thread = receiver = model = workspace = None
    monitor_stop = threading.Event()
    feedback_ages, source_ages, sample_times, gaps, rendered, captures = {}, {}, [], [], [], []
    counts = Counter()
    try:
        for view, route in provider.routing.items():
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
                raise RuntimeError(f"No synchronized archive pair for {view}")
            pair = tuple(
                cv2.cvtColor(cv2.imread(str(path.parent / f"{eye}.png")), cv2.COLOR_BGR2RGB)
                for eye in ("left", "right")
            )
            assert all(image.shape[:2][::-1] == tuple(route["sensor_size_wh"]) for image in pair)
            frames[view], _ = policy_image(
                pair[route["eye"]],
                rotate_180=route["rotate_180"],
                size_wh=(640, 394 if view == "agentview" else 400),
                resolution=256,
            )
            report["archive"][view] = {
                "path": str(path),
                "size_wh": route["sensor_size_wh"],
                "original_skew_s": skew,
            }
            route["source"] = prefix.lstrip("/") + "/" + view
            parent_pipe, child_pipe = process_context.Pipe()
            process = process_context.Process(
                target=publisher, args=(child_pipe, prefix, view, str(path.parent), args.image_hz)
            )
            process.start()
            child_pipe.close()
            publishers[view] = (process, parent_pipe)
            original_compute = provider.matchers[view].compute

            def timed_compute(images, view=view, compute=original_compute):
                start = time.monotonic()
                result = compute(images)
                timings.append(
                    {
                        "view": view,
                        "elapsed_s": time.monotonic() - start,
                        "thread": threading.current_thread().name,
                    }
                )
                if threading.current_thread().name == "depth-preview":
                    counts[view] += 1
                return result

            provider.matchers[view].compute = timed_compute
        parent_pipe, child_pipe = process_context.Pipe()
        process = process_context.Process(target=publisher, args=(child_pipe, prefix, "feedback", None, 100))
        process.start()
        child_pipe.close()
        publishers["feedback"] = (process, parent_pipe)
        for name, (_, connection) in publishers.items():
            assert connection.poll(15), f"{name} mock publisher startup timed out"
            assert connection.recv() == "ready"
        print(
            "Loading real depth model; mock publishers are running on isolated ROS domain 89...", flush=True
        )
        started = time.monotonic()
        provider.prepare()
        report["model_startup_s"] = time.monotonic() - started
        model = provider.disparity_backend.process
        context = Ros2Context.acquire("stereo_load_consumer")
        caches = {}
        sources = {
            "arm_left": "arms",
            "arm_right": "arms",
            "hand_left": "hand_left",
            "hand_right": "hand_right",
        }
        for name, source in sources.items():
            required = set(JOINT_NAMES[source])
            caches[name] = context.subscribe(
                JointState,
                prefix + "/joint_states",
                message_filter=lambda msg, required=required: required.issubset(msg.name),
            )
            feedback_ages[name], source_ages[name] = [], []
        for cache in caches.values():
            assert cache.wait(5) is not None, "Missing mock joint feedback"
        provider.connect()
        receiver = provider.source.process
        workspace = Path(provider.source.workspace.name)
        report["capture_transport"] = dict(provider.source.info)
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            pairs, errors = provider.source.capture()
            if len(pairs) == 3:
                break
        else:
            raise TimeoutError(f"Raw stereo transport did not become ready: {errors}")

        def monitor_feedback():
            while not monitor_stop.is_set():
                now = time.monotonic()
                sample_times.append(now)
                for name, cache in caches.items():
                    sample = cache.get()
                    feedback_ages[name].append(max(0, time.monotonic() - sample.recv_monotonic) * 1000)
                    source_ages[name].append((time.time_ns() - sample.source_stamp_ns) / 1e6)
                gaps.append(context.executor_gap_ms())
                monitor_stop.wait(0.002)

        original_render = viewer._render

        def timed_render(rgb, status):
            original_render(rgb, status)
            rendered.append(time.monotonic())

        viewer._render = timed_render
        before = snapshot_publishers(publishers)
        before_seq = {name: cache.get().seq for name, cache in caches.items()}
        monitor = threading.Thread(target=monitor_feedback, name="feedback-load-monitor")
        monitor.start()
        viewer.start_stream(lambda: frames, depth_source=provider.preview_snapshot)
        viewer.show_dual(
            step=0,
            arms={},
            task="OFFLINE ROS LOAD - no robot control",
            phase="ROS LOAD",
            reason="Mock full-resolution stereo + joint feedback; real depth model.",
        )
        provider.start_preview(lambda: viewer.active)
        preview_thread = provider.preview.thread
        started = time.monotonic()
        next_capture, control_checked = started, False
        print(
            f"Measuring {args.seconds:g} seconds of six raw image streams + 100 Hz joints + depth preview...",
            flush=True,
        )
        while time.monotonic() - started < args.seconds:
            assert viewer.active, "Preview renderer stopped"
            assert all(p.is_alive() for p, _ in publishers.values()), "Mock publisher exited"
            if time.monotonic() >= next_capture:
                pairs, errors = provider.source.capture()
                captures.append({"views": sorted(pairs), "errors": errors})
                next_capture = time.monotonic() + 1
                if not control_checked and len(pairs) == 3 and all(counts[v] >= 2 for v in provider.routing):
                    control_started = time.monotonic()
                    depths = provider.compute_depth("agentview", pairs["agentview"]["images"])
                    assert any(np.isfinite(depth).any() for depth in depths)
                    report["foreground_call_including_wait_s"] = time.monotonic() - control_started
                    control_checked = True
            time.sleep(0.02)
        elapsed = time.monotonic() - started
        after_seq = {name: cache.get().seq for name, cache in caches.items()}
        after = snapshot_publishers(publishers)
        monitor_stop.set()
        monitor.join(3)
        rates = {}
        for name in publishers:
            before_time, before_counts = before[name]
            after_time, after_counts = after[name]
            rates[name] = {
                key: (value - before_counts.get(key, 0)) / (after_time - before_time)
                for key, value in after_counts.items()
            }
        report.update(
            measurement_duration_s=elapsed,
            published_hz=rates,
            feedback_age_ms={name: stats(values) for name, values in feedback_ages.items()},
            feedback_source_age_ms={name: stats(values) for name, values in source_ages.items()},
            executor_gap_ms=stats(gaps),
            monitor_sampling_gap_ms=stats(np.diff(sample_times) * 1000),
            feedback_received_hz={name: (after_seq[name] - before_seq[name]) / elapsed for name in caches},
            captures=captures,
            depth_updates=dict(counts),
            render_rate_hz=(len(rendered) - 1) / (rendered[-1] - rendered[0]),
        )
        depth_snapshot = provider.preview_snapshot()
        report["preview"] = {
            view: {
                "error": data.get("error"),
                "valid_fraction": data.get("valid_fraction"),
                "eye": data.get("eye"),
            }
            for view, data in depth_snapshot["views"].items()
        }
        report["checks"] = {
            "all_publishers_sustained_requested_rate": all(
                rate >= 0.9 * (100 if name == "feedback" else args.image_hz)
                for name, streams in rates.items()
                for rate in streams.values()
            ),
            "feedback_received_at_least_90hz": all(
                rate >= 90 for rate in report["feedback_received_hz"].values()
            ),
            "feedback_age_below_200ms": all(max(values) < 200 for values in feedback_ages.values()),
            "feedback_source_age_below_200ms": all(max(values) < 200 for values in source_ages.values()),
            "executor_gap_below_100ms": max(gaps) < 100,
            "monitor_sampling_gap_below_100ms": bool(max(np.diff(sample_times)) < 0.1),
            "all_views_updated_at_least_three_times": all(counts[view] >= 3 for view in provider.routing),
            "depth_pixels_present_in_all_views": len(report["preview"]) == 3
            and all((data["valid_fraction"] or 0) > 0 for data in report["preview"].values()),
            "at_least_90_percent_complete_captures": sum(len(capture["views"]) == 3 for capture in captures)
            >= 0.9 * len(captures),
            "foreground_and_preview_share_model": control_checked
            and provider.disparity_backend.process is model,
            "raw_receiver_is_separate_process": receiver.pid != os.getpid(),
        }
        report["passed"] = all(report["checks"].values())
        assert report["passed"], report["checks"]
    except BaseException as exc:
        report["passed"] = False
        report["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        monitor_stop.set()
        if monitor is not None:
            monitor.join(3)
        viewer.close()
        provider.close()
        if context is not None:
            context.release()
        for process, connection in publishers.values():
            if process.is_alive():
                connection.send("stop")
            process.join(3)
            if process.is_alive():
                process.terminate()
                process.join(3)
            if process.is_alive():
                process.kill()
                process.join(3)
            connection.close()
        report["cleanup"] = {
            "mock_publishers_reaped": all(not process.is_alive() for process, _ in publishers.values()),
            "preview_thread_stopped": preview_thread is None or not preview_thread.is_alive(),
            "receiver_reaped": receiver is None or receiver.poll() is not None,
            "model_reaped": model is None or model.poll() is not None,
            "slots_removed": workspace is None or not workspace.exists(),
            "ros_context_released": Ros2Context.current() is None,
            "monitor_stopped": monitor is None or not monitor.is_alive(),
        }
        report["timings"] = timings
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    assert all(report["cleanup"].values()), report["cleanup"]
    print(
        json.dumps(
            {
                key: report[key]
                for key in (
                    "passed",
                    "published_hz",
                    "feedback_age_ms",
                    "executor_gap_ms",
                    "depth_updates",
                    "render_rate_hz",
                    "cleanup",
                )
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
