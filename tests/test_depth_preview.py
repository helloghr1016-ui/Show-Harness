"""Preview geometry, provenance, scheduling and GUI; no hardware, GPU or model calls."""

import threading
import time
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from core.linker.depth_preview import (
    VIEWS,
    DepthInferenceGate,
    DepthPreview,
    colorize_depth,
    measurement_preview,
    preview_frame,
)
from core.linker.stereo_depth import CalibratedDepth, DepthConfig, DepthScene
from core.linker.stereo_source import RosStereoSource
from core.ui.depth_panel import SUMMARY_HEIGHT, TOOLBAR_HEIGHT, measurement_lines
from core.ui.live_view import LiveView
from tests.test_calibrated_depth import configured_export, evidence, settings
from tests.test_visual_grasp_recovery import reply, runner_for


def sample_pair(now=None):
    now = time.monotonic() if now is None else now
    return {
        "images": (np.zeros((2, 3, 3), np.uint8), np.ones((2, 3, 3), np.uint8)),
        "metadata": {"source_stamp_ns": [100, 101], "received_monotonic_s": [now - 0.1, now]},
    }


def test_fixed_metric_colors_and_unknowns_are_not_zero_distance():
    near, far = 0.12, 1.2
    a = np.array([[near, 0.6, far, np.nan, np.inf, 0.0]])
    rgb = colorize_depth(a, near, far)
    np.testing.assert_array_equal(rgb[0, 3:], 0)
    assert rgb[0, 0, 0] > rgb[0, 0, 2]  # Near is warm; far is blue.
    assert rgb[0, 2, 2] > rgb[0, 2, 0]
    np.testing.assert_array_equal(rgb[0, 1], colorize_depth(np.array([[0.6]]), near, far)[0, 0])


@pytest.mark.parametrize("eye", [0, 1])
@pytest.mark.parametrize("rotation", [False, True])
def test_preview_uses_correct_eye_rotation_and_oldest_receipt(eye, rotation):
    depths = [np.array([[0.2, 0.3], [0.4, np.nan]]), np.array([[0.6, 0.7], [0.8, 0.9]])]
    route = {"eye": eye, "rotate_180": rotation}
    result = preview_frame(depths, route, sample_pair(10)["metadata"], settings())
    expected = depths[eye][::-1, ::-1] if rotation else depths[eye]
    np.testing.assert_array_equal(result["depth_m"], expected)
    assert result["received_monotonic_s"] == 9.9
    assert result["valid_fraction"] == (0.75 if eye == 0 else 1.0)
    assert not np.shares_memory(result["depth_m"], depths[eye])


def test_preview_peek_never_consumes_control_frames(monkeypatch):
    monkeypatch.setattr("core.linker.stereo_source.time.monotonic", lambda: 10.0)
    msg = SimpleNamespace(encoding="rgb8", width=3, height=2, step=9, data=bytes(18))
    sample = SimpleNamespace(value=msg, source_stamp_ns=100, recv_monotonic=9.9)
    source = RosStereoSource(settings(), {"agentview": {}})
    source.caches = {"agentview": [SimpleNamespace(get=lambda: sample, name=str(i)) for i in range(2)]}
    source.previous = {"agentview": 99}
    pair, error = source.peek("agentview")
    assert pair is not None and error is None
    assert source.previous == {"agentview": 99}
    captured, errors = source.capture()
    assert captured["agentview"]["metadata"] == pair["metadata"] and not errors
    assert source.peek("agentview")[0] is not None  # Control consumption is independent.
    assert source.peek("agentview", previous_stamp=100)[0] is None
    sample.recv_monotonic = 9.0
    assert "stale" in source.peek("agentview")[1]


def test_controller_waits_for_only_inflight_preview_and_queued_control_has_priority():
    gate = DepthInferenceGate()
    attempted, acquired = threading.Event(), threading.Event()

    def control():
        attempted.set()
        with gate.use():
            acquired.set()

    with gate.use(background=True) as ok:
        assert ok
        worker = threading.Thread(target=control)
        worker.start()
        assert attempted.wait(1)
        assert not acquired.wait(0.02)
        with gate.use(background=True) as other:
            assert not other
    assert acquired.wait(1)
    worker.join(1)
    # Even with an idle matcher, a queued controller cannot be overtaken.
    with gate.condition:
        gate.waiting = 1
    with gate.use(background=True) as other:
        assert not other
    with gate.condition:
        gate.waiting = 0
    with gate.use(background=True) as other:
        assert other


def test_preview_errors_keep_original_timestamp_and_yield_to_control():
    pair = sample_pair(10)
    matcher = SimpleNamespace(compute=Mock(return_value=[np.full((2, 3), 0.4)] * 2))
    provider = SimpleNamespace(
        config=settings(),
        inference_gate=DepthInferenceGate(),
        source=SimpleNamespace(peek=Mock(return_value=(pair, None))),
        matchers={"agentview": matcher},
        routing={"agentview": {"eye": 0, "rotate_180": False}},
    )
    preview = DepthPreview(provider, lambda: True)
    with provider.inference_gate.use():
        preview._update("agentview")
    matcher.compute.assert_not_called()
    preview._update("agentview")
    first = preview.snapshot()["views"]["agentview"]
    provider.source.peek.return_value = (None, "stereo frames are stale")
    preview._update("agentview")
    later = preview.snapshot()["views"]["agentview"]
    assert later["received_monotonic_s"] == first["received_monotonic_s"]
    assert later["rgb"] is first["rgb"] and "stale" in later["error"]
    assert preview.previous == {"agentview": 101}
    assert matcher.compute.call_count == 1


def test_model_points_only_annotate_a_copy_of_their_captured_policy_images():
    frames = {view: np.zeros((256, 256, 3), np.uint8) for view in VIEWS}
    record = evidence(-0.04)
    record["grounding"] = {
        "right": {
            "front_target": {"visible": True, "uv": [0.25, 0.5]},
            "wrist_fingers": {"visible": True, "uv": [0.75, 0.5]},
            "wrist_target": {"visible": False, "uv": [0, 0]},
        }
    }
    preview = measurement_preview(record, frames, 10)
    assert not any(frame.any() for frame in frames.values())
    assert preview["images"]["agentview"][120:136, 55:75].any()
    assert preview["images"]["wrist_right"][120:136, 183:199].any()
    assert not preview["images"]["wrist_left"].any()
    assert preview["captured_at"] == 10
    assert "R H +40.0 mm" in measurement_lines(record, "agentview")
    assert "T UNKNOWN" in measurement_lines(record, "wrist_right")


def test_grounding_publishes_to_viewer_before_returning_decision():
    runner, _, _ = runner_for([reply("MV_DOWN")])
    observed = runner.session.get_observation
    publisher = Mock()
    scene = SimpleNamespace(
        provider=SimpleNamespace(config=settings()), metadata={}, publish_evidence=publisher
    )
    runner.session.get_observation = lambda: {**observed(), "depth_scene": scene}
    record = evidence(-0.04)
    runner.agent.depth_grounder = Mock(return_value=record)
    runner.run()
    assert publisher.call_args.args[0] == record
    assert set(publisher.call_args.args[1]) == set(VIEWS)


def test_preview_disabled_never_starts_a_thread_and_display_failure_cannot_break_measurement(tmp_path):
    provider = CalibratedDepth(configured_export(tmp_path))
    provider.config = settings(preview_enabled=False)
    provider.source = SimpleNamespace()
    provider.start_preview(lambda: True)
    assert provider.preview is None and provider.preview_snapshot() is None
    provider.preview = SimpleNamespace(publish_measurement=Mock(side_effect=ValueError("bad display")))
    scene = DepthScene(provider, {}, {}, {})
    scene.publish_evidence({}, {})  # Optional display is isolated from control.


def test_closed_window_stops_background_work_before_source_shutdown(tmp_path):
    provider = CalibratedDepth(configured_export(tmp_path))
    provider.source = SimpleNamespace(peek=Mock(), close=Mock())
    source = provider.source
    provider.start_preview(lambda: False)
    preview = provider.preview
    provider.close()
    assert not preview.thread.is_alive()
    source.peek.assert_not_called()
    source.close.assert_called_once()
    assert provider.preview is None and provider.source is None


@pytest.mark.parametrize(
    "change",
    [
        {"preview_enabled": "yes"},
        {"preview_fps": 0},
        {"preview_fps": 6},
        {"preview_fps": True},
        {"preview_fps": float("nan")},
    ],
)
def test_invalid_preview_config_fails_before_connection(change):
    with pytest.raises(ValueError):
        DepthConfig.from_dict(
            {"enabled": True, "export_dir": "x", "validation_path": "x", "camera_profile": "x", **change}
        )


def test_depth_dashboard_renders_with_unknown_stale_and_measured_frames(monkeypatch, tmp_path):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    pygame = pytest.importorskip("pygame")
    viewer = LiveView(always_on_top=False)
    frames = {view: np.full((256, 256, 3), 60, np.uint8) for view in VIEWS}
    depths = [np.linspace(0.12, 1.2, 640 * 400).reshape(400, 640)] * 2
    depth = preview_frame(depths, {"eye": 0, "rotate_180": False}, sample_pair()["metadata"], settings())
    captured_frames = {view: np.full_like(frame, 20) for view, frame in frames.items()}
    measurement = measurement_preview(evidence(-0.04), captured_frames, time.monotonic() - 12)
    measurement["sequence"] = 1
    snapshot = {
        "near_m": 0.12,
        "far_m": 1.2,
        "method": "foundation_stereo",
        "stale_s": 2,
        "measurement": measurement,
        "views": {
            "agentview": depth,
            "wrist_right": {
                **depth,
                "received_monotonic_s": time.monotonic() - 10,
                "error": "stereo frames are stale",
            },
        },
    }
    try:
        assert viewer._ensure_ui()
        status = {"step": 1, "depth_preview": snapshot}
        viewer._render_dual(frames, status)
        size = (1100, 542 + TOOLBAR_HEIGHT + SUMMARY_HEIGHT)
        assert viewer.active and viewer._size == size
        center = (550, 82 + TOOLBAR_HEIGHT + 176)
        assert viewer._screen.get_at(center)[:3] == (60, 60, 60)

        # Mouse tabs must not enter the manual-control keyboard path. Depth uses
        # its own rectified images; sample mode uses the captured, annotated copy.
        viewer.key_handler = Mock()
        viewer._text = Mock(wraps=viewer._text)
        monkeypatch.setattr(pygame.mouse, "get_pos", lambda: (912, center[1]))
        for mode in ("depth", "measurement", "rgb"):
            pygame.event.post(pygame.event.Event(
                pygame.MOUSEBUTTONDOWN, button=1, pos=viewer._preview_tabs[mode].center
            ))
            viewer._render_dual(frames, status)
            assert viewer.active and viewer._size == size
            if mode == "depth":
                lines = [call.args[0] for call in viewer._text.call_args_list]
                assert any("STALE" in line for line in lines)
                assert any("OLD Z" in line for line in lines)
            else:
                expected = (20, 20, 20) if mode == "measurement" else (60, 60, 60)
                assert viewer._screen.get_at(center)[:3] == expected
            pygame.image.save(viewer._screen, str(tmp_path / f"depth_dashboard_{mode}.png"))
        viewer.key_handler.assert_not_called()
        pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_SPACE))
        viewer._render_dual(frames, status)
        viewer.key_handler.assert_called_once_with(pygame.K_SPACE)

        # Startup without a measurement and an RGB-only run remain usable.
        snapshot["measurement"] = None
        pygame.event.post(pygame.event.Event(
            pygame.MOUSEBUTTONDOWN, button=1, pos=viewer._preview_tabs["measurement"].center
        ))
        viewer._render_dual(frames, status)
        assert viewer.active
        viewer._render_dual(frames, {})
        assert viewer.active and viewer._size == (1100, 542) and not viewer._preview_tabs
        assert viewer._screen.get_at((550, 82 + 176))[:3] == (60, 60, 60)
    finally:
        viewer.close()
