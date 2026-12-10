"""Receiver process isolation and coherent slots, using fake ROS modules only."""

import fcntl
import importlib.util
import os
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from core.linker.stereo_depth import CalibratedDepth
from core.linker.stereo_source import StereoSource
from core.linker.stereo_transport import StereoSlot
from tests.test_calibrated_depth import configured_export, settings


def pair(*, age=0.0, skew_ns=0, value=11):
    stamp = time.monotonic_ns()
    received = time.monotonic() - age
    return {
        "images": (np.full((2, 3, 3), value, np.uint8), np.full((2, 3, 3), value + 1, np.uint8)),
        "metadata": {"source_stamp_ns": [stamp, stamp + skew_ns], "received_monotonic_s": [received] * 2},
    }


def read(slot, **kwargs):
    return slot.read(max_age_s=0.5, max_skew_s=0.005, **kwargs)


def test_eye_frame_satisfies_the_diagnostics_sample_contract():
    from core.linker.stereo_source import StereoEyeCache

    sample = StereoEyeCache("cam").put(b"bytes", 123, received_monotonic=10.0)
    metadata = sample.metadata("cam")
    assert metadata["source"] == "cam" and metadata["source_stamp_ns"] == 123
    assert metadata["receive_monotonic_ns"] == 10_000_000_000
    assert metadata["clock_domain"] == "ros_header_unverified"


def test_capture_drops_a_pair_that_aged_while_waiting_for_a_peer():
    source = StereoSource(
        settings(capture_timeout_s=0.05, max_age_s=0.05),
        {"agentview": {"source": "cam"}, "wrist_left": {"source": "cam"}},
    )
    source.process = SimpleNamespace(poll=lambda: None)
    aged = pair(age=0.04)
    calls = {"n": 0}

    def peek(view, previous):
        if view == "agentview":
            calls["n"] += 1
            return (aged, None) if calls["n"] == 1 else (None, "stereo frames are stale")
        return None, "waiting for both stereo eyes"

    source.peek = peek
    pairs, errors = source.capture()
    assert "agentview" not in pairs
    assert "expired" in errors["agentview"]


def test_raw_image_stamp_is_read_without_deserializing():
    from rclpy.serialization import serialize_message
    from sensor_msgs.msg import Image

    from core.linker.stereo_source import frame_message, image_stamp_ns

    message = Image()
    message.header.stamp.sec, message.header.stamp.nanosec = 12, 345_678_901
    message.header.frame_id = "head"
    message.height, message.width, message.encoding, message.step = 2, 3, "rgb8", 9
    message.data = bytes(range(18))
    raw = serialize_message(message)
    assert image_stamp_ns(raw) == 12_345_678_901
    restored = frame_message(raw)
    assert (restored.height, restored.width, restored.encoding) == (2, 3, "rgb8")
    np.testing.assert_array_equal(np.frombuffer(restored.data, np.uint8), np.arange(18))


def test_slot_preserves_exact_pixels_timestamps_and_independent_copies(tmp_path):
    writer = StereoSlot(tmp_path / "slot", (3, 2), create=True)
    reader = StereoSlot(tmp_path / "slot", (3, 2))
    try:
        assert read(reader)[0] is None
        original = pair()
        assert writer.write(original)
        captured, error = read(reader)
        assert error is None
        np.testing.assert_array_equal(captured["images"], original["images"])
        for key in ("source_stamp_ns", "received_monotonic_s"):
            assert captured["metadata"][key] == original["metadata"][key]
        writer.write(pair(value=22))
        assert captured["images"][0][0, 0, 0] == 11
        assert read(reader)[0]["images"][0][0, 0, 0] == 22
    finally:
        reader.close()
        writer.close()


@pytest.mark.parametrize(
    "changes,reason",
    [({"age": 1}, "stale"), ({"age": -1}, "stale"), ({"skew_ns": 20_000_000}, "unsynchronized")],
)
def test_bad_pair_is_unknown_instead_of_freshened_by_transport(tmp_path, changes, reason):
    slot = StereoSlot(tmp_path / "slot", (3, 2), create=True)
    try:
        slot.write(pair(**changes))
        result, error = read(slot)
        assert result is None and reason in error
    finally:
        slot.close()


def test_slot_never_blocks_or_reads_a_partially_updated_pair(tmp_path):
    writer = StereoSlot(tmp_path / "slot", (3, 2), create=True)
    reader = StereoSlot(tmp_path / "slot", (3, 2))
    try:
        original = pair()
        writer.write(original)
        stamp = max(original["metadata"]["source_stamp_ns"])
        assert "already been used" in read(reader, previous_stamp=stamp)[1]
        fcntl.flock(writer.file, fcntl.LOCK_EX)
        try:
            writer.images[0] = 99
            started = time.monotonic()
            result, error = read(reader)
            assert result is None and "updated" in error
            assert time.monotonic() - started < 0.1
            writer.images[1] = 99
        finally:
            fcntl.flock(writer.file, fcntl.LOCK_UN)
        np.testing.assert_array_equal(read(reader)[0]["images"], np.full((2, 2, 3, 3), 99))
    finally:
        reader.close()
        writer.close()


def test_slot_rejects_wrong_sensor_dimensions(tmp_path):
    slot = StereoSlot(tmp_path / "slot", (3, 2), create=True)
    try:
        wrong = pair()
        wrong["images"] = [np.zeros((3, 2, 3), np.uint8)] * 2
        with pytest.raises(ValueError, match="dimensions"):
            slot.write(wrong)
        assert read(slot)[0] is None
    finally:
        slot.close()


def fake_ros(tmp_path, monkeypatch, routing=None):
    """Only the child sees these packages. No ROS node or hardware can be created."""
    real_package = Path(importlib.util.find_spec("linker_lerobot").origin).resolve().parent
    modules = {
        # The fake package shadows ROS; the perception implementation stays real.
        "linker_lerobot/__init__.py": f"__path__.append({str(real_package)!r})\n",
        "linker_lerobot/ros2/__init__.py": "",
        "linker_lerobot/ros2/latest_cache.py": "class LatestCache:\n    def __init__(self, name): self.name = name\n",
        "sensor_msgs/__init__.py": "",
        "sensor_msgs/msg.py": "class Image: pass\n",
        "linker_lerobot/ros2/context.py": """
import os
import time
from types import SimpleNamespace

class Ros2Context:
    @classmethod
    def acquire(cls, **kwargs):
        assert kwargs['node_name'] == 'linker_stereo_receiver'
        assert kwargs['install_signal_handlers'] is False
        if os.environ.get('STEREO_TEST_START_FAILURE'):
            raise RuntimeError('mock receiver startup failed')
        return cls()

    def subscribe(self, kind, topic, cache, **kwargs):
        def get():
            if os.environ.get('STEREO_TEST_MISSING_PAIR'):
                return None
            value = 11 if '/left_color/' in topic else 22
            msg = SimpleNamespace(encoding='rgb8', width=3, height=2, step=9, data=bytes([value]) * 18)
            return SimpleNamespace(value=msg, source_stamp_ns=(time.monotonic_ns() // 10000000) * 10000000,
                                   recv_monotonic=time.monotonic())
        return SimpleNamespace(name=topic, get=get)

    def image_qos(self, *args, **kwargs): return None
    def unsubscribe(self, cache): pass
    def release(self): pass
""",
    }
    for relative, content in modules.items():
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    # Parent must never acquire a ROS context for stereo reception.
    monkeypatch.setattr(
        "core.linker.stereo_source.RosStereoSource.connect",
        Mock(side_effect=AssertionError("parent ROS subscription")),
    )
    return StereoSource(
        settings(),
        routing or {"agentview": {"source": "test_head", "sensor_size_wh": [3, 2]}},
    )


def test_receiver_subprocess_streams_without_parent_ros_and_reaps_on_close(tmp_path, monkeypatch):
    source = fake_ros(tmp_path, monkeypatch)
    try:
        source.connect()
        process, workspace = source.process, Path(source.workspace.name)
        assert process.pid != os.getpid() and source.info["pid"] == process.pid
        captured, errors = source.capture()
        assert not errors and "agentview" in captured
        np.testing.assert_array_equal(captured["agentview"]["images"][0], np.full((2, 3, 3), 11))
        np.testing.assert_array_equal(captured["agentview"]["images"][1], np.full((2, 3, 3), 22))
        consumed = source.previous.copy()
        assert source.peek("agentview")[0] is not None
        assert source.previous == consumed
        next_pair, errors = source.capture()
        assert not errors
        assert min(next_pair["agentview"]["metadata"]["source_stamp_ns"]) > consumed["agentview"]
    finally:
        source.close()
    assert process.poll() is not None and not workspace.exists()
    source.close()  # Idempotent teardown.


def test_front_view_gets_a_dedicated_receiver_process(tmp_path, monkeypatch):
    source = fake_ros(tmp_path, monkeypatch, routing={
        "agentview": {"source": "test_head", "sensor_size_wh": [3, 2]},
        "wrist_left": {"source": "test_left", "sensor_size_wh": [3, 2]},
    })
    try:
        source.connect()
        assert set(source.processes) == {"agentview", "aux"}
        assert source.view_group == {"agentview": "agentview", "wrist_left": "aux"}
        assert source.info["groups"]["agentview"]["views"] == ["agentview"]
        assert source.info["groups"]["aux"]["views"] == ["wrist_left"]
        assert source.processes["agentview"].pid != source.processes["aux"].pid
        pairs, errors = source.capture()
        assert not errors and set(pairs) == {"agentview", "wrist_left"}
        assert source.slots["agentview"] is not source.slots["wrist_left"]
        processes = dict(source.processes)
    finally:
        source.close()
    assert not source.processes and not source.slots and source.process is None
    assert all(process.poll() is not None for process in processes.values())


def test_capture_can_request_one_view_only(tmp_path, monkeypatch):
    source = fake_ros(tmp_path, monkeypatch)
    try:
        source.connect()
        pairs, errors = source.capture(("agentview",))
        assert not errors and set(pairs) == {"agentview"}
        with pytest.raises(ValueError, match="unknown stereo views"):
            source.capture(("wrist_left",))
    finally:
        source.close()


def test_receiver_death_invalidates_even_a_fresh_slot(tmp_path, monkeypatch):
    source = fake_ros(tmp_path, monkeypatch)
    try:
        source.connect()
        assert source.capture()[0]
        source.process.kill()
        source.process.wait(timeout=3)
        result, reason = source.peek("agentview")
        assert result is None and "not running" in reason
    finally:
        source.close()


def test_receiver_startup_failure_cleans_partial_resources(tmp_path, monkeypatch):
    source = fake_ros(tmp_path, monkeypatch)
    monkeypatch.setenv("STEREO_TEST_START_FAILURE", "1")
    with pytest.raises(RuntimeError, match="mock receiver startup failed"):
        source.connect()
    assert source.process is None and source.workspace is None and not source.slots


def test_missing_stereo_returns_unknown_with_bounded_capture(tmp_path, monkeypatch):
    source = fake_ros(tmp_path, monkeypatch)
    monkeypatch.setenv("STEREO_TEST_MISSING_PAIR", "1")
    source.config = settings(capture_timeout_s=0.03)
    try:
        source.connect()
        started = time.monotonic()
        pairs, errors = source.capture()
        assert not pairs and "waiting" in errors["agentview"]
        assert time.monotonic() - started < 0.5
    finally:
        source.close()


def test_waiting_for_missing_view_does_not_recopy_fresh_full_resolution_frames():
    source = StereoSource(settings(capture_timeout_s=0.04), {"agentview": {}, "wrist_left": {}})
    source.process = SimpleNamespace(poll=lambda: None)
    source.peek = Mock(
        side_effect=lambda view, previous: (pair(), None) if view == "agentview" else (None, "missing")
    )
    captured, errors = source.capture()
    assert "agentview" in captured and errors == {"wrist_left": "missing"}
    assert sum(call.args[0] == "agentview" for call in source.peek.call_args_list) == 1


def test_eye_history_pairs_a_frame_one_eye_temporarily_dropped():
    from core.linker.stereo_source import StereoEyeCache, pair_rejection, synchronized_pair

    now = time.monotonic()
    left, right = StereoEyeCache("left"), StereoEyeCache("right")
    left.put("l1", 1_000_000_000, received_monotonic=now - 0.10)
    right.put("r1", 1_000_000_000, received_monotonic=now - 0.09)
    left.put("l2", 1_033_000_000, received_monotonic=now - 0.05)  # right eye dropped frame 2

    samples, reason = synchronized_pair([left, right], max_age_s=0.5, max_skew_s=0.005)
    assert reason is None
    assert [s.value for s in samples] == ["l1", "r1"]
    # A latest-only cache would hold two different captures and refuse the pair.
    latest = [left.get(), right.get()]
    assert "not synchronized" in pair_rejection(
        latest, now=time.monotonic(), max_age_s=0.5, max_skew_s=0.005
    )


def test_eye_history_never_reuses_a_consumed_or_stale_pair():
    from core.linker.stereo_source import StereoEyeCache, synchronized_pair

    now = time.monotonic()
    left, right = StereoEyeCache("left"), StereoEyeCache("right")
    for cache in (left, right):
        cache.put("frame", 1_000_000_000, received_monotonic=now - 0.10)
    samples, reason = synchronized_pair(
        [left, right], max_age_s=0.5, max_skew_s=0.005, previous_stamp=1_000_000_000
    )
    assert samples is None and "already been used" in reason

    stale_left, stale_right = StereoEyeCache("left"), StereoEyeCache("right")
    for cache in (stale_left, stale_right):
        cache.put("old", 2_000_000_000, received_monotonic=now - 2.0)
    samples, reason = synchronized_pair(
        [stale_left, stale_right], max_age_s=0.5, max_skew_s=0.005
    )
    assert samples is None and "stale" in reason


def test_receiver_requests_the_raw_image_udp_profile(monkeypatch, tmp_path):
    from core.linker import stereo_source

    profile = tmp_path / "udp_images.xml"
    profile.write_text("<dds/>")
    for key in (
        "FASTRTPS_DEFAULT_PROFILES_FILE",
        "FASTDDS_DEFAULT_PROFILES_FILE",
        "FASTDDS_BUILTIN_TRANSPORTS",
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr("linker_lerobot.perception.capture.image_transport_profile", lambda: profile)

    environment = stereo_source.receiver_environment()
    assert environment["FASTRTPS_DEFAULT_PROFILES_FILE"] == str(profile)
    assert environment["FASTDDS_DEFAULT_PROFILES_FILE"] == str(profile)
    assert environment["OMP_NUM_THREADS"] == "1"


def test_receiver_keeps_an_operator_dds_profile(monkeypatch, tmp_path):
    from core.linker import stereo_source

    profile = tmp_path / "operator.xml"
    monkeypatch.setenv("FASTDDS_DEFAULT_PROFILES_FILE", str(profile))
    monkeypatch.delenv("FASTRTPS_DEFAULT_PROFILES_FILE", raising=False)
    monkeypatch.setattr(
        "linker_lerobot.perception.capture.image_transport_profile",
        Mock(side_effect=AssertionError("operator profile must win")),
    )

    environment = stereo_source.receiver_environment()
    assert environment["FASTDDS_DEFAULT_PROFILES_FILE"] == str(profile)
    assert "FASTRTPS_DEFAULT_PROFILES_FILE" not in environment


def test_depth_initialization_limits_opencv_before_hardware_connect(tmp_path, monkeypatch):
    limit_threads = Mock()
    monkeypatch.setattr("core.linker.stereo_depth.cv2.setNumThreads", limit_threads)
    provider = CalibratedDepth(configured_export(tmp_path))
    limit_threads.assert_called_once_with(1)
    assert provider.source is None
    assert provider.routing["agentview"]["sensor_size_wh"] == [640, 480]
