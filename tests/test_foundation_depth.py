"""FoundationStereo integration without a GPU, external weights or hardware."""

import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from core.linker.dual_session import DualLinkerSession
from core.linker.foundation_depth import FoundationDisparity
from core.linker.stereo_depth import DepthConfig, DepthScene, StereoMatcher
from scripts.linker.compare_stereo_backends import archived_pair_skew_s
from scripts.linker.foundation_depth_worker import infer_pair
from tests.test_calibrated_depth import calibration, settings


def worker_config(tmp_path, body=""):
    source = tmp_path / "source"
    (source / "core").mkdir(parents=True)
    (source / "core/__init__.py").write_text("")
    (source / "core/foundation_stereo.py").write_text("WORKER_ONLY = True\n")
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    for filename in ("cfg.yaml", "model_best_bp2.pth", "model.safetensors"):
        (checkpoint / filename).touch()
    module = tmp_path / "fake_stereo.py"
    module.write_text(
        "import numpy as np\nimport sys\nimport time\n"
        "def load_stereo_pytorch(checkpoint, source, valid_iters, hiera):\n"
        "    sys.path.insert(0, source)\n"
        "    from core.foundation_stereo import WORKER_ONLY\n"
        "    assert WORKER_ONLY\n"
        "    print('loading model: diagnostic stdout must not corrupt JSON')\n"
        "    return None, None\n"
        "def run_stereo_pytorch(model, args, left, right, max_edge):\n"
        + (body or "    return np.full(left.shape[:2], 48, np.float32), left.shape[:2]\n")
    )
    return settings(
        matcher="foundation_stereo",
        foundation_python=sys.executable,
        foundation_module=str(module),
        foundation_source=str(source),
        foundation_checkpoint=str(checkpoint),
        foundation_startup_timeout_s=10,
    )


def test_persistent_worker_isolates_core_imports_and_restores_right_disparity(tmp_path):
    backend = FoundationDisparity(worker_config(tmp_path))
    images = [np.zeros((32, 64, 3), np.uint8) for _ in range(2)]
    try:
        dl, dr = backend.compute(images)
        process = backend.process
        root = Path(backend.workspace.name)
        np.testing.assert_array_equal(dl, 48)
        np.testing.assert_array_equal(dr, -48)
        backend.compute(images)
        assert backend.process is process
        assert backend.info["right_eye"] == "mirrored_swapped_pair"
    finally:
        backend.close()
    assert process.poll() is not None and not root.exists()


@pytest.mark.parametrize(
    "body,timeout,reason",
    [
        ("    raise RuntimeError('CUDA out of memory')\n", 5, "CUDA out of memory"),
        ("    time.sleep(2)\n", 0.05, "timed out"),
        ("    return np.ones((1, 1)), (1, 1)\n", 5, "unexpected pixel coordinate"),
    ],
)
def test_worker_failure_is_bounded_latched_and_never_falls_back(tmp_path, body, timeout, reason):
    backend = FoundationDisparity(replace(worker_config(tmp_path, body), foundation_timeout_s=timeout))
    images = [np.zeros((32, 64, 3), np.uint8) for _ in range(2)]
    with pytest.raises(RuntimeError, match=reason):
        backend.compute(images)
    assert backend.process is None and backend.workspace is None
    with pytest.raises(RuntimeError, match=reason):
        backend.compute(images)
    assert backend.process is None


def test_mirrored_swapped_pair_preserves_rgb_and_right_pixel_coordinates():
    left = np.arange(8 * 16 * 3, dtype=np.uint8).reshape(8, 16, 3)
    right = 255 - left
    disparity = np.tile(np.arange(16, dtype=np.float32), (8, 1))
    method = Mock(return_value=(disparity, (8, 16)))
    dl, dr = infer_pair(SimpleNamespace(run_stereo_pytorch=method), None, None, left, right)
    np.testing.assert_array_equal(method.call_args_list[1].args[2], right[:, ::-1])
    np.testing.assert_array_equal(method.call_args_list[1].args[3], left[:, ::-1])
    np.testing.assert_array_equal(dl, disparity)
    np.testing.assert_array_equal(dr, -disparity[:, ::-1])
    assert method.call_args_list[0].kwargs["max_edge"] == 0


def test_learned_disparity_uses_the_same_metric_geometry_and_consistency_filter():
    rng = np.random.default_rng(12)
    images = [rng.integers(0, 255, (480, 640, 3), np.uint8) for _ in range(2)]
    ds = [np.full((480, 640), d, np.float32) for d in (48, -48)]
    backend = SimpleNamespace(compute=Mock(return_value=ds))
    matcher = StereoMatcher(calibration(), settings(matcher="foundation_stereo"), backend)
    depths = matcher.compute(images)
    a = matcher.sample(depths, [320, 240], 0)
    b = matcher.sample(depths, [272, 240], 1)
    assert a["depth_m"] == pytest.approx(0.5)
    np.testing.assert_allclose(a["world_point_m"], b["world_point_m"], atol=1e-6)
    assert backend.compute.call_args.args[0][0].shape == images[0].shape
    ds[1][:] = -40
    assert not np.isfinite(matcher.compute(images)[0]).any()
    ds[0][:] = np.nan
    assert not np.isfinite(matcher.compute(images)[0]).any()


def test_depth_model_failure_is_unknown_at_the_grasp_boundary():
    matcher = SimpleNamespace(compute=Mock(side_effect=RuntimeError("CUDA unavailable")))
    provider = SimpleNamespace(
        matchers={"agentview": matcher}, compute_depth=lambda view, images: matcher.compute(images)
    )
    mapping = {
        "output_shape": [256, 256],
        "padding_xy": [0, 0],
        "content_size_wh": [256, 256],
        "scale_xy": [1, 1],
        "rotation_degrees": 0,
    }
    scene = DepthScene(provider, {"agentview": {"images": (None, None)}}, {"agentview": mapping}, {})
    result = scene.sample("agentview", [0.5, 0.5])
    assert result == {"valid": False, "reason": "CUDA unavailable"}


def test_model_initialization_failure_prevents_robot_connection():
    session = DualLinkerSession.__new__(DualLinkerSession)
    session.config = SimpleNamespace(rig=SimpleNamespace(), use_mock_cameras=False)
    session._resolve_begin_joints = Mock(return_value={})
    session.depth_provider = SimpleNamespace(prepare=Mock(side_effect=RuntimeError("no GPU")))
    session.rig = SimpleNamespace(connect=Mock())
    with pytest.raises(RuntimeError, match="no GPU"):
        session.connect()
    session.rig.connect.assert_not_called()


@pytest.mark.parametrize(
    "change",
    [
        {"matcher": "other"},
        {"matcher": "foundation_stereo"},
        {"foundation_valid_iters": True},
        {"foundation_timeout_s": float("nan")},
    ],
)
def test_invalid_backend_configuration_fails_explicitly(change):
    with pytest.raises(ValueError):
        DepthConfig.from_dict(
            {"enabled": True, "export_dir": "x", "validation_path": "x", "camera_profile": "x", **change}
        )


def test_archived_comparison_detects_pairs_that_runtime_would_reject():
    headers = {eye: {"sec": 1, "nanosec": 0} for eye in ("left", "right")}
    data = {"metadata": {"image_headers": headers}}
    assert archived_pair_skew_s(data) == 0
    headers["right"]["nanosec"] = 36_000_000
    assert archived_pair_skew_s(data) == pytest.approx(0.036)
    del headers["left"]
    assert archived_pair_skew_s(data) is None
