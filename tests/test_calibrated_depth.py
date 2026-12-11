"""Stereo geometry, image provenance and close veto; all sensors and model calls are mocked."""

import json
import threading
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from core.linker.camera_calibration import CalibrationBundle, StereoCalibration
from core.linker.dual_session import DualLinkerSession
from core.linker.stereo_depth import (
    CalibratedDepth,
    DepthConfig,
    DepthScene,
    StereoMatcher,
    policy_image,
    policy_to_raw,
)
from core.linker.stereo_source import RosStereoSource, decode_rgb, pair_rejection
from core.vlm.depth_evidence import depth_action_rejection, measure_depth_evidence
from scripts.linker.audit_camera_calibration import audit
from tests.test_visual_grasp_recovery import reply, runner_for


def settings(**changes):
    return replace(DepthConfig("unused", "unused", "unused"), **changes)


def calibration():
    K = np.array([[400.0, 0, 320], [0, 400, 240], [0, 0, 1]])
    P = np.column_stack((K, np.zeros(3)))
    right = P.copy()
    right[0, 3] = -24
    world = np.diag([1.0, -1, -1, 1])
    return StereoCalibration(
        "agentview",
        (640, 480),
        (K, K.copy()),
        (np.zeros(5), np.zeros(5)),
        (np.eye(3), np.eye(3)),
        (P, right),
        world,
        "calibration_world",
    )


@pytest.mark.parametrize("rotation", [False, True])
def test_pixel_mapping_undoes_sensor_resize_padding_and_rotation(rotation):
    raw = np.zeros((1200, 1920, 3), np.uint8)
    _, mapping = policy_image(raw, rotate_180=rotation, size_wh=(640, 400), resolution=256)
    original = np.array([800.25, 380.75])
    rotated = np.array([1919, 1199]) - original if rotation else original
    policy = (rotated + 0.5) * mapping["scale_xy"] - 0.5 + mapping["padding_xy"]
    np.testing.assert_allclose(policy_to_raw(policy / 255, mapping), original)
    with pytest.raises(ValueError, match="padding"):
        policy_to_raw([0.5, 0.01], mapping)


@pytest.mark.parametrize("point", [[-0.1, 0.5], [float("nan"), 0.5], [1.1, 0.5], [0.5]])
def test_invalid_landmarks_cannot_sample_depth(point):
    _, mapping = policy_image(
        np.zeros((480, 640, 3), np.uint8), rotate_180=False, size_wh=(640, 480), resolution=256
    )
    with pytest.raises(ValueError):
        policy_to_raw(point, mapping)


def test_known_stereo_shift_produces_metric_depth_in_both_eyes():
    rng = np.random.default_rng(51)
    left = rng.integers(0, 255, (480, 640, 3), np.uint8)
    right = np.zeros_like(left)
    right[:, :-48] = left[:, 48:]
    matcher = StereoMatcher(calibration(), settings())
    depths = matcher.compute((left, right))
    a = matcher.sample(depths, [320, 240], 0)
    b = matcher.sample(depths, [272, 240], 1)
    assert a["valid"] and b["valid"]
    assert a["depth_m"] == pytest.approx(0.5, abs=0.003)
    np.testing.assert_allclose(a["world_point_m"], [0, 0, -0.5], atol=0.003)
    np.testing.assert_allclose(b["world_point_m"], a["world_point_m"], atol=0.003)


def test_uniform_or_unmatched_images_cannot_supply_a_height():
    matcher = StereoMatcher(calibration(), settings())
    image = np.full((480, 640, 3), 100, np.uint8)
    depths = matcher.compute((image, image))
    assert not matcher.sample(depths, [320, 240], 0)["valid"]


@pytest.mark.parametrize("change", ["missing_stamp", "stale", "skew", "repeated"])
def test_bad_pair_provenance_is_rejected(change):
    samples = [SimpleNamespace(source_stamp_ns=100_000_000, recv_monotonic=10.0) for _ in range(2)]
    previous = None
    if change == "missing_stamp":
        samples[0].source_stamp_ns = None
    elif change == "stale":
        samples[0].recv_monotonic = 9.0
    elif change == "skew":
        samples[1].source_stamp_ns += 20_000_000
    elif change == "repeated":
        previous = 100_000_000
    assert pair_rejection(samples, now=10.1, max_age_s=0.5, max_skew_s=0.005, previous_stamp=previous)


def test_raw_rgb_decoder_respects_padded_rows_and_bgr_order():
    message = SimpleNamespace(
        encoding="bgr8",
        width=2,
        height=2,
        step=8,
        data=bytes([1, 2, 3, 4, 5, 6, 99, 99, 7, 8, 9, 10, 11, 12, 99, 99]),
    )
    image = decode_rgb(message)
    np.testing.assert_array_equal(image, [[[3, 2, 1], [6, 5, 4]], [[9, 8, 7], [12, 11, 10]]])


def test_scene_missing_pair_does_not_reuse_another_camera_or_zero_depth():
    provider = SimpleNamespace(bundle=SimpleNamespace(digest="test", extrinsic_frame="rectified_left"))
    scene = DepthScene(provider, {}, {}, {"wrist_right": "stale"})
    assert scene.sample("wrist_right", [0.5, 0.5]) == {"valid": False, "reason": "stale"}


def evidence(z, error=0.005):
    return {
        "sides": {
            "right": {"target_minus_fingers_world_m": [0, 0, z], "height_uncertainty_estimate_m": error}
        }
    }


def test_depth_only_vetoes_premature_close_and_never_authorizes_a_motion():
    assert depth_action_rejection("GRASP", "GRASP", evidence(-0.08), "right", 0.025)
    assert depth_action_rejection("GRASP", "GRASP", None, "right", 0.025)
    assert depth_action_rejection("GRASP", "GRASP", evidence(-0.01), "right", 0.025) is None
    for token in ("MV_DOWN", "MV_UP", "DONE", "RELEASE"):
        assert depth_action_rejection(token, "GRASP", evidence(-0.08), "right", 0.025) is None


@pytest.mark.parametrize("side", ["left", "right"])
def test_model_grounding_is_measured_on_the_same_scene_and_missing_surface_is_unknown(side):
    points = {
        name: {"visible": True, "uv": [0.5, 0.5]}
        for name in ("front_target", "front_fingers", "wrist_target", "wrist_fingers")
    }
    points["wrist_fingers"]["visible"] = False
    result = SimpleNamespace(raw_text="grounded", payload={"json": {side: points}})
    scene = SimpleNamespace(
        metadata={"capture": 123},
        sample=Mock(
            side_effect=[
                {"valid": True, "world_point_m": [0, 0, -0.4], "one_pixel_depth_error_m": 0.003},
                {"valid": True, "world_point_m": [0, 0, -0.3], "one_pixel_depth_error_m": 0.003},
                {"valid": True, "depth_m": 0.2},
            ]
        ),
    )
    client = SimpleNamespace(complete_json=Mock(return_value=result))
    frames = [np.full((16, 16, 3), i, np.uint8) for i in range(3)]
    data = measure_depth_evidence(client, scene, {side: {"motion": "GRASP", "target": "durian"}}, *frames)
    assert data["sides"][side]["target_minus_fingers_world_m"][2] == pytest.approx(-0.1)
    assert data["sides"][side]["wrist_fingers"]["valid"] is False
    assert scene.sample.call_args_list[-1].args[0] == "wrist_" + side


def test_runner_blocks_early_close_then_accepts_contact_after_a_fresh_measured_approach():
    runner, client, logger = runner_for(
        [reply("GRASP", "CONTACT"), reply("MV_DOWN"), reply("GRASP", "CONTACT")]
    )
    observed = runner.session.get_observation
    scene = SimpleNamespace(provider=SimpleNamespace(config=settings()), metadata={"calibration": "test"})
    runner.session.get_observation = lambda: {**observed(), "depth_scene": scene}
    runner.agent.depth_grounder = Mock(side_effect=[evidence(-0.08), evidence(-0.08), evidence(-0.01)])
    runner.run()
    assert [r["right"]["act"] for r in logger.records] == ["STILL", "MV_DOWN", "GRASP"]
    assert "depth_rejection" in logger.records[0]["right"]
    assert "CURRENT CALIBRATED STEREO" in client.prompts[0]
    assert logger.records[0]["depth_evidence"] == evidence(-0.08)
    assert runner.arms["right"].controller.calls == ["RELEASE", "MV_DOWN", "GRASP"]


@pytest.mark.parametrize(
    "change", [{"compute_width": True}, {"max_pair_skew_s": 0.1}, {"max_age_s": float("nan")}, {"unknown": 1}]
)
def test_invalid_depth_settings_fail_before_any_connection(change):
    with pytest.raises(ValueError):
        DepthConfig.from_dict(
            {
                "enabled": True,
                "export_dir": "unused",
                "validation_path": "unused",
                "camera_profile": "unused",
                **change,
            }
        )


def write_bundle(path, value):
    arrays = {}

    def encode(v):
        if isinstance(v, np.ndarray):
            key = f"a{len(arrays)}"
            arrays[key] = v
            return {"array": key}
        if isinstance(v, dict):
            return {"dict": {k: encode(x) for k, x in v.items()}}
        if isinstance(v, tuple):
            return {"tuple": [encode(x) for x in v]}
        if isinstance(v, list):
            return {"list": [encode(x) for x in v]}
        return v

    schema = json.dumps({"version": 1, "value": encode(value)})
    np.savez(path, **arrays, schema_json=schema)


def synthetic_export(tmp_path):
    root, session = tmp_path / "export", tmp_path / "session"
    (root / "intrinsics").mkdir(parents=True)
    results = root / "extrinsics" / "synthetic"
    results.mkdir(parents=True)
    (session / "inputs").mkdir(parents=True)
    camera = calibration()
    R = cv2.Rodrigues(np.array([0.02, 0.01, 0.0]))[0]
    cameras = {}
    for key in ("head", "wrist_left", "wrist_right"):
        infos = {}
        for i, eye in enumerate(("left", "right")):
            infos[eye + "_info"] = {
                "width": 640,
                "height": 480,
                "k": camera.K[i].reshape(-1).tolist(),
                "d": camera.D[i].tolist(),
                "r": R.reshape(-1).tolist(),
                "p": camera.P[i].reshape(-1).tolist(),
            }
        cameras[key] = {"name": "clawbot_cam_" + key.replace("wrist_", ""), **infos}
    manifest = {
        "coordinate_convention": "T_A_B: B→A; translation=m; ee=flange",
        "session_id": "synthetic",
        "cameras": cameras,
    }
    (root / "intrinsics/joint_session_manifest.json").write_text(json.dumps(manifest))
    np.savez(
        results / "full_calibration_result.npz",
        T_world_headcam=np.eye(4),
        T_ee_wristcam_left=np.eye(4),
        T_ee_wristcam_right=np.eye(4),
        T_world_leftbase=np.eye(4),
        T_world_rightbase=np.eye(4),
    )
    board = np.eye(4)
    board[:3, 3] = [-0.1, -0.1, 0.6]
    corners = np.array([[x * 0.02, y * 0.02, 0] for x in range(6) for y in range(6)])

    def observed(pose):
        T = np.linalg.inv(pose) @ board
        points = cv2.projectPoints(
            corners, cv2.Rodrigues(R.T @ T[:3, :3])[0], R.T @ T[:3, 3], camera.K[0], camera.D[0]
        )[0].reshape(-1, 2)
        return points, corners

    for side in ("left", "right"):
        poses = [np.eye(4), np.eye(4)]
        poses[1][0, 3] = 0.01
        write_bundle(
            session / "inputs" / f"{side}.npz",
            {
                "T_base_ee_list": poses,
                "wrist_corners_list": [observed(p) for p in poses],
                "head_corners": [observed(np.eye(4))],
            },
        )
        np.savez(
            results / f"joint_calibration_result_{side}.npz",
            T_base_board=board,
            T_ee_wristcam=np.eye(4),
            T_base_headcam=np.eye(4),
        )
    return root, session


def test_archived_projection_selects_rectified_coordinates_and_binds_audit_to_export(tmp_path):
    root, session = synthetic_export(tmp_path)
    report = audit(root, session)
    assert report["passed"]
    assert report["extrinsic_frame"] == "rectified_left"
    assert report["metrics"]["rectified_left"]["wrist_right"]["rms_px"] < 1e-6
    assert report["metrics"]["raw_left"]["agentview"]["rms_px"] > 5
    path = tmp_path / "audit.json"
    path.write_text(json.dumps(report))
    CalibrationBundle(root, "rectified_left").validate_audit(path)
    with pytest.raises(ValueError, match="matching"):
        CalibrationBundle(root, "raw_left").validate_audit(path)
    report["calibration_digest"] = "other export"
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="matching"):
        CalibrationBundle(root, "rectified_left").validate_audit(path)


def test_conflicting_full_and_per_arm_results_cannot_pass_audit(tmp_path):
    root, session = synthetic_export(tmp_path)
    bad = np.eye(4)
    bad[0, 3] = 0.02
    np.savez(
        root / "extrinsics/synthetic/joint_calibration_result_left.npz",
        T_base_board=np.eye(4),
        T_ee_wristcam=bad,
        T_base_headcam=np.eye(4),
    )
    with pytest.raises(ValueError, match="do not agree"):
        audit(root, session)


def configured_export(tmp_path):
    root, session = synthetic_export(tmp_path)
    report = tmp_path / "audit.json"
    report.write_text(json.dumps(audit(root, session)))
    profile = tmp_path / "profile.json"
    profile.write_text(
        json.dumps(
            {
                "cameras": [
                    {
                        "role": role,
                        "serial": role,
                        "eye": "right" if role != "head" else "left",
                        "rotate_180": role != "head",
                    }
                    for role in ("head", "left", "right")
                ]
            }
        )
    )
    camera = calibration()
    for side in ("left", "right"):
        storage = cv2.FileStorage(
            str(root / "intrinsics" / f"stereo_{side}_{side}.yaml"), cv2.FILE_STORAGE_WRITE
        )
        for i, eye in enumerate(("left", "right")):
            storage.write("K_" + eye, camera.K[i])
            storage.write("D_" + eye, camera.D[i])
        storage.release()
    return DepthConfig(str(root), str(report), str(profile))


def test_provider_uses_selected_physical_eye_and_rotation_for_the_model(tmp_path):
    provider = CalibratedDepth(configured_export(tmp_path))
    assert provider.routing["wrist_right"]["eye"] == 1
    left = np.zeros((480, 640, 3), np.uint8)
    right = np.zeros_like(left)
    right[100:150, 200:250, 0] = 200
    provider.source = SimpleNamespace(
        capture=lambda: (
            {"wrist_right": {"images": (left, right), "metadata": {"source_stamp_ns": [1, 1]}}},
            {"agentview": "missing pair", "wrist_left": "missing pair"},
        )
    )
    frames, scene = provider.capture(None, {})
    np.testing.assert_array_equal(frames["wrist_right"], right[::-1, ::-1])
    original = policy_to_raw([419 / 639, 359 / 479], scene.mapping["wrist_right"])
    np.testing.assert_allclose(original, [220, 120])
    assert scene.sample("agentview", [0.5, 0.5])["valid"] is False


def test_provider_can_capture_only_the_front_view(tmp_path):
    provider = CalibratedDepth(configured_export(tmp_path))
    left = np.zeros((480, 640, 3), np.uint8)
    right = np.zeros_like(left)
    calls = []

    def capture(views=None):
        calls.append(views)
        return (
            {"agentview": {"images": (left, right), "metadata": {"source_stamp_ns": [1, 1]}}},
            {},
        )

    provider.source = SimpleNamespace(capture=capture)
    frames, scene = provider.capture(256, {"agentview": (640, 480)}, views=("agentview",))
    assert calls == [("agentview",)]
    assert set(frames) == {"agentview"}
    assert set(scene.mapping) == {"agentview"}


def test_provider_rejects_wrong_calibration_or_changed_wrist_serial_before_connecting(tmp_path):
    cfg = configured_export(tmp_path)
    profile = json.loads(Path(cfg.camera_profile).read_text())
    profile["cameras"][2]["serial"] = "wrong"
    Path(cfg.camera_profile).write_text(json.dumps(profile))
    with pytest.raises(ValueError, match="serial"):
        CalibratedDepth(cfg)
    with pytest.raises(ValueError, match="matching"):
        CalibratedDepth(replace(cfg, extrinsic_frame="raw_left"))


def test_capture_never_returns_the_same_pair_twice(monkeypatch):
    clock = [1.0]
    monkeypatch.setattr("core.linker.stereo_source.time.monotonic", lambda: clock[0])
    monkeypatch.setattr(
        "core.linker.stereo_source.time.sleep", lambda delay: clock.__setitem__(0, clock[0] + delay)
    )
    source = RosStereoSource(settings(capture_timeout_s=0.02), {"agentview": {}})
    message = SimpleNamespace(encoding="rgb8", width=2, height=2, step=6, data=bytes(12))
    samples = [
        SimpleNamespace(value=message, source_stamp_ns=100_000_000, recv_monotonic=1.0) for _ in range(2)
    ]
    source.caches = {
        "agentview": [SimpleNamespace(name=str(i), get=lambda i=i: samples[i]) for i in range(2)]
    }
    pairs, errors = source.capture()
    assert set(pairs) == {"agentview"} and not errors
    assert pairs["agentview"]["metadata"]["source_stamp_ns"] == [100_000_000, 100_000_000]
    pairs, errors = source.capture()
    assert not pairs and "already been used" in errors["agentview"]
    for sample in samples:
        sample.source_stamp_ns += 33_000_000
        sample.recv_monotonic = clock[0]
    assert source.capture()[0]["agentview"]["metadata"]["source_stamp_ns"] == [133_000_000, 133_000_000]


@pytest.mark.parametrize("bad", ["not a distance", True, float("nan")])
def test_malformed_height_cannot_authorize_closing(bad):
    assert depth_action_rejection("GRASP", "GRASP", evidence(bad), "right", 0.025)


def test_grounding_failure_is_logged_and_cannot_authorize_close():
    scene = SimpleNamespace(metadata={"errors": {"agentview": "stale"}})
    client = SimpleNamespace(complete_json=Mock(return_value=SimpleNamespace(payload=None, raw_text="bad")))
    frame = np.zeros((16, 16, 3), np.uint8)
    record = measure_depth_evidence(client, scene, {"right": {"motion": "GRASP"}}, frame, frame, frame)
    assert "Malformed depth grounding" in record["error"]
    assert depth_action_rejection("GRASP", "GRASP", record, "right", 0.025)


def test_session_passes_captured_pixels_and_their_scene_to_the_controller():
    session = DualLinkerSession.__new__(DualLinkerSession)
    session._connected = True
    session._obs_lock = threading.Lock()
    session.config = SimpleNamespace(
        front_camera="head_left",
        wrist_cameras={"left": "left_left", "right": "right_left"},
        use_mock_cameras=True,
        observation_resolution=256,
    )
    frame = np.full((256, 256, 3), 50, np.uint8)
    scene = SimpleNamespace(
        mapping={"agentview": {"output_shape": [256, 256]}},
        pairs={"agentview": {"metadata": {"source_stamp_ns": [123, 123]}}},
    )
    session.depth_provider = SimpleNamespace(
        capture=Mock(return_value=({"agentview": frame}, scene)), routing={"agentview": {"eye": 0}}
    )
    session._frame = Mock(return_value=np.zeros_like(frame))
    session._arm_state = Mock(return_value={})
    obs = session.get_observation()
    assert obs["agentview"] is frame and obs["depth_scene"] is scene
    assert obs["image_metadata"]["agentview"]["capture_timestamp_ns"] == 123
    assert [call.args[0] for call in session._frame.call_args_list] == ["wrist_left", "wrist_right"]


def _headless_depth_session(scene, images, cached=None):
    session = DualLinkerSession.__new__(DualLinkerSession)
    session._connected = True
    session._obs_lock = threading.Lock()
    session.config = SimpleNamespace(
        front_camera="head_left",
        wrist_cameras={"left": "left_left", "right": "right_left"},
        use_mock_cameras=False,
        connect_preset_cameras=False,
        observation_resolution=256,
    )
    session.depth_provider = SimpleNamespace(
        capture=Mock(return_value=(images, scene)),
        routing={"agentview": {"eye": 0}},
    )
    session._view_sizes = Mock(return_value={})
    session._last_depth_view = dict(cached or {})
    session._arm_state = Mock(return_value={})
    return session


def test_headless_depth_session_reuses_the_last_frame_when_a_view_drops():
    frame = np.full((256, 256, 3), 50, np.uint8)
    wrist = np.full((256, 256, 3), 60, np.uint8)
    scene = SimpleNamespace(
        mapping={"agentview": {"output_shape": [256, 256]}},
        pairs={"agentview": {"metadata": {"source_stamp_ns": [123, 123]}}},
        errors={"wrist_left": "stale pair", "wrist_right": "stale pair"},
    )
    cached_metadata = {"capture_time_known": True, "capture_timestamp_ns": 7}
    session = _headless_depth_session(
        scene,
        {"agentview": frame},
        {
            "wrist_left": (wrist, dict(cached_metadata)),
            "wrist_right": (wrist, dict(cached_metadata)),
        },
    )
    obs = session.get_observation()
    assert obs["agentview"] is frame
    assert obs["wrist_left"] is wrist and obs["wrist_right"] is wrist
    assert obs["depth_scene"] is scene
    assert obs["image_metadata"]["wrist_left"]["stale"] is True
    assert obs["image_metadata"]["wrist_left"]["missing_depth_error"] == "stale pair"
    assert obs["image_metadata"]["wrist_left"]["capture_timestamp_ns"] == 7


def test_headless_depth_session_without_any_view_fails_closed():
    scene = SimpleNamespace(mapping={}, pairs={}, errors={"agentview": "no pair"})
    session = _headless_depth_session(scene, {})
    with pytest.raises(RuntimeError, match="preset cameras are disabled"):
        session.get_observation()
