"""Run in the LinkerGrasp environment; real mirror/retarget code, no HUG or hardware."""

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from plugins.adaptive_grasp.left_plan import LEFT_PLAN_SCHEMA, export_plan, prepare


@pytest.fixture(scope="module", autouse=True)
def require_planning_environment():
    return pytest.importorskip("dexHandRetarget.retargeting")


def scene(tmp_path):
    source = tmp_path / "capture"
    source.mkdir()
    rgb = np.arange(64 * 64 * 3, dtype=np.uint8).reshape(64, 64, 3)
    depth = np.full((64, 64), 700, np.uint16)
    intrinsic = np.array([[80, 0, 31.2], [0, 82, 30.3], [0, 0, 1.]])
    Image.fromarray(rgb).save(source / "rgb.png")
    Image.fromarray(depth).save(source / "depth.png")
    np.savetxt(source / "intrinsics.txt", intrinsic)
    metadata = {"anchor_frame": "physical_head", "rectified": True, "T_anchor_capture": np.eye(4).tolist()}
    (source / "capture_metadata.json").write_text(json.dumps(metadata))
    pixels = np.array([[x, y] for x in range(15, 25) for y in range(25, 35)])
    points = np.column_stack([pixels, np.ones(len(pixels))]) @ np.linalg.inv(intrinsic).T * .7
    cloud = tmp_path / "object_pointcloud.npz"
    np.savez(cloud, points_camera=points, pixels_uv=pixels, colors_rgb=np.zeros_like(points))
    return source, cloud, points, pixels, intrinsic


def candidate(tmp_path):
    from dexHandRetarget.retargeting import get_hand

    directory = tmp_path / "candidate_000"
    directory.mkdir()
    names = list(get_hand("o6").joint_names_for("left"))
    pose = np.eye(4)
    pose[:3, 3] = [.1, -.2, .7]
    values = dict(schema="linkergrasp/offline-left-retarget/v1", robot="o6", hand_side="left",
                  method="dexpilot", offline_only=True, arm_motion_planned=False,
                  joint_names=names, qpos_rad=np.zeros(11), T_capture_hand=pose)
    np.savez(directory / "retarget_joints.npz", **values)
    np.savez(directory / "left_geometry.npz", schema="linkergrasp/left-geometry/v1",
             handedness="left", offline_only=True)
    return directory, values


def test_real_scene_mirror_preserves_source_projection_and_depth(tmp_path):
    from dexHandRetarget.pipelines.hug.scene_mirror import mirror_points

    source, cloud, points, pixels, _ = scene(tmp_path)
    before = {p.name: p.read_bytes() for p in source.iterdir()}
    virtual, point = prepare(source, cloud, tmp_path / "left", (20, 30))
    assert point.tolist() == [43, 30]
    intrinsic = np.loadtxt(virtual / "intrinsics.txt")
    with np.load(virtual / "object_pointcloud.npz") as data:
        np.testing.assert_allclose(data["points_camera"], mirror_points(points))
        projected = data["points_camera"] @ intrinsic.T
        np.testing.assert_allclose(projected[:, :2] / projected[:, 2:], data["pixels_uv"])
        np.testing.assert_allclose(data["pixels_uv"][:, 0], 63 - pixels[:, 0])
    np.testing.assert_array_equal(np.asarray(Image.open(virtual / "depth.png")), 700)
    assert {p.name: p.read_bytes() for p in source.iterdir()} == before
    assert "T_anchor_capture" not in json.loads((virtual / "capture_metadata.json").read_text())


def test_export_applies_original_anchor_transform_exactly_once(tmp_path):
    source, *_ = scene(tmp_path)
    directory, values = candidate(tmp_path)
    metadata = json.loads((source / "capture_metadata.json").read_text())
    transform = np.array([[0., -1, 0, .1], [1, 0, 0, -.2], [0, 0, 1, .3], [0, 0, 0, 1]])
    metadata["T_anchor_capture"] = transform.tolist()
    (source / "capture_metadata.json").write_text(json.dumps(metadata))
    before = (directory / "retarget_joints.npz").read_bytes()
    plan = export_plan(directory, source, tmp_path / "plan.json")
    np.testing.assert_allclose(plan["T_camera_palm_grasp"], transform @ values["T_capture_hand"])
    assert plan["schema"] == LEFT_PLAN_SCHEMA and plan["camera_frame"] == "physical_head"
    assert plan["palm_frame"] == "lh_hand_base_link" and plan["hand_side"] == "left"
    assert (directory / "retarget_joints.npz").read_bytes() == before


@pytest.mark.parametrize("change", ["right", "right_names", "nan", "reflection", "virtual", "missing_transform"])
def test_export_rejects_inconsistent_geometry_or_frame_before_writing_plan(tmp_path, change):
    source, *_ = scene(tmp_path)
    directory, values = candidate(tmp_path)
    metadata = json.loads((source / "capture_metadata.json").read_text())
    if change == "right":
        values["hand_side"] = "right"
    elif change == "right_names":
        values["joint_names"] = [n.replace("lh_", "rh_") for n in values["joint_names"]]
    elif change == "nan":
        values["qpos_rad"][0] = np.nan
    elif change == "reflection":
        values["T_capture_hand"][0, 0] = -1
    elif change == "virtual":
        metadata["anchor_frame"] = "virtual_mirrored_camera"
    elif change == "missing_transform":
        metadata.pop("T_anchor_capture")
    np.savez(directory / "retarget_joints.npz", **values)
    (source / "capture_metadata.json").write_text(json.dumps(metadata))
    with pytest.raises(ValueError):
        export_plan(directory, source, tmp_path / "plan.json")
    assert not (tmp_path / "plan.json").exists()


def test_existing_left_retargeter_exports_valid_harness_contract(tmp_path, require_planning_environment):
    from dexHandRetarget.core.hand_representation import canonical_grasp_from_hug
    from dexHandRetarget.pipelines.hug.left_grasp import export_left_candidate
    from dexHandRetarget.pipelines.hug.scene_mirror import mirror_points

    source, *_ = scene(tmp_path)
    repo = Path(require_planning_environment.__file__).resolve().parents[2]
    points = np.asarray(json.loads((repo / "tests/fixtures/retarget_hand_poses.json").read_text())["keypoints"][0])
    payload = dict(landmarks_3d=points, mesh_vertices=np.tile(points[0], (778, 1)),
                   mesh_faces=np.array([[0, 1, 2]]), pose=np.zeros((1, 15, 3)),
                   pose_6d=np.zeros((1, 15, 6)), shape=np.zeros((1, 10)), T_camera_wrist=np.eye(4))
    canonical = tmp_path / "virtual_right.npz"
    canonical_grasp_from_hug(payload, object_point_camera=np.array([0, 0, .7])).to_npz(canonical)
    directory = tmp_path / "candidate_000"
    export_left_candidate(canonical, directory, robot="o6", method="dexpilot")
    plan = export_plan(directory, source, tmp_path / "plan.json")
    assert plan["hand_side"] == "left" and all(n.startswith("lh_") for n in plan["joint_names"])
    assert np.linalg.det(np.asarray(plan["T_camera_palm_grasp"])[:3, :3]) == pytest.approx(1)
    with np.load(directory / "left_geometry.npz") as data:
        np.testing.assert_allclose(data["keypoints_camera"], mirror_points(points), atol=1e-7)
