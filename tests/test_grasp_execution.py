"""Offline grasp execution contracts and failure-path guards; no hardware imports."""
from __future__ import annotations

import unittest
from contextlib import contextmanager
from copy import deepcopy
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from scipy.spatial.transform import Rotation

from core.linker.grasp_execution import (
    CAMERA_FRAME,
    O6_PLAN_JOINTS,
    PLAN_SCHEMA,
    LEFT_PLAN_SCHEMA,
    GraspExecutionSettings,
    execute_grasp_plan,
)
from core.linker.hand_kinematics import DEFAULT_ACTIVE_JOINTS
from core.linker.linker_interface import LinkerRig, LinkerRigConfig
from tests.test_linker_motion_guard import _rig


def _plan():
    transform = np.eye(4)
    transform[:3, 3] = [0.02, 0, 0.28]
    names = sorted(O6_PLAN_JOINTS)
    angles = {"rh_" + name: 0.15 + index * 0.1 for index, name in enumerate(DEFAULT_ACTIVE_JOINTS)}
    return {
        "schema": PLAN_SCHEMA, "robot": "o6", "hand_side": "right",
        "retarget_backend": "dexpilot", "candidate_count": 1, "candidate_id": "hug_0",
        "camera_frame": CAMERA_FRAME, "palm_frame": "rh_hand_base_link",
        "length_unit": "m", "joint_unit": "rad",
        "transform_convention": "T_target_source maps column vectors",
        "arm_motion_planned": False, "hardware_commands_generated": False,
        "T_camera_palm_grasp": transform.tolist(), "joint_names": names,
        "grasp_qpos_rad": [angles.get(name, 0.4) for name in names],
    }


def _left_plan():
    plan = _plan()
    plan.update(schema=LEFT_PLAN_SCHEMA, hand_side="left", palm_frame="lh_hand_base_link",
                planning_method="mirrored_rgbd_hug_left_dexpilot")
    plan["joint_names"] = [name.replace("rh_", "lh_") for name in plan["joint_names"]]
    return plan


class _Robot:
    def __init__(self):
        self.side = "right"
        self.pose = np.array([0, 0, 0.3, 0, 0, 0, 1.0])
        self.q = np.zeros(6)
        self.hand_closed = None
        self.motion_block_reason = None
        self.last_ik_ok = True
        self.events = []
        self.targets = []
        self.joint_targets = []
        self.sdk_moves = []
        self.sdk_poses = []
        self.solved_poses = []
        self.arm_joints = np.zeros(7)
        self.pose_on_wait = None
        self.check_jump_calls = []
        self.contract = {
            "model": "o6", "side": "right", "palm_frame": "rh_hand_base_link",
            "joint_names": tuple(DEFAULT_ACTIVE_JOINTS), "lower": np.zeros(6),
            "upper": np.ones(6) * 1.6, "T_tcp_palm": np.eye(4),
        }
        self.rig = SimpleNamespace(
            config=SimpleNamespace(
                ik_position_tolerance_m=0.002, ik_orientation_tolerance_rad=0.035,
            ),
            ee_pose=self._ee_pose_for,
        )
        self.feedback = {"gripper_command_name": "UNKNOWN", "hand_action_status": "unknown"}
        self.floor = lambda pose, positions: 0.05
        self.path_ok = True
        self.waypoint_ok = True
        self.reached = True
        self.follow = True
        self.open_settles = self.close_settles = True
        self.hand_error = None
        self.hand_drift = {False: 0.0, True: 0.0}

    @contextmanager
    def motion_batch(self):
        try:
            yield
        except BaseException:
            self.abort_motion("batch exception")
            raise

    def invalidate_commanded_pose(self):
        self.events.append("hold")

    def get_ee_pose(self):
        return self.pose.copy()

    def solve_ee_joints(self, pose, seed=None, *, check_jump=True):
        self.events.append("ik_endpoint")
        self.check_jump_calls.append(check_jump)
        self.solved_poses.append(np.asarray(pose, dtype=float).copy())
        return np.zeros(7) + (0.1 if seed is not None else 0.0)

    def move_to_joint_positions(self, positions, *, speed_rad_s=None):
        self.events.append("joint_move")
        self.joint_positions = np.asarray(positions).copy()

    def get_joint_positions(self):
        return self.arm_joints.copy()

    def set_arm_joints(self, q):
        self.events.append("joint_target")
        self.joint_targets.append(np.asarray(q, dtype=float).copy())
        return self.motion_block_reason is None

    def _ee_pose_for(self, side, q):
        return self.pose.copy()

    def sdk_move_arm(self, positions, *, velocity_scale=0.2, acceleration_scale=0.5, timeout_s=60.0):
        self.events.append("sdk_move")
        self.sdk_moves.append(np.asarray(positions, dtype=float).copy())
        if self.motion_block_reason:
            raise RuntimeError("motion blocked")
        if self.sdk_poses:
            self.pose = np.asarray(self.sdk_poses.pop(0), dtype=float).copy()

    def grasp_hand_contract(self):
        return deepcopy(self.contract)

    def get_hand_joint_positions(self):
        return self.q.copy()

    def release_hand_positions(self):
        return np.zeros(6)

    def planned_hand_floor(self, pose, positions):
        self.events.append("floor")
        return self.floor(pose, positions)

    def preview_ee_path(self, poses):
        self.events.append("path_preview")
        self.preview = [pose.copy() for pose in poses]
        return self.path_ok

    def preview_ee_target(self, pose):
        self.events.append("point_preview")
        return self.waypoint_ok

    def update_desired_ee_pose(self, pose):
        self.events.append("move")
        self.targets.append(pose.copy())
        if self.follow:
            self.pose = pose.copy()

    def wait_reached(self, tolerance, timeout):
        self.events.append("wait")
        if self.reached and self.pose_on_wait is not None:
            self.pose = np.asarray(self.pose_on_wait, dtype=float).copy()
        return self.reached

    def execute_hand_pose(self, positions, *, closed, duration_s, timeout_s):
        self.events.append("close" if closed else "open")
        if self.hand_error:
            raise self.hand_error
        self.q = positions.copy()
        self.hand_closed = closed
        self.pose[0] += self.hand_drift[closed]
        settled = self.close_settles if closed else self.open_settles
        self.feedback = {
            "gripper_command_name": ("CLOSED" if closed else "OPEN") if settled else "UNKNOWN",
            "hand_action_status": "completed" if settled else "unsettled",
            "object_grasp_state": "unverified",
        }

    def hand_feedback(self):
        return dict(self.feedback)

    def abort_motion(self, reason):
        self.motion_block_reason = reason
        self.events.append("abort")


class _Controller:
    max_position_delta_m = 0.05
    max_rotation_delta_rad = 0.2
    reach_tolerance_rad = 0.01
    reach_timeout_s = 3.0
    z_floor_m = None

    def __init__(self):
        self.robot = _Robot()
        self.syncs = 0
        self.gripper_closed = None

    def sync_from_robot(self):
        self.syncs += 1
        self.gripper_closed = self.robot.hand_closed
        self.target_pose = self.robot.pose.copy()


class GraspExecutionTests(unittest.TestCase):
    def test_left_mount_and_permuted_joint_order_preserve_the_left_palm_goal(self):
        controller = _Controller()
        mount = np.eye(4)
        mount[:3, :3] = Rotation.from_euler("z", np.pi / 2).as_matrix()
        mount[2, 3] = 0.018
        names = tuple(reversed(DEFAULT_ACTIVE_JOINTS))
        controller.robot.contract.update(side="left", palm_frame="lh_hand_base_link",
                                         T_tcp_palm=mount, joint_names=names)
        world_camera = np.eye(4)
        world_camera[:3, :3] = Rotation.from_euler("xyz", [0.2, -0.3, 0.1]).as_matrix()
        world_camera[:3, 3] = [0.1, -0.2, 0.05]
        world_tcp = np.eye(4)
        world_tcp[:3, :3] = Rotation.from_euler("xyz", [0.1, 0.2, -0.1]).as_matrix()
        world_tcp[:3, 3] = [0.01, 0.02, 0.29]
        plan = _left_plan()
        plan["T_camera_palm_grasp"] = (np.linalg.inv(world_camera) @ world_tcp @ mount).tolist()
        result = execute_grasp_plan(controller, plan, world_camera)
        self.assertFalse(result.motion_blocked, result.note)
        self.assertTrue(result.skill_closed)
        self.assertFalse(result.done)
        self.assertEqual(result.skill_record["hand_side"], "left")
        np.testing.assert_allclose(controller.robot.q, (np.arange(6) * 0.1 + 0.15)[::-1])
        np.testing.assert_allclose(result.post_pose[:3], world_tcp[:3, 3], atol=1e-12)
        np.testing.assert_allclose(Rotation.from_quat(result.post_pose[3:]).as_matrix(), world_tcp[:3, :3], atol=1e-12)

    def test_left_plan_rejects_wrong_side_schema_frames_and_joints_before_opening(self):
        for mutation in ("right_backend", "right_schema", "right_side", "right_palm", "right_joints",
                         "reflection", "virtual_camera", "missing_method", "over_limit"):
            with self.subTest(mutation=mutation):
                controller = _Controller()
                controller.robot.contract.update(side="left", palm_frame="lh_hand_base_link")
                plan = _left_plan()
                if mutation == "right_backend":
                    controller.robot.contract["side"] = "right"
                elif mutation == "right_schema":
                    plan["schema"] = PLAN_SCHEMA
                elif mutation == "right_side":
                    plan["hand_side"] = "right"
                elif mutation == "right_palm":
                    plan["palm_frame"] = "rh_hand_base_link"
                elif mutation == "right_joints":
                    plan["joint_names"][0] = plan["joint_names"][0].replace("lh_", "rh_")
                elif mutation == "reflection":
                    plan["T_camera_palm_grasp"][0][0] = -1
                elif mutation == "virtual_camera":
                    plan["camera_frame"] = "virtual_mirrored_camera"
                elif mutation == "missing_method":
                    plan.pop("planning_method")
                elif mutation == "over_limit":
                    plan["grasp_qpos_rad"][plan["joint_names"].index("lh_thumb_cmc_yaw")] = 2
                result = execute_grasp_plan(controller, plan, np.eye(4))
                self.assertTrue(result.motion_blocked)
                self.assertNotIn("open", controller.robot.events)
                self.assertNotIn("move", controller.robot.events)

    def test_close_retains_grasp_pose_without_advancing_stage_and_maps_named_joints(self):
        controller = _Controller()
        plan = _plan()
        original = deepcopy(plan)
        result = execute_grasp_plan(controller, plan, np.eye(4))
        self.assertFalse(result.done)
        self.assertFalse(result.motion_blocked, result.note)
        self.assertTrue(result.skill_closed)
        self.assertTrue(result.gripper_closed)
        self.assertEqual(result.skill_record["status"], "closed_unverified")
        self.assertEqual(plan, original)
        np.testing.assert_allclose(controller.robot.q, np.arange(6) * 0.1 + 0.15)
        np.testing.assert_allclose(result.post_pose[:3], [0.02, 0, 0.28])
        self.assertEqual(controller.robot.events[-1], "close")
        self.assertLess(controller.robot.events.index("path_preview"), controller.robot.events.index("open"))
        np.testing.assert_allclose(controller.target_pose, result.post_pose)

    def test_frame_composition_uses_mount_inverse_and_camera_rotation(self):
        controller = _Controller()
        world_camera = np.eye(4)
        world_camera[:3, :3] = Rotation.from_euler("z", 0.3).as_matrix()
        world_camera[:3, 3] = [0.01, -0.01, 0.02]
        mount = np.eye(4)
        mount[:3, :3] = Rotation.from_euler("z", 0.2).as_matrix()
        mount[:3, 3] = [0.01, 0.02, 0.03]
        controller.robot.contract["T_tcp_palm"] = mount
        plan = _plan()
        result = execute_grasp_plan(controller, plan, world_camera)
        expected = world_camera @ np.asarray(plan["T_camera_palm_grasp"]) @ np.linalg.inv(mount)
        self.assertFalse(result.motion_blocked, result.note)
        np.testing.assert_allclose(result.target_pose[:3], expected[:3, 3])
        np.testing.assert_allclose(
            Rotation.from_quat(result.target_pose[3:]).as_matrix(), expected[:3, :3], atol=1e-12,
        )

    def test_float32_joint_limit_rounding_is_clipped_but_real_overflow_is_rejected(self):
        for value, blocked in ((float(np.float32(1.6)), False), (1.6001, True)):
            with self.subTest(value=value):
                controller = _Controller()
                plan = _plan()
                index = plan["joint_names"].index("rh_index_mcp_pitch")
                plan["grasp_qpos_rad"][index] = value
                result = execute_grasp_plan(controller, plan, np.eye(4))
                self.assertEqual(result.motion_blocked, blocked, result.note)
                if blocked:
                    self.assertNotIn("open", controller.robot.events)
                    self.assertNotIn("move", controller.robot.events)
                else:
                    actual_index = DEFAULT_ACTIVE_JOINTS.index("index_mcp_pitch")
                    self.assertEqual(controller.robot.q[actual_index], 1.6)

    def test_o6_18mm_mount_preserves_world_palm_target_at_tilted_wrist(self):
        controller = _Controller()
        mount = np.eye(4)
        mount[:3, :3] = Rotation.from_euler("z", -np.pi / 2).as_matrix()
        mount[2, 3] = 0.018
        controller.robot.contract["T_tcp_palm"] = mount
        world_camera = np.eye(4)
        world_camera[:3, :3] = Rotation.from_euler("xyz", [0.2, -0.1, 0.3]).as_matrix()
        world_camera[:3, 3] = [0.03, -0.02, 0.1]
        world_tcp = np.eye(4)
        world_tcp[:3, :3] = Rotation.from_euler("xyz", [0.4, -0.2, 0.1]).as_matrix()
        world_tcp[:3, 3] = [0.02, 0.01, 0.28]
        world_palm = world_tcp @ mount
        plan = _plan()
        plan["T_camera_palm_grasp"] = (np.linalg.inv(world_camera) @ world_palm).tolist()

        result = execute_grasp_plan(controller, plan, world_camera)

        self.assertFalse(result.motion_blocked, result.note)
        reached_tcp = np.eye(4)
        reached_tcp[:3, :3] = Rotation.from_quat(result.post_pose[3:]).as_matrix()
        reached_tcp[:3, 3] = result.post_pose[:3]
        np.testing.assert_allclose(reached_tcp, world_tcp, atol=1e-12)
        np.testing.assert_allclose(reached_tcp @ mount, world_palm, atol=1e-12)
        self.assertAlmostEqual(np.linalg.norm(world_palm[:3, 3] - result.post_pose[:3]), 0.018)

    def test_quaternion_and_translation_interpolation_obey_limits(self):
        controller = _Controller()
        plan = _plan()
        transform = np.asarray(plan["T_camera_palm_grasp"])
        transform[:3, :3] = Rotation.from_euler("xyz", [0.2, 0.3, -0.25]).as_matrix()
        plan["T_camera_palm_grasp"] = transform.tolist()
        result = execute_grasp_plan(controller, plan, np.eye(4))
        self.assertFalse(result.motion_blocked, result.note)
        poses = [result.pre_pose, *controller.robot.targets]
        for before, after in zip(poses, poses[1:]):
            self.assertLessEqual(np.linalg.norm(after[:3] - before[:3]), 0.005 + 1e-9)
            angle = (Rotation.from_quat(after[3:]) * Rotation.from_quat(before[3:]).inv()).magnitude()
            self.assertLessEqual(angle, 0.05 + 1e-9)
        # The original pregrasp is +10 cm above the grasp (z=0.28 -> 0.38).
        self.assertAlmostEqual(max(pose[2] for pose in poses), 0.38)

    def test_gross_approach_uses_the_original_pregrasp_then_fine_approach(self):
        controller = _Controller()
        result = execute_grasp_plan(controller, _plan(), np.eye(4))
        self.assertFalse(result.motion_blocked, result.note)
        record = result.skill_record
        np.testing.assert_allclose(
            record["pregrasp_pose"][:3], [0.02, -0.10, 0.38], atol=1e-9
        )
        np.testing.assert_allclose(record["pregrasp_offset_m"], [0.0, -0.10, 0.10])
        self.assertGreater(record["gross_waypoint_count"], 0)
        self.assertGreater(record["fine_waypoint_count"], 0)
        # The fine segment is exactly the 10 cm + 10 cm pregrasp offset.
        fine_start = controller.robot.targets[record["gross_waypoint_count"] - 1]
        fine_end = controller.robot.targets[-1]
        self.assertAlmostEqual(
            np.linalg.norm(fine_end[:3] - fine_start[:3]), np.hypot(0.1, 0.1), places=6
        )

    def test_joint_mode_uses_two_sdk_move_abs_j_segments(self):
        controller = _Controller()
        controller.robot.sdk_poses = [
            np.array([0.02, -0.1, 0.38, 0.0, 0.0, 0.0, 1.0]),
            np.array([0.02, 0.0, 0.28, 0.0, 0.0, 0.0, 1.0]),
        ]
        cfg = GraspExecutionSettings(
            approach_mode="joint", joint_speed_rad_s=0.5, fine_speed_m_s=1.0
        )
        result = execute_grasp_plan(controller, _plan(), np.eye(4), cfg)
        self.assertFalse(result.motion_blocked, result.note)
        self.assertEqual(result.skill_record["approach_mode"], "joint")
        self.assertEqual(result.skill_record["fine_approach"], "sdk_move_abs_j")
        self.assertEqual(result.skill_record["waypoint_count"], 2)
        self.assertIn("pregrasp_joints", result.skill_record)
        self.assertIn("grasp_joints", result.skill_record)
        self.assertEqual(controller.robot.events.count("sdk_move"), 2)
        # Two endpoint solves: pregrasp (from measured) and grasp (from pregrasp).
        self.assertEqual(controller.robot.check_jump_calls, [False, False])
        np.testing.assert_allclose(controller.robot.sdk_moves[0], np.zeros(7))
        np.testing.assert_allclose(controller.robot.sdk_moves[1], np.full(7, 0.1))
        # No per-tick streaming remains in joint mode.
        self.assertEqual(controller.robot.joint_targets, [])
        self.assertEqual(controller.robot.events.count("move"), 0)

    def test_joint_mode_blocks_before_motion_when_a_segment_hits_the_floor(self):
        controller = _Controller()
        controller.robot.rig.ee_pose = lambda side, q: (
            np.array([0.0, 0.0, 0.2, 0.0, 0.0, 0.0, 1.0])
            if float(q[0]) > 0.05 else controller.robot.pose.copy()
        )
        controller.robot.floor = lambda pose, positions: (
            0.25 if float(pose[2]) < 0.25 else 0.05
        )
        result = execute_grasp_plan(
            controller, _plan(), np.eye(4),
            GraspExecutionSettings(approach_mode="joint", joint_speed_rad_s=0.5),
        )
        self.assertTrue(result.motion_blocked)
        self.assertIn("table clearance floor", result.note)
        self.assertNotIn("sdk_move", controller.robot.events)

    def test_reordered_active_backend_and_plan_joints_are_resolved_by_name(self):
        controller = _Controller()
        controller.robot.contract["joint_names"] = tuple(reversed(DEFAULT_ACTIVE_JOINTS))
        plan = _plan()
        plan["joint_names"].reverse()
        plan["grasp_qpos_rad"].reverse()
        result = execute_grasp_plan(controller, plan, np.eye(4))
        self.assertFalse(result.motion_blocked, result.note)
        np.testing.assert_allclose(controller.robot.q, (np.arange(6) * 0.1 + 0.15)[::-1])

    def test_invalid_plan_contracts_never_open_or_move(self):
        variations = {
            "schema": "old", "robot": "o30", "hand_side": "left", "camera_frame": "camera",
            "palm_frame": "flange", "length_unit": "mm", "joint_unit": "degree",
            "candidate_count": True, "candidate_id": "", "retarget_backend": "other",
            "transform_convention": "row", "arm_motion_planned": True,
            "hardware_commands_generated": True, "joint_names": ["rh_index_dip"] * 11,
            "grasp_qpos_rad": [float("nan")] * 11,
        }
        for key, value in variations.items():
            with self.subTest(key=key):
                controller = _Controller()
                plan = _plan()
                plan[key] = value
                result = execute_grasp_plan(controller, plan, np.eye(4))
                self.assertTrue(result.motion_blocked)
                self.assertFalse(result.skill_closed)
                self.assertNotIn("open", controller.robot.events)
                self.assertNotIn("move", controller.robot.events)

    def test_reflection_scale_nonfinite_and_bad_bottom_row_are_rejected(self):
        for entry, value in (((0, 0), -1), ((1, 1), 2), ((0, 3), float("inf")), ((3, 0), 0.1)):
            for location in ("camera", "mount", "plan"):
                with self.subTest(entry=entry, location=location):
                    transform = np.eye(4)
                    transform[entry] = value
                    controller = _Controller()
                    plan = _plan()
                    camera = np.eye(4)
                    if location == "camera":
                        camera = transform
                    elif location == "mount":
                        controller.robot.contract["T_tcp_palm"] = transform
                    else:
                        plan["T_camera_palm_grasp"] = transform.tolist()
                    result = execute_grasp_plan(controller, plan, camera)
                    self.assertTrue(result.motion_blocked)
                    self.assertNotIn("open", controller.robot.events)

    def test_travel_waypoint_and_joint_limit_rejections_precede_motion(self):
        for kind in ("distance", "angle", "waypoints", "joints", "model", "closed"):
            with self.subTest(kind=kind):
                controller = _Controller()
                plan = _plan()
                if kind == "waypoints":
                    cfg = GraspExecutionSettings(max_waypoints=1)
                elif kind == "angle":
                    cfg = GraspExecutionSettings(gross_max_rotation_rad=1.5)
                else:
                    cfg = None
                if kind == "distance":
                    plan["T_camera_palm_grasp"][0][3] = 0.5
                elif kind == "angle":
                    transform = np.asarray(plan["T_camera_palm_grasp"])
                    transform[:3, :3] = Rotation.from_euler("x", 2.0).as_matrix()
                    plan["T_camera_palm_grasp"] = transform.tolist()
                elif kind == "joints":
                    plan["grasp_qpos_rad"][plan["joint_names"].index("rh_index_mcp_pitch")] = 5
                elif kind == "model":
                    controller.robot.contract["model"] = "l6"
                elif kind == "closed":
                    controller.robot.hand_closed = True
                result = execute_grasp_plan(controller, plan, np.eye(4), cfg)
                self.assertTrue(result.motion_blocked)
                self.assertNotIn("open", controller.robot.events)
                if kind == "distance":
                    self.assertIn("planned path", result.note)
                    self.assertIn("MV_FWD", result.note)
                elif kind == "angle":
                    self.assertIn("deg vs", result.note)

    def test_complete_path_and_mid_hand_sweep_clearance_are_preflighted(self):
        for failure in ("path", "floor", "sweep", "scalar"):
            with self.subTest(failure=failure):
                controller = _Controller()
                if failure == "path":
                    controller.robot.path_ok = False
                elif failure == "floor":
                    controller.robot.floor = lambda pose, positions: 0.285
                elif failure == "sweep":
                    controller.robot.floor = lambda pose, positions: (
                        0.4 if any(0.05 < q[0] < 0.1 for q in positions) else 0.05
                    )
                else:
                    controller.z_floor_m = 0.285
                result = execute_grasp_plan(controller, _plan(), np.eye(4))
                self.assertTrue(result.motion_blocked)
                self.assertNotIn("open", controller.robot.events)
                self.assertNotIn("move", controller.robot.events)

    def test_runtime_floor_ik_wait_and_measured_following_failure_stop_before_close(self):
        for failure in ("floor", "ik", "wait", "measured", "open_unsettled"):
            with self.subTest(failure=failure):
                controller = _Controller()
                robot = controller.robot
                if failure == "floor":
                    robot.floor = lambda pose, positions: 1 if "open" in robot.events else 0.05
                elif failure == "ik":
                    robot.waypoint_ok = False
                elif failure == "wait":
                    robot.reached = False
                elif failure == "measured":
                    robot.follow = False
                else:
                    robot.open_settles = False
                result = execute_grasp_plan(controller, _plan(), np.eye(4))
                self.assertTrue(result.motion_blocked)
                self.assertNotIn("close", robot.events)
                self.assertIn("abort", robot.events)
                np.testing.assert_allclose(controller.target_pose, robot.pose)

    def test_arrival_check_allows_a_short_settle_lag(self):
        controller = _Controller()
        robot = controller.robot
        pending = {"pose": None}
        reads = {"n": 0}

        def update(pose):
            pending["pose"] = np.asarray(pose).copy()
            robot.targets.append(np.asarray(pose).copy())

        def get():
            reads["n"] += 1
            if pending["pose"] is not None and reads["n"] % 4 == 0:
                robot.pose = pending["pose"].copy()
            return robot.pose.copy()

        robot.update_desired_ee_pose = update
        robot.get_ee_pose = get
        result = execute_grasp_plan(controller, _plan(), np.eye(4))
        self.assertFalse(result.motion_blocked, result.note)

    def test_unsettled_close_is_kept_as_contact_for_the_verification_lift(self):
        """A position-controlled hand stops on the fruit before reaching the plan pose."""
        controller = _Controller()
        controller.robot.close_settles = False
        result = execute_grasp_plan(controller, _plan(), np.eye(4))
        self.assertFalse(result.motion_blocked, result.note)
        self.assertTrue(result.skill_closed)
        self.assertFalse(result.done)
        self.assertEqual(result.skill_record["close_settle"], "unsettled")
        self.assertEqual(result.skill_record["status"], "closed_unverified")
        self.assertEqual(result.skill_record["hand_feedback"]["hand_action_status"], "unsettled")
        self.assertIn("contact", result.note)
        self.assertNotIn("abort", controller.robot.events)

    def test_wrist_drift_during_hand_changes_cannot_bypass_waypoint_guards(self):
        for closed in (False, True):
            with self.subTest(closed=closed):
                controller = _Controller()
                controller.robot.hand_drift[closed] = 0.01
                result = execute_grasp_plan(controller, _plan(), np.eye(4))
                self.assertTrue(result.motion_blocked)
                self.assertEqual(result.skill_closed, closed)
                if not closed:
                    self.assertNotIn("move", controller.robot.events)

    def test_driver_fault_propagates_after_batch_hold(self):
        controller = _Controller()
        controller.robot.hand_error = RuntimeError("driver fault")
        with self.assertRaisesRegex(RuntimeError, "driver fault"):
            execute_grasp_plan(controller, _plan(), np.eye(4))
        self.assertIn("abort", controller.robot.events)
        self.assertNotIn("move", controller.robot.events)

    def test_timeout_prevents_first_hand_command(self):
        controller = _Controller()
        with patch("core.linker.grasp_execution.time.monotonic", side_effect=[0, 100]):
            result = execute_grasp_plan(controller, _plan(), np.eye(4))
        self.assertTrue(result.motion_blocked)
        self.assertIn("timeout", result.note)
        self.assertNotIn("open", controller.robot.events)

    def test_pending_cancellation_prevents_all_hand_and_arm_commands(self):
        controller = _Controller()
        result = execute_grasp_plan(
            controller, _plan(), np.eye(4), cancel_requested=lambda: True,
        )
        self.assertTrue(result.motion_blocked)
        self.assertFalse(result.skill_closed)
        self.assertIn("cancelled", result.note)
        self.assertIn("abort", controller.robot.events)
        for command in ("open", "close", "move"):
            self.assertNotIn(command, controller.robot.events)

    def test_settings_reject_unbounded_or_ambiguous_values(self):
        for key, value in (("timeout_s", float("inf")), ("max_waypoints", 2.5),
                           ("translation_step_m", 0.02), ("max_translation_m", 1),
                           ("max_rotation_rad", 2), ("hand_duration_s", 4),
                           ("pregrasp_height_m", False),
                           ("pregrasp_side_m", False),
                           ("pregrasp_height_m", 0.14),
                           ("gross_max_translation_m", 2),
                           ("gross_max_translation_m", 0.10),
                           ("gross_max_rotation_rad", 4),
                           ("gross_max_rotation_rad", 0.5),
                           ("gross_translation_step_m", 0.03),
                           ("gross_max_waypoints", 2.5),
                           ("approach_mode", "bad"),
                           ("joint_speed_rad_s", 0),
                           ("joint_speed_rad_s", 3)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                GraspExecutionSettings(**{key: value})


class GraspRigApiTests(unittest.TestCase):
    def test_full_path_ik_advances_preview_seed_without_mutating_live_targets(self):
        rig = _rig()
        side = "left"
        before = rig.arm_target(side)
        path = [np.array([x, 0, 0.3, 0, 0, 0, 1.0]) for x in (0.2, 0.4, 0.6)]
        self.assertTrue(rig.preview_ee_path(side, path))
        np.testing.assert_allclose(rig.arm_target(side), before)
        self.assertEqual([seed[0] for seed in rig._ik[side].calls], [0.1, 0.2, 0.4])

    def test_solve_ee_joints_returns_an_endpoint_without_moving_targets(self):
        rig = _rig()
        side = "left"
        before = rig.arm_target(side)
        joints = rig.solve_ee_joints(
            side, np.array([0.2, 0.0, 0.3, 0.0, 0.0, 0.0, 1.0])
        )
        self.assertIsNotNone(joints)
        np.testing.assert_allclose(rig.arm_target(side), before)

    def test_grasp_contract_requires_active_calibrated_guard_and_copies_backend_limits(self):
        rig = LinkerRig(LinkerRigConfig(preset_path="unused", verbose=False))
        lower, upper = np.zeros(6), np.ones(6)
        rig.robot = SimpleNamespace(
            config=SimpleNamespace(hand_for=lambda side: SimpleNamespace(model="o6")),
            hands={"right": SimpleNamespace(
                joint_names=DEFAULT_ACTIVE_JOINTS, limits=lambda: (lower, upper),
            )},
        )
        with self.assertRaisesRegex(ValueError, "guard"):
            rig.grasp_hand_contract("right")
        rig._hand_kin["right"] = SimpleNamespace(
            mount_rotation=np.eye(3), mount_xyz=np.array([0, 0, 0.03]), base_link="rh_hand_base_link",
        )
        contract = rig.grasp_hand_contract("right")
        contract["upper"][:] = 7
        np.testing.assert_allclose(upper, np.ones(6))
        np.testing.assert_allclose(contract["T_tcp_palm"][:3, 3], [0, 0, 0.03])
        rig.set_hand_guard_suspended(True)
        with self.assertRaisesRegex(ValueError, "guard"):
            rig.grasp_hand_contract("right")

    def test_transient_pose_lookup_does_not_load_station_library(self):
        rig = LinkerRig(LinkerRigConfig(preset_path="unused", verbose=False))
        entry = object()
        rig._transient_pose_entries["right", "adaptive_test"] = entry
        self.assertIs(rig._pose_entry("right", "adaptive_test"), entry)
        self.assertEqual(rig._pose_entries, {})

    def test_temporary_pose_is_removed_on_failure_without_touching_saved_library(self):
        rig = LinkerRig(LinkerRigConfig(preset_path="unused", verbose=False))
        rig.grasp_hand_contract = Mock(return_value={
            "model": "o6", "lower": np.zeros(6), "upper": np.ones(6),
        })
        rig._pose_entries = {"right": {"saved": object()}}
        saved = rig._pose_entries["right"].copy()
        fake_poses = SimpleNamespace(PoseDraft=SimpleNamespace, draft_entry=Mock(return_value=object()))
        package = ModuleType("linker_lerobot")
        hands = ModuleType("linker_lerobot.hands")
        hands.poses = fake_poses
        package.hands = hands
        with patch.dict("sys.modules", {"linker_lerobot": package, "linker_lerobot.hands": hands}):
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                with rig.temporary_hand_pose("right", np.ones(6) * 0.2, 1.0) as primitive:
                    name = primitive.split(":", 1)[1]
                    self.assertIs(rig._pose_entry("right", name), fake_poses.draft_entry.return_value)
                    raise RuntimeError("interrupted")
        self.assertEqual(rig._transient_pose_entries, {})
        self.assertEqual(rig._pose_entries["right"], saved)


if __name__ == "__main__":
    unittest.main()
