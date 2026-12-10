"""Execute portable LinkerGrasp plans through Show-Harness's connected Linker rig.

This adapter supports left and right O6 plans with explicit side contracts. It
commands the six independently driven joints; the five passive plan joints are
metadata, while collision floors use the
station URDF's actual mechanical couplings. A completed close is not evidence of
retention. The harness must observe and verify before lifting or advancing stages.
"""
from __future__ import annotations

import time
from collections.abc import Mapping
from dataclasses import dataclass, fields
from math import ceil, isfinite
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from core.linker.hand_kinematics import DEFAULT_ACTIVE_JOINTS
from core.linker.linker_interface import MotionBlockedError
from interpreters.real_atomic_controller import AtomicStepResult
from linker_lerobot.perception import CAMERA_FRAME

PLAN_SCHEMA = "universal-retarget/hand-grasp-plan/v2"
LEFT_PLAN_SCHEMA = "show-harness/o6-left-grasp-plan/v1"
O6_PASSIVE_JOINTS = ("thumb_ip", "index_dip", "middle_dip", "ring_dip", "pinky_dip")
O6_PLAN_JOINTS = frozenset("rh_" + name for name in (*DEFAULT_ACTIVE_JOINTS, *O6_PASSIVE_JOINTS))


@dataclass(frozen=True)
class GraspExecutionSettings:
    """Bounded approach settings; metres, radians and seconds throughout.

    The approach is split like the original LinkerGrasp pipeline: a gross move
    to a pregrasp above and to the side of the grasp (same orientation), then a
    fine local approach to the grasp. The fine budget covers the pregrasp offset.
    """

    pregrasp_height_m: float = 0.10
    pregrasp_side_m: float = 0.10
    approach_mode: str = "cartesian"
    joint_speed_rad_s: float = 0.5
    # Joint mode uses the driver's SDK MoveAbsJ action (controller-side trajectory),
    # the same execution path as the initial-pose restore and the original
    # LinkerGrasp. The SDK's acceleration command accepts 0.2..1.5; velocity stays at
    # or below the restore's 0.2 bound for smooth, contained grasp moves.
    sdk_velocity_scale: float = 0.2
    sdk_acceleration_scale: float = 0.5
    translation_step_m: float = 0.005
    rotation_step_rad: float = 0.05
    # Peak Cartesian speed of the smootherstep fine approach along the sampled
    # straight line. The path is pre-solved into joint waypoints, so no IK runs
    # mid-motion; the joint-speed cap can stretch the duration further.
    fine_speed_m_s: float = 0.05
    max_translation_m: float = 0.15
    max_rotation_rad: float = 0.8
    max_waypoints: int = 80
    gross_max_translation_m: float = 0.50
    gross_max_rotation_rad: float = 3.0
    gross_translation_step_m: float = 0.005
    gross_rotation_step_rad: float = 0.05
    gross_max_waypoints: int = 200
    timeout_s: float = 60.0
    hand_duration_s: float = 1.0
    hand_timeout_s: float = 4.0

    def __post_init__(self) -> None:
        for item in fields(self):
            if item.name == "approach_mode":
                continue
            value = getattr(self, item.name)
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not isfinite(value) or value <= 0):
                raise ValueError(f"execution.{item.name} must be finite and positive")
        if self.approach_mode not in ("cartesian", "joint"):
            raise ValueError("execution.approach_mode must be 'cartesian' or 'joint'")
        if self.joint_speed_rad_s > 2.0:
            raise ValueError("execution.joint_speed_rad_s must be at most 2.0 rad/s")
        if not 0.0 < self.sdk_velocity_scale <= 0.2:
            raise ValueError("execution.sdk_velocity_scale must be in (0, 0.2]")
        if not 0.2 <= self.sdk_acceleration_scale <= 1.5:
            raise ValueError("execution.sdk_acceleration_scale must be in [0.2, 1.5]")
        if type(self.max_waypoints) is not int or not 1 <= self.max_waypoints <= 200:
            raise ValueError("execution.max_waypoints must be an integer from 1 to 200")
        if type(self.gross_max_waypoints) is not int or not 1 <= self.gross_max_waypoints <= 500:
            raise ValueError("execution.gross_max_waypoints must be an integer from 1 to 500")
        if self.translation_step_m > 0.01 or self.rotation_step_rad > 0.1:
            raise ValueError("execution steps must be at most 10 mm and 0.1 rad")
        if self.gross_translation_step_m > 0.02 or self.gross_rotation_step_rad > 0.1:
            raise ValueError("execution gross steps must be at most 20 mm and 0.1 rad")
        if self.max_translation_m > 0.3 or self.max_rotation_rad > np.pi / 2:
            raise ValueError("execution travel budgets must be at most 0.3 m and pi/2 rad")
        if self.gross_max_translation_m > 1.0 or self.gross_max_rotation_rad > np.pi:
            raise ValueError("execution gross budgets must be at most 1.0 m and pi rad")
        if (self.gross_max_translation_m < self.max_translation_m
                or self.gross_max_rotation_rad < self.max_rotation_rad):
            raise ValueError("execution gross budgets must cover the fine budgets")
        pregrasp_offset = float(np.hypot(self.pregrasp_height_m, self.pregrasp_side_m))
        if pregrasp_offset > self.max_translation_m + 1e-9:
            raise ValueError("pregrasp offset exceeds the fine translation budget")
        if not 0.2 <= self.hand_duration_s < self.hand_timeout_s <= self.timeout_s <= 120:
            raise ValueError("require 0.2 <= hand_duration_s < hand_timeout_s <= timeout_s <= 120")


def checked_transform(value: Any, name: str) -> np.ndarray:
    """Validate a finite rigid target-from-source transform in metres."""
    matrix = np.asarray(value, dtype=float)
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        raise ValueError(f"{name} must be a finite 4x4 transform")
    if not np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-7, rtol=0):
        raise ValueError(f"{name} has an invalid homogeneous bottom row")
    rotation = matrix[:3, :3]
    if (not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5, rtol=0)
            or not np.isclose(np.linalg.det(rotation), 1, atol=1e-5, rtol=0)):
        raise ValueError(f"{name} rotation must be orthonormal and right handed")
    return matrix.copy()


def _pose(value: Any) -> np.ndarray:
    pose = np.asarray(value, dtype=float)
    if pose.shape != (7,) or not np.isfinite(pose).all() or np.linalg.norm(pose[3:]) < 1e-12:
        raise ValueError("invalid measured TCP pose")
    pose = pose.copy()
    pose[3:] /= np.linalg.norm(pose[3:])
    return pose


def _checked_joints(value: Any, contract: Mapping[str, Any]) -> np.ndarray:
    q = np.asarray(value, dtype=float)
    lower, upper = np.asarray(contract["lower"]), np.asarray(contract["upper"])
    if (q.shape != (6,) or lower.shape != q.shape or upper.shape != q.shape
            or not np.isfinite([q, lower, upper]).all() or np.any(lower > upper)):
        raise ValueError("invalid O6 hand joints or backend limits")
    # LinkerGrasp serializes float32 solver limits as float64 (1.6 -> 1.600000024).
    tolerance = 1e-6
    if np.any(q < lower - tolerance) or np.any(q > upper + tolerance):
        raise ValueError("planned hand joints exceed live backend limits")
    return np.clip(q, lower, upper)


def _targets(
    plan: Mapping[str, Any], transform: Any, contract: Mapping[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    if not isinstance(plan, Mapping) or plan.get("schema") not in (PLAN_SCHEMA, LEFT_PLAN_SCHEMA):
        raise ValueError("unsupported portable hand grasp plan schema")
    side = "left" if plan["schema"] == LEFT_PLAN_SCHEMA else "right"
    prefix = "lh_" if side == "left" else "rh_"
    if plan.get("robot") != "o6" or plan.get("hand_side") != side:
        raise ValueError(f"plan schema requires the {side} O6 hand")
    if contract["model"] != "o6" or contract["side"] != side:
        raise ValueError(f"connected hand must match the plan's {side} O6")
    if side == "left" and plan.get("planning_method") != "mirrored_rgbd_hug_left_dexpilot":
        raise ValueError("left grasp requires restored geometry and left-hand retargeting")
    if plan.get("camera_frame") != CAMERA_FRAME:
        raise ValueError("plan camera_frame does not match the calibrated capture")
    if plan.get("palm_frame") != prefix + "hand_base_link" or contract["palm_frame"] != plan["palm_frame"]:
        raise ValueError("plan palm_frame does not match the calibrated hand mount")
    if plan.get("length_unit") != "m" or plan.get("joint_unit") != "rad":
        raise ValueError("plan units must be metres and radians")
    if plan.get("transform_convention") != "T_target_source maps column vectors":
        raise ValueError("unknown transform convention")
    if (plan.get("retarget_backend") != "dexpilot" or type(plan.get("candidate_count")) is not int
            or plan.get("candidate_count") != 1 or not isinstance(plan.get("candidate_id"), str)
            or not plan["candidate_id"].strip()):
        raise ValueError("plan must identify one dexpilot grasp candidate")
    if plan.get("arm_motion_planned") is not False or plan.get("hardware_commands_generated") is not False:
        raise ValueError("portable hand plan cannot include hardware commands or arm motion")
    names = plan.get("joint_names")
    expected_names = {prefix + name for name in (*DEFAULT_ACTIVE_JOINTS, *O6_PASSIVE_JOINTS)}
    if (not isinstance(names, list) or any(not isinstance(name, str) for name in names)
            or len(names) != 11 or set(names) != expected_names):
        raise ValueError(f"plan joint_names must name all 11 unique {side} O6 joints")
    values = np.asarray(plan.get("grasp_qpos_rad"), dtype=float)
    if values.shape != (11,) or not np.isfinite(values).all():
        raise ValueError("grasp_qpos_rad must contain 11 finite radians")
    backend_names = tuple(contract["joint_names"])
    if len(backend_names) != 6 or set(backend_names) != set(DEFAULT_ACTIVE_JOINTS):
        raise ValueError("connected O6 backend has unsupported active joint names")
    by_name = dict(zip(names, values))
    q = _checked_joints([by_name[prefix + name] for name in backend_names], contract)
    target = checked_transform(transform, "T_world_camera") @ checked_transform(
        plan.get("T_camera_palm_grasp"), "T_camera_palm_grasp",
    ) @ np.linalg.inv(checked_transform(contract["T_tcp_palm"], "T_tcp_palm"))
    target = checked_transform(target, "T_world_tcp_grasp")
    return np.concatenate([target[:3, 3], Rotation.from_matrix(target[:3, :3]).as_quat()]), q


def _motion_hint(delta: np.ndarray) -> str:
    moves = []
    if abs(delta[0]) >= 0.01:
        moves.append(f"{'MV_BACK' if delta[0] < 0 else 'MV_FWD'} {abs(delta[0]) * 100:.0f} cm")
    if abs(delta[1]) >= 0.01:
        moves.append(f"{'MV_LEFT' if delta[1] > 0 else 'MV_RIGHT'} {abs(delta[1]) * 100:.0f} cm")
    if abs(delta[2]) >= 0.01:
        moves.append(f"{'MV_DOWN' if delta[2] < 0 else 'MV_UP'} {abs(delta[2]) * 100:.0f} cm")
    return f"; move closer first (approx. {', '.join(moves)})" if moves else ""


def _segment_path(
    before: np.ndarray, after: np.ndarray, *, translation_step: float,
    rotation_step: float, max_translation: float, max_rotation: float,
    max_waypoints: int, label: str,
) -> list[np.ndarray]:
    if not isfinite(translation_step + rotation_step) or min(translation_step, rotation_step) <= 0:
        raise ValueError("controller motion step limits must be finite and positive")
    delta = after[:3] - before[:3]
    rotations = Rotation.from_quat([before[3:], after[3:]])
    travel = float(np.linalg.norm(delta))
    rotation = float((rotations[1] * rotations[0].inv()).magnitude())
    if travel > max_translation + 1e-9 or rotation > max_rotation + 1e-9:
        raise ValueError(
            f"{label} exceeds translation or rotation budget; "
            f"planned path {travel * 100:.1f} cm / {np.degrees(rotation):.0f} deg vs "
            f"{max_translation * 100:.0f} cm / {np.degrees(max_rotation):.0f} deg"
            f"{_motion_hint(delta)}; reposition and reobserve"
        )
    count = max(1, ceil(travel / translation_step), ceil(rotation / rotation_step))
    if count > max_waypoints:
        raise ValueError(f"{label} exceeds max_waypoints ({count} > {max_waypoints})")
    interpolate = Slerp([0, 1], rotations)
    return [
        np.concatenate([before[:3] + fraction * delta, interpolate(fraction).as_quat()])
        for fraction in np.linspace(0, 1, count + 1)[1:]
    ]


def _fine_waypoints(
    pregrasp: np.ndarray, grasp: np.ndarray, cfg: GraspExecutionSettings, controller: Any,
) -> list[np.ndarray]:
    """The straight-line pregrasp -> grasp approach at the grasp orientation."""
    return _segment_path(
        pregrasp, grasp,
        translation_step=min(cfg.translation_step_m, float(controller.max_position_delta_m)),
        rotation_step=min(cfg.rotation_step_rad, float(controller.max_rotation_delta_rad)),
        max_translation=cfg.max_translation_m,
        max_rotation=cfg.max_rotation_rad,
        max_waypoints=cfg.max_waypoints,
        label="local grasp path",
    )


def _check_joint_segment(
    robot, start, end, hand_samples: list[np.ndarray], check_floor,
    step_rad: float = 0.01,
) -> None:
    """Pre-check a joint-space SDK segment against the hand/table guard.

    The SDK executes the segment on the controller, so the harness's per-tick hand
    guard cannot run during the move. Sample the joint line densely (the controller's
    MoveAbsJ follows this line) and apply the same hand-geometry floor used for
    Cartesian paths before any motion starts.
    """
    start = np.asarray(start, dtype=float)
    end = np.asarray(end, dtype=float)
    if start.shape != end.shape or not np.isfinite(start).all() or not np.isfinite(end).all():
        raise MotionBlockedError("invalid joint-space SDK segment")
    distance = float(np.max(np.abs(end - start)))
    steps = max(1, int(np.ceil(distance / float(step_rad))))
    for index in range(steps + 1):
        q = start + (end - start) * (index / steps)
        pose = np.asarray(robot.rig.ee_pose(robot.side, q), dtype=float)
        check_floor(pose, hand_samples)


def _path(
    start: np.ndarray, grasp: np.ndarray, cfg: GraspExecutionSettings,
    controller: Any, side: str,
) -> tuple[list[np.ndarray], np.ndarray, int, int]:
    pregrasp = grasp.copy()
    # Original LinkerGrasp pregrasp geometry: world +Z above and world ±Y to
    # the side (right = -Y, left = +Y), keeping the grasp orientation. The
    # fine path is then only the pregrasp offset, not the whole approach.
    pregrasp[2] += cfg.pregrasp_height_m
    pregrasp[1] += (-1.0 if side == "right" else 1.0) * cfg.pregrasp_side_m
    gross = _segment_path(
        start, pregrasp,
        translation_step=min(cfg.gross_translation_step_m, float(controller.max_position_delta_m)),
        rotation_step=min(cfg.gross_rotation_step_rad, float(controller.max_rotation_delta_rad)),
        max_translation=cfg.gross_max_translation_m,
        max_rotation=cfg.gross_max_rotation_rad,
        max_waypoints=cfg.gross_max_waypoints,
        label="gross approach",
    )
    fine = _fine_waypoints(pregrasp, grasp, cfg, controller)
    return gross + fine, pregrasp, len(gross), len(fine)


def _hand_samples(start: np.ndarray, end: np.ndarray) -> list[np.ndarray]:
    return [start + t * (end - start) for t in np.linspace(0, 1, 33)]


def execute_grasp_plan(
    controller: Any, plan: Mapping[str, Any], T_world_camera: Any,
    settings: GraspExecutionSettings | None = None,
    *, cancel_requested=None,
) -> AtomicStepResult:
    """Run open, guarded approach and close using the already-connected rig.

    Invalid plans and blocked motion return ``motion_blocked=True``. Driver faults
    propagate after the rig holds the shared motion batch. No post-grasp lift occurs;
    ``skill_closed`` records a close attempt, never success at retaining an object.
    """
    cfg = settings if settings is not None else GraspExecutionSettings()
    if not isinstance(cfg, GraspExecutionSettings):
        raise TypeError("settings must be GraspExecutionSettings")
    robot = controller.robot
    result = AtomicStepResult(token="ADAPTIVE_GRASP", kind="gripper", done=False)
    result.skill_record = {
        "skill": "linker_grasp", "status": "validating", "object_grasp_state": "unverified",
    }
    deadline = time.monotonic() + cfg.timeout_s

    def check_time() -> float:
        if cancel_requested is not None and cancel_requested():
            raise MotionBlockedError("adaptive grasp cancelled by operator input")
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise MotionBlockedError("adaptive grasp execution timeout")
        if robot.motion_block_reason:
            raise MotionBlockedError(str(robot.motion_block_reason))
        return remaining

    def check_floor(pose: np.ndarray, joints: list[np.ndarray]) -> None:
        check_time()
        floor = float(robot.planned_hand_floor(pose, joints))
        if controller.z_floor_m is not None:
            floor = max(floor, float(controller.z_floor_m))
        if not isfinite(floor) or pose[2] < floor - 1e-6:
            raise MotionBlockedError("adaptive grasp hand trajectory violates the table clearance floor")

    def check_arrival(target: np.ndarray) -> None:
        config = robot.rig.config
        deadline = time.monotonic() + 0.5
        while True:
            check_time()
            measured = _pose(robot.get_ee_pose())
            error = float(np.linalg.norm(measured[:3] - target[:3]))
            residual = Rotation.from_quat(measured[3:]) * Rotation.from_quat(target[3:]).inv()
            angle = float(residual.magnitude())
            if (error <= config.ik_position_tolerance_m
                    and angle <= config.ik_orientation_tolerance_rad):
                return
            if time.monotonic() >= deadline:
                raise MotionBlockedError(
                    "measured adaptive grasp waypoint error exceeds rig tolerances; "
                    f"offset {error * 1000:.1f} mm / {np.degrees(angle):.2f} deg"
                )
            time.sleep(0.02)

    with robot.motion_batch():
        try:
            robot.invalidate_commanded_pose()
            controller.sync_from_robot()
            result.pre_pose = _pose(robot.get_ee_pose())
            contract = robot.grasp_hand_contract()
            grasp, close_q = _targets(plan, T_world_camera, contract)
            result.target_pose = grasp.copy()
            result.intended_delta_m = grasp[:3] - result.pre_pose[:3]
            result.intended_rotation_vector_rad = (
                Rotation.from_quat(grasp[3:]) * Rotation.from_quat(result.pre_pose[3:]).inv()
            ).as_rotvec()
            if getattr(robot, "hand_closed", None) is True:
                raise ValueError("adaptive grasp cannot reopen a hand with a pending closed grasp")
            current_q = _checked_joints(robot.get_hand_joint_positions(), contract)
            open_q = _checked_joints(robot.release_hand_positions(), contract)
            yaw_index = tuple(contract["joint_names"]).index("thumb_cmc_yaw")
            open_q[yaw_index] = close_q[yaw_index]
            side_sign = -1.0 if contract["side"] == "right" else 1.0
            pregrasp = grasp.copy()
            pregrasp[2] += cfg.pregrasp_height_m
            pregrasp[1] += side_sign * cfg.pregrasp_side_m
            joint_mode = cfg.approach_mode == "joint"
            pregrasp_joints = grasp_joints = None
            waypoints = None
            if joint_mode:
                # LinkerGrasp's arm adapter solves both endpoints and commands
                # joint-space MoveJ/MoveAbsJ, not a Cartesian waypoint loop.
                # The per-step IK jump guard belongs to Cartesian streaming; a
                # MoveJ endpoint is legitimately many joint radians away, and
                # the original pipeline does not reject it. Position,
                # orientation and floor checks still run on the endpoints.
                pregrasp_joints = robot.solve_ee_joints(pregrasp, check_jump=False)
                if pregrasp_joints is None:
                    raise MotionBlockedError("LinkerGrasp IK rejected the pregrasp endpoint")
                grasp_joints = robot.solve_ee_joints(
                    grasp, seed=pregrasp_joints, check_jump=False
                )
                if grasp_joints is None:
                    raise MotionBlockedError("LinkerGrasp IK rejected the grasp endpoint")
                check_floor(result.pre_pose, _hand_samples(current_q, open_q))
                check_floor(pregrasp, [open_q])
                check_floor(grasp, _hand_samples(open_q, close_q))
                # Two controller-side MoveAbsJ segments: pregrasp, then grasp.
                waypoint_count, gross_count, fine_count = 2, 1, 1
            else:
                waypoints, pregrasp, gross_count, fine_count = _path(
                    result.pre_pose, grasp, cfg, controller, contract["side"]
                )
                check_floor(result.pre_pose, _hand_samples(current_q, open_q))
                for pose in waypoints:
                    check_floor(pose, [open_q])
                check_floor(grasp, _hand_samples(open_q, close_q))
                if not robot.preview_ee_path(waypoints):
                    raise MotionBlockedError("IK rejected the complete adaptive grasp path")
                waypoint_count = len(waypoints)
            result.skill_record.update(
                hand_side=contract["side"], palm_frame=contract["palm_frame"], plan_schema=plan["schema"],
                candidate_id=plan["candidate_id"], approach_mode=cfg.approach_mode,
                fine_approach="straight_line",
                waypoint_count=waypoint_count,
                gross_waypoint_count=gross_count, fine_waypoint_count=fine_count,
                pregrasp_pose=pregrasp.tolist(),
                pregrasp_offset_m=[
                    0.0, side_sign * cfg.pregrasp_side_m, cfg.pregrasp_height_m
                ],
                active_joint_names=list(contract["joint_names"]),
                passive_joints="mechanically coupled by station URDF; not independently commanded",
                status="opening",
            )
            if joint_mode:
                result.skill_record["pregrasp_joints"] = np.asarray(pregrasp_joints).tolist()
                result.skill_record["grasp_joints"] = np.asarray(grasp_joints).tolist()
            check_floor(_pose(robot.get_ee_pose()), _hand_samples(robot.get_hand_joint_positions(), open_q))
            robot.execute_hand_pose(
                open_q, closed=False, duration_s=cfg.hand_duration_s,
                timeout_s=min(cfg.hand_timeout_s, check_time()),
            )
            feedback = robot.hand_feedback()
            if (feedback.get("gripper_command_name") != "OPEN"
                    or feedback.get("hand_action_status") != "completed"):
                raise MotionBlockedError("adaptive grasp opening did not settle")
            check_arrival(result.pre_pose)
            result.skill_record["status"] = "approaching"
            if joint_mode:
                measured = getattr(robot, "get_joint_positions", None)
                if not callable(measured):
                    raise MotionBlockedError(
                        "joint approach requires measured arm joint positions"
                    )
                start_joints = np.asarray(measured(), dtype=float)
                result.skill_record.update(
                    fine_approach="sdk_move_abs_j",
                    waypoint_count=2, gross_waypoint_count=1, fine_waypoint_count=1,
                    sdk_velocity_scale=cfg.sdk_velocity_scale,
                    sdk_acceleration_scale=cfg.sdk_acceleration_scale,
                )
                # The SDK MoveAbsJ hands the arm to the controller, so the harness's
                # per-tick hand/table guard cannot run during the move. Check both
                # joint-space segments completely before starting either one.
                _check_joint_segment(
                    robot, start_joints, pregrasp_joints, [open_q], check_floor
                )
                _check_joint_segment(
                    robot, pregrasp_joints, grasp_joints, [open_q], check_floor
                )
                # Controller-side MoveAbsJ: same execution path as the initial-pose
                # restore and the original LinkerGrasp. The JTC stream is paused by
                # the rig, so no client-side scheduling can shape the motion.
                robot.sdk_move_arm(
                    pregrasp_joints,
                    velocity_scale=cfg.sdk_velocity_scale,
                    acceleration_scale=cfg.sdk_acceleration_scale,
                    timeout_s=min(cfg.timeout_s, check_time()),
                )
                check_arrival(pregrasp)
                robot.sdk_move_arm(
                    grasp_joints,
                    velocity_scale=cfg.sdk_velocity_scale,
                    acceleration_scale=cfg.sdk_acceleration_scale,
                    timeout_s=min(cfg.timeout_s, check_time()),
                )
                check_arrival(grasp)
            else:
                for pose in waypoints:
                    check_floor(pose, [robot.get_hand_joint_positions(), open_q])
                    if not robot.preview_ee_target(pose):
                        raise MotionBlockedError("IK rejected an adaptive grasp waypoint")
                    robot.update_desired_ee_pose(pose)
                    if not robot.last_ik_ok:
                        raise MotionBlockedError("IK rejected an adaptive grasp setpoint")
                    wait_timeout = min(controller.reach_timeout_s, check_time())
                    if not robot.wait_reached(controller.reach_tolerance_rad, wait_timeout):
                        raise MotionBlockedError("adaptive grasp arm did not reach its waypoint")
                    check_arrival(pose)
            check_floor(_pose(robot.get_ee_pose()), _hand_samples(robot.get_hand_joint_positions(), close_q))
            result.skill_record["status"] = "closing"
            close_timeout = min(cfg.hand_timeout_s, check_time())
            result.skill_closed = True
            robot.execute_hand_pose(
                close_q, closed=True, duration_s=cfg.hand_duration_s,
                timeout_s=close_timeout,
            )
            check_time()
            feedback = robot.hand_feedback()
            result.skill_record["hand_feedback"] = feedback
            if not joint_mode:
                check_arrival(grasp)
            settled = (
                feedback.get("gripper_command_name") == "CLOSED"
                and feedback.get("hand_action_status") == "completed"
            )
            if not settled and feedback.get("hand_action_status") != "unsettled":
                raise MotionBlockedError(
                    "adaptive grasp close did not settle; fresh observation is required"
                )
            result.skill_record["status"] = "closed_unverified"
            if settled:
                result.note = (
                    "Adaptive hand close completed; retention requires fresh visual verification."
                )
            else:
                # A position-controlled hand that stops short of the planned
                # close pose is the normal contact signature when the fruit is
                # between the fingers. Keep the close target: the bounded
                # verification lift and the visual check decide retention, and
                # an empty or jammed close is reported EMPTY there.
                result.skill_record["close_settle"] = "unsettled"
                result.note = (
                    "Adaptive hand close stopped on contact; retention requires one small "
                    "verification lift and fresh visual evidence."
                )
        except (ValueError, MotionBlockedError) as exc:
            robot.abort_motion(str(exc))
            result.motion_blocked = True
            result.note = str(exc)
            result.skill_record.update(status="blocked", reason=str(exc))
        controller.sync_from_robot()
        result.post_pose = _pose(robot.get_ee_pose())
        result.gripper_closed = controller.gripper_closed
    return result
