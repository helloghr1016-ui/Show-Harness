"""One shared linker_lerobot robot (both arms + both hands) behind per-arm robot views.

Show-Harness controllers drive a duck-typed per-arm robot (``get_ee_pose`` /
``update_desired_ee_pose`` / ``get_gripper_position`` / ``control_gripper``). The linker
rig is ONE ``LinkerArmHandRobot(side=both)`` whose ``send_action`` takes every joint at
once, so this module splits it:

* :class:`LinkerRig` owns the robot and a single command thread. Each tick (50 Hz) it
  sends ONE ``send_action`` with the latest arm and hand targets of both sides, so the
  two arm threads of the dual runner never overwrite each other. ``send_action`` keeps
  its own safety chain (``max_relative_target``, JointGuard / limits, rate limit).
* :class:`LinkerArmView` is the per-arm facade the controllers see. A Cartesian setpoint
  is turned into a joint target by damped-least-squares IK (``DlsIkSolver``, null space
  pulled toward the BEGIN joints); a gesture runs a ``HandPrimitiveRunner`` primitive on
  the command thread until it settles.

The hand has no jaw width, so :meth:`LinkerArmView.get_gripper_position` reports a
pseudo width ``open_width_m * (1 - mean finger flexion)`` (thumb excluded) for logs and
the proprioception text; open/closed state comes from the last hand command instead.

Faults: ``TargetValidationPending`` (the driver is still validating a target) skips the
tick. Stale feedback is tolerated for ``stale_grace_s``; any other error requests a
group hold, latches the fault and stops commanding. Every later call then raises.

Unreachable Cartesian targets cancel the current motion batch, hold both arms and
hands at measured joints, and retain a reason for the next planner prompt. A new
outer motion batch can retry from the new measured pose; driver faults still latch.
"""
from __future__ import annotations

import json
import os
import threading
import time
from contextlib import AbstractContextManager, contextmanager
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, Optional
from uuid import uuid4
from xml.etree import ElementTree

import numpy as np

from core.linker.hand_kinematics import (
    DEFAULT_CLEARANCE_M,
    HandKinematics,
    matrix_to_quaternion,
    primitive_joint_trajectory,
    quaternion_to_matrix,
    rpy_to_matrix,
    validate_hand_table_calibrations,
)

SIDES = ("left", "right")


class MotionBlockedError(RuntimeError):
    """A recoverable command refusal that already holds the shared motion batch."""


# Marker in an IK rejection whose solve clipped a joint at the (backend-matched) limit.
# The Linker controller looks for this text to append a rotation relief preview; keep
# both sides on this constant instead of copying the wording.
LIMIT_CLIP_MARKER = "Joint-limit constrained IK"


@dataclass
class LinkerRigConfig:
    """Connection, IK and hand settings for :class:`LinkerRig`."""

    preset_path: str
    mock: bool = False
    control_hz: float = 50.0
    # IK: iterations per setpoint, per-iteration joint step cap, and the largest joint
    # change one setpoint may ask for (a bigger jump means IK flipped branch -> reject).
    ik_iterations: int = 30
    ik_max_joint_step_rad: float = 0.05
    ik_max_jump_rad: float = 0.35
    ik_position_tolerance_m: float = 0.002
    ik_orientation_tolerance_rad: float = 0.035  # ~2 degrees, including yaw-only steps
    ik_null_space_gain: float = 0.1
    # BEGIN joints per side (q_ref for the IK null space and the go_begin target).
    begin_joints: dict[str, list[float]] = field(default_factory=dict)
    begin_speed_rad_s: float = 0.15
    begin_tolerance_rad: float = 0.01
    begin_timeout_s: float = 60.0
    # Hands.
    hand_model: str = "o6"
    grasp_gesture: str = "pinch"
    release_gesture: str = "open"
    gesture_timeout_s: float = 3.0
    hand_speed_scale: float = 1.0
    pose_dir: Optional[str] = None  # $HAND_GESTURE_POSE_DIR when unset in the environment
    open_width_m: float = 0.08
    # Lowest-point hand guard (site config ``hand.floor.<side>``): the O6 URDF, the
    # rigid TCP->hand-base mount, and the table height in the ALIGNED torso/world frame
    # (z up). When present the rig computes the hand's lowest mesh point per command
    # (and per tick) from the measured joints and the wrist orientation, instead of
    # trusting a scalar TCP floor that cannot follow the finger pose.
    hand_floor: dict[str, dict[str, Any]] = field(default_factory=dict)
    floor_clearance_m: float = DEFAULT_CLEARANCE_M
    # Base-frame alignment. The station's arm base frames are NOT z-up (e.g. the left
    # base z points along +world-y and the right along -world-y). Override per side with
    # {xyz, rpy} of the base frame in the station's torso/world frame (the same transform
    # as the driver URDF's world -> <side>_base_link fixed joint, which is used by
    # default). Under this alignment every consumer of the rig (Show-Harness z floors,
    # MV_* directions, the FK hand guard, the prompts) works in a z-up frame.
    base_frames: dict[str, dict[str, Any]] = field(default_factory=dict)
    # Feedback.
    recovery_timeout_s: float = 5.0
    stale_grace_s: float = 0.5
    verbose: bool = True
    active_sides: tuple[str, ...] = SIDES

    def __post_init__(self) -> None:
        if (not isinstance(self.active_sides, (list, tuple)) or not self.active_sides
                or any(side not in SIDES for side in self.active_sides)
                or len(set(self.active_sides)) != len(self.active_sides)):
            raise ValueError("linker.active_sides must contain left, right, or both, without duplicates")
        self.active_sides = tuple(side for side in SIDES if side in self.active_sides)


def load_preset(path: str | Path) -> Any:
    from linker_lerobot.data.models import Preset

    return Preset.model_validate(json.loads(Path(path).read_text(encoding="utf-8")))


def apply_joint_limit_margin(solver: Any, margin_rad: float) -> None:
    """Inset the IK solver limits the way the arm backend clamps its targets.

    The backend refuses/clamps commands within ``joint_limit_margin_rad`` of the
    URDF limit. Solving against the raw limits asks for poses the arm cannot
    execute: the FK lands a millimetre or two short and the target is rejected as
    an IK error near a wrist limit. Keep both layers on the same limits.
    """
    if not np.isfinite(margin_rad) or margin_rad <= 0:
        return
    room = (np.asarray(solver.upper) - np.asarray(solver.lower)) * 0.25
    inset = np.minimum(float(margin_rad), np.maximum(0.0, room))
    solver.lower = np.asarray(solver.lower) + inset
    solver.upper = np.asarray(solver.upper) - inset


def world_joint_origin(
    driver_urdf: str | Path, side: str
) -> tuple[Optional[list[float]], Optional[list[float]]]:
    """``(xyz, rpy)`` of the ``world -> <side>_base_link`` fixed joint of a driver URDF.

    That transform is the arm base frame expressed in the station's torso/world frame,
    i.e. the rotation that makes the physical vertical the world z axis. Returns
    ``(None, None)`` when the file or the joint is missing.
    """
    path = Path(driver_urdf).expanduser()
    if not path.is_file():
        return None, None
    prefix = "l" if side == "left" else "r"
    base_links = (f"{prefix}_base_link", f"{side}_base_link")
    try:
        root = ElementTree.parse(path).getroot()
    except ElementTree.ParseError:
        return None, None
    for joint in root.findall("joint"):
        parent = joint.find("parent")
        child = joint.find("child")
        if parent is None or child is None:
            continue
        child_link = child.get("link") or ""
        if parent.get("link") != "world" or child_link not in base_links:
            continue
        origin = joint.find("origin")
        xyz = [float(v) for v in ((origin.get("xyz") if origin is not None else None) or "0 0 0").split()]
        rpy = [float(v) for v in ((origin.get("rpy") if origin is not None else None) or "0 0 0").split()]
        return xyz, rpy
    return None, None


class LinkerRig:
    """The shared robot, its command thread, and per-side IK / hand runners.

    Frames: the robot model reports the TCP in each arm's own base frame, whose z axis
    is NOT the vertical on this station (the bases are rotated). Every public pose
    (:meth:`ee_pose` / :meth:`set_ee_target` and the views) is in the aligned station
    torso/world frame (z up), built from the driver URDF's ``world -> base`` joint.

    The per-side ``RobotModel`` owns one mutable Pinocchio data buffer, so every
    fk/IK call goes through ``self._lock``. Other code must use :meth:`ee_pose` /
    :meth:`set_ee_target` rather than ``self.robot.get_observation()`` or
    ``self.robot._fk[...].fk`` from another thread: the underlying robot's own
    observation path does not take this lock.
    """

    def __init__(self, config: LinkerRigConfig) -> None:
        self.config = config
        self.robot: Any = None
        self.views: dict[str, LinkerArmView] = {}
        self._lock = threading.RLock()  # every robot call and target update
        self._arm_target: dict[str, np.ndarray] = {}
        self._hand_target: dict[str, np.ndarray] = {}
        self._ik: dict[str, Any] = {}
        self._runners: dict[str, Any] = {}
        self._active: dict[str, Optional[threading.Event]] = {}
        self._gesture_settle_status: dict[str, Optional[str]] = {}
        self._pose_entries: dict[str, dict[str, Any]] = {}
        self._transient_pose_entries: dict[tuple[str, str], Any] = {}
        self._fault: Optional[str] = None
        # Secondary evidence when a measured hold cannot be established. The
        # primary fault stays first: a peer's stale feedback must not replace
        # the arm/driver error that actually stopped the batch.
        self._hold_failure: Optional[str] = None
        self._motion_batch_depth = 0
        self._motion_block_reason: Optional[str] = None
        self._stale_since: Optional[float] = None
        self._stop = threading.Event()
        # Pause the one-point JTC stream while the recording-station
        # SessionPoseDevice owns the arm through the SDK action.
        self._command_pause = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._read_only = False
        self.sides: tuple[str, ...] = ()
        # Primitive names the configured gesture words use; validated at connect.
        self.gesture_primitives: tuple[str, ...] = ()
        # Hand lowest-point guard: per-side FK model + calibrated table height. Empty
        # for a side until hand.floor.<side> has a URDF and a table_z_m.
        self._hand_kin: dict[str, HandKinematics] = {}
        self._hand_table: dict[str, float] = {}
        self._hand_guard_suspended = False
        self._guard_log_t: dict[str, float] = {}
        # base frame -> station torso/world frame (z up), per side. Missing = identity.
        self._t_world_base: dict[str, np.ndarray] = {}
        self._t_base_world: dict[str, np.ndarray] = {}

    # -- lifecycle -----------------------------------------------------------
    def connect(self, *, read_only: bool = False, connect_cameras: bool = True) -> "LinkerRig":
        if not read_only:
            validate_hand_table_calibrations({
                side: entry for side, entry in (self.config.hand_floor or {}).items()
                if side in self.config.active_sides
            })
        from linker_lerobot.robots.linker_arm_hand import LinkerArmHandRobot
        from linker_lerobot.scripts.initial_pose import exclusive, require_recovery_ready
        from linker_lerobot.scripts.policy_session import robot_config

        cfg = self.config
        preset = load_preset(cfg.preset_path)
        connection_config = robot_config(preset, mock=cfg.mock)
        # Select backends before constructing the robot: an inactive side must have
        # no publishers, recovery clients, feedback dependency or motion commands.
        if len(cfg.active_sides) == 1:
            connection_config.side = cfg.active_sides[0]
        if read_only:
            for side in cfg.active_sides:
                if (connection_config.arm_for(side).type != "ros2_joint_trajectory"
                        or connection_config.hand_for(side).type != "ros2_control_forward"):
                    raise ValueError("read-only feedback requires ROS trajectory arms and ROS hands")
            connection_config.cameras = {}
        elif not connect_cameras:
            # Policy images come from the calibrated stereo source; keeping the
            # preset compressed cameras would run three 30 Hz full-resolution
            # decode/resize/encode threads that nothing reads in a headless run.
            connection_config.cameras = {}
            self._log(
                "[linker] preset cameras disabled: calibrated depth supplies the "
                "policy images"
            )
        self._read_only = read_only
        self.robot = LinkerArmHandRobot(connection_config)
        self._log(f"[linker] connecting {'MOCK ' if cfg.mock else ''}robot from {Path(cfg.preset_path).name}")
        if read_only:
            self.robot.connect(calibrate=False, allow_recovery=False)
        elif cfg.mock:
            self.robot.connect()
        else:
            self.robot.connect(allow_recovery=True)
        try:
            self.sides = tuple(s for s in SIDES if s in self.robot.sides)
            if self.sides != cfg.active_sides:
                raise ValueError(f"the preset drives sides {self.robot.sides}; requested {cfg.active_sides}")
            if read_only:
                for side in self.sides:
                    self._setup_frames(side)
                    self.views[side] = LinkerArmView(self, side)
                return self
            period = 1.0 / float(cfg.control_hz)
            for backend in self.robot.arms.values():
                if hasattr(backend, "configure_command_period"):
                    backend.configure_command_period(period)
            exclusive(self.robot)  # refuse if another controller already publishes
            require_recovery_ready(self.robot, timeout_s=cfg.recovery_timeout_s)
            for side in self.sides:
                self._setup_frames(side)
                self._setup_side(side)
                self.views[side] = LinkerArmView(self, side)
                self._setup_hand_guard(side)
            self._validate_gestures()
        except BaseException:
            self.robot.disconnect()
            raise
        self._thread = threading.Thread(target=self._loop, name="linker-command", daemon=True)
        self._thread.start()
        return self

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        if self.robot is not None:
            try:
                self.robot.disconnect()
            except Exception as exc:  # noqa: BLE001 - best-effort cleanup
                self._log(f"[linker] disconnect error: {exc}")
            self.robot = None

    def _log(self, msg: str) -> None:
        if self.config.verbose:
            print(msg)

    # -- setup ---------------------------------------------------------------
    def _setup_frames(self, side: str) -> None:
        """Load the base -> torso/world (z up) alignment for one arm.

        The station's base frames are not z-up (the left base z points along world +y,
        the right along world -y), so Show-Harness's z floors / MV_* / hand guard would
        otherwise act on a horizontal axis. The transform is the driver URDF's
        ``world -> <side>_base_link`` fixed joint, overridable per side with
        ``linker.base_frames.<side>: {xyz, rpy}``.
        """
        override = (self.config.base_frames or {}).get(side)
        xyz = rpy = None
        source = "linker.base_frames"
        if isinstance(override, dict):
            xyz = override.get("xyz")
            rpy = override.get("rpy")
        if xyz is None or rpy is None:
            driver = Path(self.config.preset_path).expanduser().parent / "models" / "driver.urdf"
            found_xyz, found_rpy = world_joint_origin(driver, side)
            if found_xyz is not None:
                xyz, rpy = found_xyz, found_rpy
                source = f"{driver.name}"
        if xyz is None or rpy is None:
            source = "IDENTITY FALLBACK (no world joint and no base_frames entry)"
            # Not verbose-gated: on a station whose base z is not vertical this silently
            # removes the whole z-floor/hand-guard frame, so the operator must see it.
            print(
                f"[linker] WARNING: no base->world alignment for the {side} arm (no world "
                "joint in the station driver.urdf and no linker.base_frames entry); "
                "assuming the base z axis is up"
            )
            transform = np.eye(4)
        else:
            transform = np.eye(4)
            transform[:3, :3] = rpy_to_matrix(rpy)
            transform[:3, 3] = np.asarray(xyz, dtype=float)
        self._t_world_base[side] = transform
        self._t_base_world[side] = np.linalg.inv(transform)
        self._log(
            f"[linker] frame {side}: base->world from {source}: "
            f"xyz {np.round(np.asarray(xyz if xyz is not None else [0.0, 0.0, 0.0]), 3).tolist()} "
            f"rpy_deg {np.round(np.rad2deg(rpy if rpy is not None else [0.0, 0.0, 0.0]), 1).tolist()}"
        )

    def _setup_side(self, side: str) -> None:
        from linker_lerobot.hands.primitive_runner import HandPrimitiveRunner
        from linker_lerobot.kinematics.dls_ik import DlsIkConfig, DlsIkSolver

        cfg = self.config
        q = self.arm_q(side)
        begin = cfg.begin_joints.get(side)
        q_ref = np.asarray(begin, dtype=float) if begin is not None else q.copy()
        # RobotModel built by connect() from the preset's URDF / ee_frame / TCP offset,
        # i.e. the same kinematics the robot reports {side}_ee_* with.
        model = self.robot._fk[side]
        solver = DlsIkSolver(
            model,
            DlsIkConfig(
                iterations=int(cfg.ik_iterations),
                max_joint_step=float(cfg.ik_max_joint_step_rad),
                null_space_gain=float(cfg.ik_null_space_gain),
            ),
            q_ref=q_ref,
        )
        arm_cfg = self.robot.config.arm_for(side)
        apply_joint_limit_margin(
            solver, float(getattr(arm_cfg, "joint_limit_margin_rad", 0.0) or 0.0)
        )
        self._ik[side] = solver
        self._arm_target[side] = q.copy()
        self._hand_target[side] = self.hand_q(side).copy()
        hand_cfg = self.robot.config.hand_for(side)
        model_name = getattr(hand_cfg, "model", None) or cfg.hand_model
        self._runners[side] = HandPrimitiveRunner(
            model_name,
            side,
            float(cfg.control_hz),
            joint_names=list(self.robot.hands[side].joint_names),
            speed_scale=float(cfg.hand_speed_scale),
        )
        self._active[side] = None

    def _validate_gestures(self, extra: tuple[str, ...] = ()) -> None:
        """Fail at connect, not mid-rollout, when a configured primitive does not exist."""
        names = {self.config.grasp_gesture, self.config.release_gesture, *self.gesture_primitives, *extra}
        for side in self.sides:
            supported = set(self._runners[side].supported())
            for name in sorted(names):
                if name.startswith("named_pose:"):
                    self._pose_entry(side, name.split(":", 1)[1])
                elif name not in supported:
                    raise ValueError(
                        f"hand primitive {name!r} is not supported by the {side} hand; "
                        f"supported: {sorted(supported)} or named_pose:<recorded pose>"
                    )

    def _pose_entry(self, side: str, name: str) -> Any:
        transient = self._transient_pose_entries.get((side, name))
        if transient is not None:
            return transient
        if side not in self._pose_entries:
            if not os.environ.get("HAND_GESTURE_POSE_DIR", "").strip() and self.config.pose_dir:
                os.environ["HAND_GESTURE_POSE_DIR"] = str(Path(self.config.pose_dir).expanduser().absolute())
            from linker_lerobot.hands import poses

            model_name = getattr(self.robot.config.hand_for(side), "model", None) or self.config.hand_model
            self._pose_entries[side] = dict(poses.load_library(model_name, side)["entries"])
        entries = self._pose_entries[side]
        if name not in entries:
            raise ValueError(
                f"named pose {name!r} is not recorded for the {side} hand; "
                f"recorded: {sorted(entries)} (pose dir $HAND_GESTURE_POSE_DIR)"
            )
        return entries[name]

    def _hand_model(self, side: str) -> str:
        return getattr(self.robot.config.hand_for(side), "model", None) or self.config.hand_model

    def _setup_hand_guard(self, side: str) -> None:
        """Load the per-side hand FK + table height from ``hand.floor.<side>``.

        A side without an entry (or without a calibrated ``table_z_m``) keeps the old
        scalar ``z_floor_m`` behaviour; a present-but-broken entry fails at connect so a
        typo cannot silently disable the protection.
        """
        entry = (self.config.hand_floor or {}).get(side)
        if not entry:
            return
        if not isinstance(entry, dict):
            raise ValueError(f"hand.floor.{side} must be a mapping")
        urdf = entry.get("urdf")
        if not urdf:
            raise ValueError(
                f"hand.floor.{side}.urdf is not set (configs/site/linker.yaml): point it at "
                "the O6 URDF for this side"
            )
        urdf_path = Path(str(urdf)).expanduser()
        if not urdf_path.is_file():
            raise FileNotFoundError(f"hand.floor.{side}.urdf: {urdf_path} not found")
        for key in ("mount_xyz", "mount_rpy"):
            value = entry.get(key)
            if value is not None and np.asarray(value, dtype=float).shape != (3,):
                raise ValueError(f"hand.floor.{side}.{key} must have three values")
        table = entry.get("table_z_m")
        if table is None:
            self._log(
                f"[linker] hand guard {side}: OFF -- hand.floor.{side}.table_z_m is not "
                f"calibrated (scripts/linker/rig_check.py calibrate --side {side})"
            )
            return
        kinematics = HandKinematics(
            urdf_path,
            mount_xyz=entry.get("mount_xyz") or (0.0, 0.0, 0.0),
            mount_rpy=entry.get("mount_rpy") or (0.0, 0.0, 0.0),
            active_joint_names=list(self.robot.hands[side].joint_names),
        )
        self._hand_kin[side] = kinematics
        self._hand_table[side] = float(table)
        self._log(
            f"[linker] hand guard {side}: table {float(table):.4f} m + "
            f"{float(self.config.floor_clearance_m) * 1000:.1f} mm clearance, lowest-point "
            f"FK over {len(kinematics.geometry_links)} hand links"
        )

    # -- hand lowest-point guard -------------------------------------------------
    def set_hand_guard_suspended(self, suspended: bool) -> None:
        """Temporarily stop the tick-level guard (used by the table calibration).

        Command-level floors (``z_floor_for``) stay available; only the 50 Hz backstop
        that lifts the arm on a measured violation is muted, so a calibration descent
        can approach the table.
        """
        self._hand_guard_suspended = bool(suspended)

    def hand_table_z(self, side: str) -> Optional[float]:
        return self._hand_table.get(side)

    def hand_guard_active(self, side: str) -> bool:
        return side in self._hand_kin

    def hand_guard_description(self, side: str) -> str:
        if side not in self._hand_kin:
            return ""
        return (
            f"hand guard (FK lowest point): table {self._hand_table[side]:.4f} m + "
            f"{float(self.config.floor_clearance_m) * 1000:.1f} mm, follows hand pose + wrist orientation"
        )

    def z_floor_for(self, side: str, tcp_pose7: np.ndarray) -> Optional[float]:
        """TCP z floor for the CURRENT hand pose at this setpoint (None = unguarded).

        ``table_z + clearance + drop`` where drop is the FK distance from the TCP down
        to the lowest hand point at the measured hand joints and the setpoint's
        orientation. Re-evaluated per command, so a rotated wrist is handled exactly.
        """
        kinematics = self._hand_kin.get(side)
        if kinematics is None:
            return None
        q = self.hand_q(side)
        drop = kinematics.drop(tcp_pose7, q)
        return float(self._hand_table[side]) + float(self.config.floor_clearance_m) + float(drop)

    def lowest_hand_point_z(self, side: str, tcp_pose7: Optional[np.ndarray] = None) -> Optional[float]:
        """z of the lowest hand point in the aligned torso/world frame (None when off)."""
        kinematics = self._hand_kin.get(side)
        if kinematics is None:
            return None
        pose = self.ee_pose(side) if tcp_pose7 is None else np.asarray(tcp_pose7, dtype=float)
        return float(kinematics.lowest_z(pose, self.hand_q(side)))

    def hand_change_floor(self, side: str, primitive: str, tcp_pose7: np.ndarray) -> Optional[float]:
        """TCP z the arm must reach BEFORE reshaping the hand into ``primitive``.

        Samples the primitive's nominal trajectory (built-ins via the runner's static
        planner; ``named_pose:<name>`` via its keyframes) from the current hand joints
        and returns the highest floor any sample needs at this setpoint -- i.e. the lift
        that keeps even the lowest mid-gesture finger above the table.
        """
        kinematics = self._hand_kin.get(side)
        if kinematics is None:
            return None
        q_now = self.hand_q(side)
        positions = self.hand_primitive_positions(side, primitive, q_now)
        pose = np.asarray(tcp_pose7, dtype=float)
        lowest = min(float(kinematics.lowest_z(pose, q)) for q in positions)
        return float(self._hand_table[side]) + float(self.config.floor_clearance_m) + (
            float(pose[2]) - lowest
        )

    def hand_primitive_positions(
        self, side: str, primitive: str, q_now: np.ndarray
    ) -> list[np.ndarray]:
        """Nominal controller-order joint trajectory of one hand primitive (from q_now).

        Failures PROPAGATE: the caller uses this to decide whether reshaping the hand is
        safe, and a preview it cannot compute is not a reason to assume the fingers stay
        put (an opening hand sweeps several centimetres lower than a curled one).
        """
        q_now = np.asarray(q_now, dtype=float)
        try:
            pose_entry = (
                self._pose_entry(side, primitive.split(":", 1)[1])
                if primitive.startswith("named_pose:")
                else None
            )
            samples = primitive_joint_trajectory(
                self._hand_model(side),
                side,
                primitive,
                q_now,
                runner=self._runners[side],
                pose_entry=pose_entry,
            )
        except Exception as exc:  # noqa: BLE001 - surface it with the safety context
            raise RuntimeError(
                f"cannot preview hand primitive {primitive!r} to keep its trajectory above "
                f"the table ({type(exc).__name__}: {exc}); refusing to reshape the hand"
            ) from exc
        if not samples:
            raise RuntimeError(f"hand primitive {primitive!r} produced an empty trajectory")
        return samples

    def grasp_hand_contract(self, side: str) -> dict[str, Any]:
        """Return calibrated palm mounting and live backend joint limits for planning."""
        with self._lock:
            self._check_fault()
            kinematics = self._hand_kin.get(side)
            if kinematics is None or self._hand_guard_suspended:
                raise ValueError("adaptive grasp requires the calibrated active hand floor guard")
            mount = np.eye(4)
            mount[:3, :3] = kinematics.mount_rotation
            mount[:3, 3] = kinematics.mount_xyz
            lower, upper = self.robot.hands[side].limits()
            return {
                "model": self._hand_model(side), "side": side,
                "palm_frame": kinematics.base_link, "T_tcp_palm": mount,
                "joint_names": tuple(self.robot.hands[side].joint_names),
                "lower": np.asarray(lower, dtype=float).copy(),
                "upper": np.asarray(upper, dtype=float).copy(),
            }

    def planned_hand_floor(self, side: str, pose: np.ndarray, positions: list[np.ndarray]) -> float:
        """Required TCP height for explicit hand samples, including passive URDF joints."""
        with self._lock:
            self._check_fault()
            if not self.hand_guard_active(side) or self._hand_guard_suspended or not positions:
                raise ValueError("adaptive grasp requires a guarded nonempty hand trajectory")
            kinematics = self._hand_kin[side]
            lowest = min(float(kinematics.lowest_z(pose, q)) for q in positions)
            return float(self._hand_table[side]) + float(self.config.floor_clearance_m) + float(pose[2]) - lowest

    @contextmanager
    def temporary_hand_pose(self, side: str, positions: np.ndarray, duration_s: float) -> Iterator[str]:
        """Register an ephemeral primitive; never read or write station pose libraries."""
        from linker_lerobot.hands import poses

        contract = self.grasp_hand_contract(side)
        q = np.asarray(positions, dtype=float)
        if q.shape != contract["lower"].shape or not np.isfinite(q).all():
            raise ValueError("invalid temporary hand joint target")
        if np.any(q < contract["lower"]) or np.any(q > contract["upper"]):
            raise ValueError("temporary hand target exceeds live backend limits")
        name = "adaptive_" + uuid4().hex
        entry = poses.draft_entry(contract["model"], side, poses.PoseDraft(
            name=name, keyframes=[{"name": "target", "positions": q.tolist(), "duration": duration_s}],
        ))
        with self._lock:
            self._transient_pose_entries[side, name] = entry
        try:
            yield "named_pose:" + name
        finally:
            with self._lock:
                self._transient_pose_entries.pop((side, name), None)

    def _hand_guard_tick(self) -> None:
        """50 Hz backstop: measured hand/wrist below the table plane -> lift the arm.

        The command-level floor works from the setpoint; this catches a measured pose
        that is already too low (IK drift, a divergence resync, a hand sweeping during
        a gesture) and raises the joint target until the measured lowest point clears.
        """
        if self._hand_guard_suspended or not self._hand_kin:
            return
        for side, kinematics in self._hand_kin.items():
            # A guard hiccup must not fault the rig (the loop's outer handler would latch
            # a permanent hold). Skip this side for this tick and try again next tick.
            try:
                arm_state = self.robot.arms[side].read_state()
                hand_state = self.robot.hands[side].read_state()
                limit = float(self.robot.config.stale_timeout_s)
                if not all(
                    state is not None
                    and np.isfinite(state.age_s)
                    and 0.0 <= state.age_s <= limit
                    for state in (arm_state, hand_state)
                ):
                    continue  # stale feedback is the loop's own concern; do not lift blind
                arm_q = np.asarray(arm_state.q, dtype=float)
                hand_q = np.asarray(hand_state.q, dtype=float)
                if not (np.isfinite(arm_q).all() and np.isfinite(hand_q).all()):
                    continue
                pose = self.ee_pose(side, arm_q)  # aligned torso/world frame, z up
                lowest = float(kinematics.lowest_z(pose, hand_q))
                margin = float(self._hand_table[side]) + float(self.config.floor_clearance_m)
                violation = margin - lowest
                if violation <= 1e-4:
                    continue
                corrected = pose.copy()
                corrected[2] += violation + 0.002
                target = self._world_pose_to_base(side, corrected)
                with self._lock:
                    if self._motion_block_reason is not None:
                        self._fault = self._fault or (
                            f"{side}: hand floor violation {violation * 1000:.1f} mm "
                            "during motion hold"
                        )
                        return
                    lift = self._ik[side].solve(arm_q, target[:3], target[3:])
                    if float(np.max(np.abs(lift - arm_q))) > self.config.ik_max_jump_rad:
                        lift = arm_q  # do not trust a branch-flipped solution; just hold
                    self._arm_target[side] = lift
                self._guard_log(
                    f"hand-guard: lowest hand point {lowest:.4f} m < table+clearance "
                    f"{margin:.4f} m -- lifted the arm target {violation * 1000:.1f} mm",
                    side,
                )
            except Exception as exc:  # noqa: BLE001 - never fault the rig from the guard
                self._guard_log(f"hand-guard check failed ({type(exc).__name__}: {exc})", side)

    def _guard_log(self, message: str, side: str) -> None:
        now = time.monotonic()
        if now - self._guard_log_t.get(side, -1e9) < 1.0:
            return
        self._guard_log_t[side] = now
        print(f"[linker-{side[0].upper()}] {message}")

    # -- state -----------------------------------------------------------------
    def _require_commands(self) -> None:
        if getattr(self, "_read_only", False):
            raise RuntimeError("read-only feedback connection cannot send motion targets")

    def _check_fault(self) -> None:
        with self._lock:
            fault = self._fault
        if fault is not None:
            raise RuntimeError(f"linker rig faulted and holds position: {fault}")

    def _fresh_q(self, backend: Any, what: str) -> np.ndarray:
        state = backend.read_state()
        limit = float(self.robot.config.stale_timeout_s)
        if state is None or not np.isfinite(state.age_s) or not 0.0 <= state.age_s <= limit:
            age = "missing" if state is None else f"{state.age_s:.3f}s"
            raise RuntimeError(f"{what}: missing or stale feedback (> {limit}s); observed age={age}")
        q = np.asarray(state.q, dtype=float).copy()
        joint_names = getattr(backend, "joint_names", None)
        if q.ndim != 1 or q.size == 0 or (joint_names is not None and q.size != len(joint_names)):
            raise RuntimeError(f"{what}: invalid joint feedback shape {q.shape}")
        if not np.isfinite(q).all():
            raise RuntimeError(f"{what}: non-finite joint feedback")
        return q

    def arm_q(self, side: str) -> np.ndarray:
        return self._fresh_q(self.robot.arms[side], f"{side} arm")

    def joint_limit_note(self, side: str, threshold_rad: float = 0.15) -> str:
        """Name the joint closest to a limit, for a blocked-motion explanation.

        A controller command can stall for the whole reach timeout when one
        joint is wound against its limit: the IK target clips, the arm stops a
        few degrees short and ``wait_reached`` never sees the tolerance. The
        controller cannot unwind by itself; the policy needs the direction.
        """
        solver = self._ik.get(side)
        if solver is None:
            return ""
        q = np.asarray(self.arm_q(side), dtype=float)
        lower = np.asarray(getattr(solver, "lower", ()), dtype=float)
        upper = np.asarray(getattr(solver, "upper", ()), dtype=float)
        if q.shape != lower.shape or q.shape != upper.shape or q.size == 0:
            return ""
        margins = np.minimum(q - lower, upper - q)
        index = int(np.argmin(margins))
        if not np.isfinite(margins[index]) or margins[index] > threshold_rad:
            return ""
        names = getattr(self.robot.arms[side], "joint_names", None)
        name = names[index] if names is not None and index < len(names) else f"joint_{index + 1}"
        bound = "lower" if (q[index] - lower[index]) <= (upper[index] - q[index]) else "upper"
        limit = float(getattr(solver, bound)[index])
        return (
            f"{side} {name} is {np.degrees(margins[index]):.1f} deg from its {bound} limit "
            f"(measured {q[index]:.3f} rad, limit {limit:.3f} rad). "
            "A joint limit does not clear by waiting or repeating the same move; "
            "unwind that joint (rotate the opposite way or retreat) before continuing."
        )

    def preview_pose_margins(self, side: str, pose7: np.ndarray) -> Optional[dict[str, Any]]:
        """Dry-run IK for a candidate pose from the measured state, reporting joint margins.

        This exists to explain a blocked step: a small wrist rotation can move a
        clipped joint away from its (backend-matched inset) limit. It never commands,
        never calls :meth:`abort_motion`, and deliberately ignores the motion-block
        latch, so it is callable while the rig is holding. It is a preview, not a
        safety validation: the chosen action still goes through the normal setpoint
        checks (jump guard, position/orientation tolerance, floor and hand guard).
        """
        if side not in self._ik:
            return None
        with self._lock:
            if self._fault is not None:
                return None
            try:
                q = np.asarray(self.arm_q(side), dtype=float)
            except Exception:
                return None
            pose = np.asarray(pose7, dtype=float).reshape(-1)
            if pose.shape != (7,) or not np.isfinite(pose).all():
                return None
            if float(np.linalg.norm(pose[3:])) < 1e-12:
                return None
            pose = self._world_pose_to_base(side, pose)
            solver = self._ik[side]
            q_cand = np.asarray(solver.solve(q, pose[:3], pose[3:7]), dtype=float)
            if q_cand.shape != q.shape or not np.isfinite(q_cand).all():
                return None
            reached, orientation = self._ee_pose_base(side, q_cand)
            if (
                reached.shape != (3,)
                or orientation.shape != (4,)
                or not np.isfinite(reached).all()
                or not np.isfinite(orientation).all()
            ):
                return None
            lower = np.asarray(getattr(solver, "lower", ()), dtype=float)
            upper = np.asarray(getattr(solver, "upper", ()), dtype=float)
            if lower.shape != q.shape or upper.shape != q.shape:
                return None
            before = np.minimum(q - lower, upper - q)
            after = np.minimum(q_cand - lower, upper - q_cand)
            names = getattr(self.robot.arms[side], "joint_names", None)
            if names is None or len(names) != q.size:
                names = [f"joint_{i + 1}" for i in range(q.size)]
            names = list(names)
            i_before = int(np.argmin(before))
            i_after = int(np.argmin(after))
            position_error = float(np.linalg.norm(reached - pose[:3]))
            norms = float(np.linalg.norm(orientation) * np.linalg.norm(pose[3:]))
            if norms < 1e-12:
                return None
            cosine = np.clip(abs(float(orientation @ pose[3:])) / norms, 0.0, 1.0)
            orientation_error = float(2.0 * np.arccos(cosine))
            return {
                "joint_names": names,
                "margin_before_rad": float(before[i_before]),
                "joint_before": names[i_before],
                "margin_after_rad": float(after[i_after]),
                "joint_after": names[i_after],
                "position_error_m": position_error,
                "orientation_error_rad": orientation_error,
                "feasible": bool(
                    position_error <= self.config.ik_position_tolerance_m
                    and orientation_error <= self.config.ik_orientation_tolerance_rad
                ),
                "clipped": bool(getattr(solver, "last_limit_clamps", {})),
            }

    def preview_pose_sequence(self, side: str, poses: list[np.ndarray]) -> Optional[dict[str, Any]]:
        """Dry-run IK for a short Cartesian sequence from the measured joints.

        Used only to explain a blocked step: it answers "if the arm did this, could
        it then do the requested move?" without commanding, without calling
        :meth:`abort_motion`, and while a motion block is latched. The returned
        margins use the solver's backend-matched inset limits. This is a preview,
        not a safety validation; the chosen action still passes the full guard.
        """
        if side not in self._ik:
            return None
        with self._lock:
            if self._fault is not None:
                return None
            try:
                q = np.asarray(self.arm_q(side), dtype=float)
            except Exception:
                return None
            solver = self._ik[side]
            lower = np.asarray(getattr(solver, "lower", ()), dtype=float)
            upper = np.asarray(getattr(solver, "upper", ()), dtype=float)
            if lower.shape != q.shape or upper.shape != q.shape:
                return None
            joints = []
            margins = []
            for index, pose7 in enumerate(poses):
                pose = np.asarray(pose7, dtype=float).reshape(-1)
                if pose.shape != (7,) or not np.isfinite(pose).all():
                    return None
                if float(np.linalg.norm(pose[3:])) < 1e-12:
                    return None
                pose = self._world_pose_to_base(side, pose)
                q_next = np.asarray(solver.solve(q, pose[:3], pose[3:7]), dtype=float)
                if q_next.shape != q.shape or not np.isfinite(q_next).all():
                    return None
                if float(np.max(np.abs(q_next - q))) > self.config.ik_max_jump_rad:
                    return {
                        "feasible": False, "failed_index": index,
                        "reason": "IK branch jump exceeds the jump guard",
                        "joints": joints, "margins": margins,
                    }
                reached, orientation = self._ee_pose_base(side, q_next)
                if (
                    reached.shape != (3,)
                    or orientation.shape != (4,)
                    or not np.isfinite(reached).all()
                    or not np.isfinite(orientation).all()
                ):
                    return None
                position_error = float(np.linalg.norm(reached - pose[:3]))
                norms = float(np.linalg.norm(orientation) * np.linalg.norm(pose[3:]))
                if norms < 1e-12:
                    return None
                cosine = np.clip(abs(float(orientation @ pose[3:])) / norms, 0.0, 1.0)
                orientation_error = float(2.0 * np.arccos(cosine))
                step_margins = np.minimum(q_next - lower, upper - q_next)
                names = getattr(self.robot.arms[side], "joint_names", None)
                if names is None or len(names) != q.size:
                    names = [f"joint_{i + 1}" for i in range(q.size)]
                index_min = int(np.argmin(step_margins))
                joints.append(q_next)
                margins.append({
                    "margin_rad": float(step_margins[index_min]),
                    "joint": list(names)[index_min],
                })
                q = q_next
                if (
                    position_error > self.config.ik_position_tolerance_m
                    or orientation_error > self.config.ik_orientation_tolerance_rad
                ):
                    return {
                        "feasible": False, "failed_index": index,
                        "reason": (
                            f"step {index + 1} misses by {position_error * 1000:.1f} mm / "
                            f"{np.degrees(orientation_error):.2f} deg"
                        ),
                        "joints": joints, "margins": margins,
                    }
            return {"feasible": True, "joints": joints, "margins": margins}

    def hand_q(self, side: str) -> np.ndarray:
        return self._fresh_q(self.robot.hands[side], f"{side} hand")

    def wait_feedback_ready(
        self, sides: Optional[tuple[str, ...]] = None, *, timeout_s: float = 3.0,
        max_age_s: Optional[float] = None,
    ) -> None:
        """Block until arm+hand feedback on each side is fresh.

        The recording-station SDK restore moves both arms outside the harness
        command stream.  Its action/subscriptions can leave the harness's
        cached ``joint_states`` stale for a moment after it returns, so the
        next ``arm_q``/``hand_q`` (the runner's first RELEASE) would raise.
        Wait for both backends to publish again before handing control back.
        """
        sides = self.config.active_sides if sides is None else tuple(sides)
        limit = float(self.robot.config.stale_timeout_s if max_age_s is None else max_age_s)
        deadline = time.monotonic() + max(0.0, float(timeout_s))
        while True:
            stale: list[str] = []
            for side in sides:
                for backend, what in (
                    (self.robot.arms[side], f"{side} arm"),
                    (self.robot.hands[side], f"{side} hand"),
                ):
                    state = backend.read_state()
                    if state is None or not np.isfinite(state.age_s) or not 0.0 <= state.age_s <= limit:
                        age = "missing" if state is None else f"{state.age_s:.3f}s"
                        stale.append(f"{what} age={age}")
            if not stale:
                return
            if time.monotonic() >= deadline:
                raise RuntimeError(
                    "feedback did not become fresh after restore: " + ", ".join(stale)
                )
            time.sleep(0.02)

    def wait_recovery_ready(
        self, sides: Optional[tuple[str, ...]] = None, *, timeout_s: Optional[float] = None
    ) -> None:
        """Wait until each arm recovery client reports fresh, ready control.

        An SDK handover power-cycles the arm and restarts ServoJ. The JTC
        ``joint_states`` can look fresh before the recovery safety profile and
        state are ready; resuming the command stream in that window makes
        ``validate_target`` raise ``SafetyUnavailableError`` and the command
        loop latch a permanent rig fault. The command loop keeps polling
        recovery while the stream is paused, so wait here before the caller
        clears ``command_pause``.
        """
        clients = getattr(self.robot, "recovery_clients", {})
        sides = self.config.active_sides if sides is None else tuple(sides)
        pending = [clients[side] for side in sides if side in clients]
        if not pending:
            return
        timeout = self.config.recovery_timeout_s if timeout_s is None else float(timeout_s)
        deadline = time.monotonic() + max(0.0, timeout)
        while True:
            faulted = [
                getattr(client, "detail", "")
                for client in pending
                if getattr(client, "fault", False)
            ]
            if faulted:
                raise RuntimeError(
                    "arm recovery interface reports a fault: " + "; ".join(faulted)
                )
            if all(
                getattr(client, "safety_ready", False)
                and getattr(client, "control_ready", False)
                for client in pending
            ):
                return
            if time.monotonic() >= deadline:
                detail = "; ".join(
                    f"{getattr(client, 'detail', '')} "
                    f"(safety_ready={getattr(client, 'safety_ready', False)}, "
                    f"control_ready={getattr(client, 'control_ready', False)})"
                    for client in pending
                )
                raise RuntimeError(
                    f"arm recovery interface did not become ready in {timeout:.1f}s: {detail}"
                )
            time.sleep(0.02)

    def arm_target(self, side: str) -> np.ndarray:
        with self._lock:
            return self._arm_target[side].copy()

    def hand_target(self, side: str) -> np.ndarray:
        """Return the primitive's current target before backend step/limit clamping."""
        with self._lock:
            return self._hand_target[side].copy()

    def _ee_pose_base(self, side: str, q: Optional[np.ndarray] = None) -> tuple[np.ndarray, np.ndarray]:
        """TCP ``(pos, quat)`` in the ROBOT's own base frame (what the IK model uses)."""
        if q is None:
            q = self.arm_q(side)  # backend read OUTSIDE the lock: it must not pin the loop
        with self._lock:
            pos, quat = self.robot._fk[side].fk(q)
        return np.asarray(pos, dtype=float), np.asarray(quat, dtype=float)

    def _world_pose_to_base(self, side: str, pose7: np.ndarray) -> np.ndarray:
        transform = self._t_base_world.get(side)
        pose = np.asarray(pose7, dtype=float).reshape(-1)
        if transform is None:
            return pose
        position = transform[:3, :3] @ pose[:3] + transform[:3, 3]
        rotation = transform[:3, :3] @ quaternion_to_matrix(pose[3:7])
        return np.concatenate([position, matrix_to_quaternion(rotation)])

    def ee_pose(self, side: str, q: Optional[np.ndarray] = None) -> np.ndarray:
        """``[x, y, z, qx, qy, qz, qw]`` of the TCP in the station torso/world frame (z up).

        The robot model reports the TCP in the arm's own base frame, whose z is NOT the
        vertical on this station; every Show-Harness consumer (floors, MV_*, hand guard,
        prompts) works in this aligned z-up frame instead. Holds ``self._lock`` around
        the fk: the RobotModel owns one mutable kinematics buffer shared with the guard
        thread and the per-arm controller threads.
        """
        pos, quat = self._ee_pose_base(side, q)
        transform = self._t_world_base.get(side)
        if transform is None:
            return np.concatenate([pos, quat])
        rotation = transform[:3, :3]
        position = rotation @ pos + transform[:3, 3]
        aligned = rotation @ quaternion_to_matrix(quat)
        return np.concatenate([position, matrix_to_quaternion(aligned)])

    def finger_flexion(self, side: str) -> float:
        """Mean flexion of the non-thumb fingers, 0 (open) .. 1 (fully curled)."""
        hand = self.robot.hands[side]
        q = self.hand_q(side)
        lower, upper = (np.asarray(v, dtype=float) for v in hand.limits())
        idx = [i for i, n in enumerate(hand.joint_names) if not str(n).startswith("thumb")]
        if not idx:
            return 0.0
        span = np.maximum(upper[idx] - lower[idx], 1e-6)
        return float(np.clip(np.mean((q[idx] - lower[idx]) / span), 0.0, 1.0))

    # -- arm commands ------------------------------------------------------------
    @property
    def motion_block_reason(self) -> Optional[str]:
        """Reason the current batch stopped, retained until the next outer batch."""
        with self._lock:
            return self._motion_block_reason

    def motion_diagnostics(self) -> dict[str, Any]:
        """Copy the driver's bounded validation history before the session closes."""
        with self._lock:
            return deepcopy({
                "fault": self._fault,
                "hold_failure": self._hold_failure,
                "motion_block_reason": self._motion_block_reason,
                "last_validation": getattr(self.robot, "last_validation", None),
                "validation_history": list(getattr(self.robot, "validation_history", ()))[-32:],
            })

    @contextmanager
    def command_pause(self) -> Iterator[None]:
        """Pause the 50 Hz command stream while a heavy one-off startup step runs.

        The driver's target-validation chain requires this process to answer within
        100 ms. Spawning the stereo receiver processes (or importing the restore SDK
        modules) can hold the GIL long enough to exhaust that budget and latch a
        safety fault before the first command even moves. While paused the command
        loop sends nothing; the caller resumes from the current targets.
        """
        already_paused = self._command_pause.is_set()
        self._command_pause.set()
        try:
            # Let an in-flight tick finish so the pause starts from a quiet stream.
            time.sleep(2.0 / max(1.0, float(self.config.control_hz)))
            yield
        finally:
            if not already_paused:
                self._command_pause.clear()

    def sdk_move_arm(
        self, side: str, target, *, velocity_scale: float = 0.2,
        acceleration_scale: float = 0.5, timeout_s: float = 60.0,
    ) -> None:
        """Move one arm with the driver's SDK MoveAbsJ action (controller-side motion).

        This is the same execution path as the recording-station initial-pose restore
        and the original LinkerGrasp: the one-point JTC stream is paused, the driver's
        ``ExecuteArmSdk`` action hands the arm to the SDK and executes a smooth joint
        move, then returns control. The harness target is re-synced to the measured
        joints before the stream resumes. Unlike the 50 Hz streaming commands, the
        controller generates the trajectory, so Python scheduling cannot turn it into
        uneven steps. The caller is responsible for pre-checking the joint path
        against the hand/table guard; no per-tick guard runs during the SDK move.
        """
        q = np.asarray(target, dtype=float).reshape(-1)
        expected = self._arm_target.get(side)
        if expected is None or q.shape != expected.shape or not np.isfinite(q).all():
            raise ValueError("invalid SDK arm target")
        with self.command_pause():
            try:
                from types import SimpleNamespace

                from linker_lerobot.recording.initial_pose import SessionPoseDevice

                owner = SimpleNamespace(
                    session=SimpleNamespace(
                        config=SimpleNamespace(robot=self.robot.config),
                        robot=self.robot,
                        arm_recovery=getattr(self.robot, "arm_recovery", None),
                        _stop=self._stop,
                    ),
                    side=side,
                    cancelled=threading.Event(),
                    paused=True,
                )
                with SessionPoseDevice(owner, side=side) as device:
                    device.move_arm(
                        q, float(velocity_scale), float(acceleration_scale),
                        float(timeout_s),
                    )
            except Exception as exc:
                raise RuntimeError(
                    f"{side} SDK arm move failed; the arm controller may be deactivated "
                    f"and needs explicit recovery at the teach pendant: {exc}"
                ) from exc
            # Feedback can be stale for a moment after the SDK handover; sync the
            # stream target to where the arm actually ended before resuming.
            # The recovery safety profile/state can lag the JTC feedback: wait for
            # it before clearing command_pause, or the first validation after the
            # handover raises SafetyUnavailableError and faults the rig.
            self.wait_feedback_ready((side,))
            self.wait_recovery_ready((side,))
            self.set_arm_joints(side, self.arm_q(side))

    @contextmanager
    def motion_batch(self) -> Iterator[None]:
        """Share cancellation across nested/concurrent arm commands in one step.

        The dual runner owns the outer scope; per-arm controllers may enter nested
        scopes from worker threads. Only a new outer scope permits another attempt.
        Exceptions hold both arms before propagating, including driver faults.
        """
        with self._lock:
            self._check_fault()
            if self._motion_batch_depth == 0:
                self._motion_block_reason = None
                self._hold_failure = None
            self._motion_batch_depth += 1
        try:
            yield
        except BaseException as exc:
            try:
                self.abort_motion(f"motion execution failed ({type(exc).__name__}: {exc})")
            except Exception as hold_exc:
                add_note = getattr(exc, "add_note", None)
                if callable(add_note):
                    add_note(f"Motion hold also failed: {hold_exc}")
            raise
        finally:
            with self._lock:
                self._motion_batch_depth -= 1

    def abort_motion(self, reason: str, side: Optional[str] = None) -> None:
        """Latch a batch rejection and replace every target with measured joints.

        Target replacement shares the command loop's lock, so a sender cannot publish
        a previously captured action after this hold. Failed feedback/hold setup is a
        rig fault, never permission to keep sending the previous moving target.
        """
        with self._lock:
            if self._motion_block_reason is not None:
                return
            primary = f"{side}: {reason}" if side else reason
            self._motion_block_reason = primary
            try:
                for active_side, finished in self._active.items():
                    self._active[active_side] = None
                    if finished is not None:
                        finished.set()
                    runner = self._runners.get(active_side)
                    if runner is not None:
                        runner.stop()
                arm_targets = {s: self.arm_q(s) for s in self._arm_target}
                hand_targets = {s: self.hand_q(s) for s in self._hand_target}
                self._arm_target.update(arm_targets)
                self._hand_target.update(hand_targets)
            except Exception as exc:
                self._hold_failure = f"{type(exc).__name__}: {exc}"
                if self._fault is None:
                    # Keep the arm/driver error that stopped the batch in front.
                    # A peer's stale feedback is secondary evidence, not the cause.
                    self._fault = f"{primary}; motion hold failed ({self._hold_failure})"
                raise

    def _solve_ee_target(
        self, side: str, pose7: np.ndarray, seed: np.ndarray, *, check_jump: bool = True,
        refine: bool = False,
    ) -> Optional[np.ndarray]:
        """Validate an IK candidate while the caller holds the shared model lock.

        ``check_jump`` enforces the per-setpoint IK branch guard used for
        Cartesian streaming, where consecutive seeds are one small step apart.
        Endpoint solves (LinkerGrasp's MoveJ to a pregrasp/grasp joint vector)
        are allowed to be a large joint move and disable it; position,
        orientation and floor checks still apply to the endpoint.

        ``refine`` repeatedly applies the damped step until the Cartesian target
        is reached (bounded iterations). A single step can stop a millimetre or
        two short at a stretched configuration; without refinement that residual
        is misread as an unreachable target and the whole step is rejected.
        """
        pose = np.asarray(pose7, dtype=float).reshape(-1)
        reason = None
        if pose.shape != (7,) or not np.isfinite(pose).all():
            reason = "invalid or non-finite Cartesian setpoint"
        elif float(np.linalg.norm(pose[3:])) < 1e-12:
            reason = "invalid zero-norm orientation quaternion"
        elif not np.isfinite(seed).all():
            reason = "non-finite IK seed"
        else:
            pose = self._world_pose_to_base(side, pose)
            q = np.asarray(self._ik[side].solve(seed, pose[:3], pose[3:7]), dtype=float)
            if refine:
                for _ in range(5):
                    if q.shape != seed.shape or not np.isfinite(q).all():
                        break
                    reached, _orientation = self._ee_pose_base(side, q)
                    if (
                        np.isfinite(reached).all()
                        and np.linalg.norm(reached - pose[:3])
                        <= self.config.ik_position_tolerance_m * 0.5
                    ):
                        break
                    q = np.asarray(self._ik[side].solve(q, pose[:3], pose[3:7]), dtype=float)
            if q.shape != seed.shape or not np.isfinite(q).all():
                reason = "invalid or non-finite IK solution"
            else:
                jump = float(np.max(np.abs(q - seed)))
                if check_jump and jump > self.config.ik_max_jump_rad:
                    reason = f"IK jump {jump:.3f} rad exceeds {self.config.ik_max_jump_rad:.3f} rad"
                else:
                    reached, orientation = self._ee_pose_base(side, q)
                    if (
                        reached.shape != (3,)
                        or orientation.shape != (4,)
                        or not np.isfinite(reached).all()
                        or not np.isfinite(orientation).all()
                    ):
                        reason = "invalid or non-finite IK forward kinematics"
                    else:
                        miss = float(np.linalg.norm(reached - pose[:3]))
                        if miss > self.config.ik_position_tolerance_m:
                            reason = (
                                f"IK position error {miss * 1000:.1f} mm exceeds "
                                f"{self.config.ik_position_tolerance_m * 1000:.1f} mm; "
                                f"motion blocked. {self._ik_limit_note(side, seed, q)}"
                            )
                        else:
                            norms = float(np.linalg.norm(orientation) * np.linalg.norm(pose[3:]))
                            if norms < 1e-12:
                                reason = "invalid zero-norm IK orientation"
                            else:
                                cosine = np.clip(abs(float(orientation @ pose[3:])) / norms, 0.0, 1.0)
                                angle = float(2.0 * np.arccos(cosine))
                                if angle > self.config.ik_orientation_tolerance_rad:
                                    reason = (
                                        f"IK orientation error {np.degrees(angle):.2f} deg exceeds "
                                        f"{np.degrees(self.config.ik_orientation_tolerance_rad):.2f} deg; "
                                        f"motion blocked. {self._ik_limit_note(side, seed, q)}"
                                    )
        if reason is not None:
            self.abort_motion(reason, side=side)
            return None
        return q.copy()

    def _ik_limit_note(self, side: str, measured: np.ndarray, candidate: np.ndarray) -> str:
        """Explain actual clipping in this solve, without guessing from an FK residual."""
        solver = self._ik[side]
        clamps = getattr(solver, "last_limit_clamps", {})
        if not clamps:
            return "No joint-limit clipping reported by this IK solve; cause unconfirmed."
        names = self.robot.arms[side].joint_names
        details = []
        for index, bounds in sorted(clamps.items()):
            for bound in bounds:
                limit = float(getattr(solver, bound)[index])
                remaining = (
                    limit - measured[index] if bound == "upper" else measured[index] - limit
                )
                details.append(
                    f"{names[index]} {bound} limit {limit:.4f} rad, "
                    f"measured {measured[index]:.4f} rad, remaining {remaining:.4f} rad, "
                    f"IK candidate {candidate[index]:.4f} rad"
                )
        return (
            LIMIT_CLIP_MARKER + " (clipped during this solve): " + "; ".join(details)
            + ". The requested Cartesian step is not executable from the current configuration. "
            "Waiting does not change joint reachability; a different approach is needed."
        )

    def preview_ee_target(self, side: str, pose7: np.ndarray) -> bool:
        """Check an entire Cartesian step from measured joints without commanding it.

        A rejected preview holds the current batch exactly like a rejected substep.
        Refine exactly like :meth:`set_ee_target`: the preflight and the streamed
        setpoints must agree. A single DLS step can stop a millimetre or two short at
        a stretched configuration, and rejecting the whole step for that residual
        blocks a target the streamer would have reached.
        """
        with self._lock:
            self._check_fault()
            if self._motion_block_reason is not None:
                return False
            return self._solve_ee_target(side, pose7, self.arm_q(side), refine=True) is not None

    def preview_ee_path(self, side: str, poses: list[np.ndarray]) -> bool:
        """Check successive IK seeds for a complete path without changing arm targets."""
        with self._lock:
            self._check_fault()
            if self._motion_block_reason is not None:
                return False
            seed = self.arm_q(side)
            for pose in poses:
                seed = self._solve_ee_target(side, pose, seed)
                if seed is None:
                    return False
            return True

    def solve_ee_joints(
        self, side: str, pose7: np.ndarray, seed: np.ndarray | None = None, *,
        check_jump: bool = True,
    ) -> np.ndarray | None:
        """Return the IK joint endpoint for a pose without changing any target.

        ``check_jump=False`` is for endpoint joint moves (MoveJ to a distant
        pregrasp), not for one-step Cartesian streaming setpoints.
        """
        with self._lock:
            self._check_fault()
            if self._motion_block_reason is not None:
                return None
            start = self.arm_q(side) if seed is None else np.asarray(seed, dtype=float)
            return self._solve_ee_target(side, pose7, start, check_jump=check_jump)

    def set_ee_target(self, side: str, pose7: np.ndarray) -> bool:
        """IK a torso/world-frame setpoint into the arm's joint target.

        ``pose7`` is in the aligned z-up frame (what :meth:`ee_pose` returns). False =
        rejected (both arms held). The whole solve runs under ``self._lock`` (re-entrant):
        ``DlsIkSolver`` drives the same mutable RobotModel buffer as :meth:`ee_pose`,
        which the 50 Hz command thread also uses for the hand guard.
        """
        self._require_commands()
        with self._lock:
            self._check_fault()
            if self._motion_block_reason is not None:
                return False
            seed = self.arm_target(side)
            q = self._solve_ee_target(side, pose7, seed, refine=True)
            if q is None:
                return False
            self._arm_target[side] = q
            return True

    def set_arm_joints(self, side: str, q: np.ndarray) -> bool:
        """Set direct joint targets unless another arm cancelled this batch."""
        self._require_commands()
        with self._lock:
            self._check_fault()
            if self._motion_block_reason is not None:
                return False
            self._arm_target[side] = np.asarray(q, dtype=float).copy()
            return True

    def set_hand_target(self, side: str, q: np.ndarray) -> bool:
        """Set direct hand targets unless another arm cancelled this batch."""
        self._require_commands()
        with self._lock:
            self._check_fault()
            if self._motion_block_reason is not None:
                return False
            self._hand_target[side] = np.asarray(q, dtype=float).copy()
            return True

    def wait_arm_reached(self, side: str, tolerance_rad: float, timeout_s: float) -> bool:
        """Block until the measured joints are within ``tolerance_rad`` of the target.

        ``send_action`` rate-limits every tick (``max_relative_target`` and the EE lead
        limit), so a step target takes several ticks to reach. False on timeout."""
        deadline = time.monotonic() + float(timeout_s)
        dt = 1.0 / float(self.config.control_hz)
        while True:
            self._check_fault()
            if self.motion_block_reason is not None:
                return False
            if float(np.max(np.abs(self.arm_q(side) - self.arm_target(side)))) <= tolerance_rad:
                return True
            if time.monotonic() >= deadline:
                return False
            time.sleep(dt)

    def go_begin(
        self,
        sides: Optional[tuple[str, ...]] = None,
        open_hand: bool = False,
        speed_rad_s: Optional[float] = None,
    ) -> None:
        """Joint-interpolate ``sides`` to their BEGIN joints and wait until they arrive."""
        self._require_commands()
        sides = self.config.active_sides if sides is None else sides
        if any(side not in self.config.active_sides for side in sides):
            raise ValueError("BEGIN requested for an inactive arm")
        goals = {}
        for side in sides:
            begin = self.config.begin_joints.get(side)
            if begin is None:
                raise ValueError(f"no BEGIN joints configured for the {side} arm")
            goals[side] = begin
        self.go_joints(goals, open_hand=open_hand, speed_rad_s=speed_rad_s)

    def go_joints(
        self,
        goals: dict[str, Any],
        open_hand: bool = False,
        speed_rad_s: Optional[float] = None,
    ) -> None:
        """Move each arm to its joint vector at bounded speed; raise if cancelled.

        An explicit move starts a new batch unless called inside an existing step.
        """
        self._require_commands()
        with self.motion_batch():
            cfg = self.config
            goals = {side: np.asarray(q, dtype=float) for side, q in goals.items()}
            speed = float(speed_rad_s or cfg.begin_speed_rad_s)
            dt = 1.0 / float(cfg.control_hz)
            deadline = time.monotonic() + float(cfg.begin_timeout_s)
            since: Optional[float] = None
            while True:
                self._check_fault()
                if self.motion_block_reason is not None:
                    raise MotionBlockedError(f"joint motion blocked: {self.motion_block_reason}")
                reached = True
                for side, goal in goals.items():
                    command = self.arm_target(side)
                    command = np.clip(goal, command - speed * dt, command + speed * dt)
                    if not self.set_arm_joints(side, command):
                        raise MotionBlockedError(f"joint motion blocked: {self.motion_block_reason}")
                    error = float(np.max(np.abs(self.arm_q(side) - goal)))
                    reached &= bool(np.allclose(command, goal)) and error <= cfg.begin_tolerance_rad
                now = time.monotonic()
                since = (now if since is None else since) if reached else None
                if since is not None and now - since >= 0.4:
                    break
                if now >= deadline:
                    raise TimeoutError(f"go_begin {list(goals)} did not arrive in {cfg.begin_timeout_s:.0f}s")
                time.sleep(dt)
            if open_hand:
                completed = self.run_gestures({side: cfg.release_gesture for side in goals})
                failed = [side for side in goals if not completed.get(side, False)]
                if failed:
                    self.abort_motion(
                        f"hand gesture {cfg.release_gesture!r} did not complete", side=failed[0]
                    )
                    raise MotionBlockedError(f"joint motion blocked: {self.motion_block_reason}")
            if self.motion_block_reason is not None:
                raise MotionBlockedError(f"joint motion blocked: {self.motion_block_reason}")

    # -- hand commands -------------------------------------------------------------
    def gesture_settle_status(self, side: str) -> Optional[str]:
        """Runner settlement result of this side's last attempt, or None if unreported."""
        with self._lock:
            return self._gesture_settle_status.get(side)

    def run_gesture(self, side: str, name: str, timeout_s: Optional[float] = None) -> bool:
        """Run a primitive; retain True compatibility for feasible settle timeouts.

        A settle timeout does not verify contact or arrival. Use
        :meth:`gesture_settle_status` to distinguish it from a settled command.
        """
        self._require_commands()
        with self._lock:
            self._gesture_settle_status[side] = None
        self._check_fault()
        if self.motion_block_reason is not None:
            return False
        timeout = float(self.config.gesture_timeout_s if timeout_s is None else timeout_s)
        entry = self._pose_entry(side, name.split(":", 1)[1]) if name.startswith("named_pose:") else None
        runner = self._runners[side]
        finished = threading.Event()
        with self._lock:
            self._check_fault()
            if self._motion_block_reason is not None:
                return False
            if not runner.select(name, self.hand_q(side), entry=entry):
                raise ValueError(f"hand primitive {name!r} is not supported by the {side} hand")
            self._active[side] = finished
        ok = finished.wait(timeout)
        with self._lock:
            if self._active[side] is finished:  # wall timeout: freeze at the last target
                self._active[side] = None
            status = runner.status
            feasible = bool(status.feasible)
            settle_status = str(status.settle_status)
            self._gesture_settle_status[side] = settle_status
            runner.stop()
        self._check_fault()
        return (
            self.motion_block_reason is None
            and ok
            and feasible
            and settle_status in ("settled", "settle_timeout")
        )

    def run_gestures(self, names: dict[str, str]) -> dict[str, bool]:
        """Run one primitive per side concurrently (e.g. open both hands)."""
        results: dict[str, bool] = {}
        errors: dict[str, BaseException] = {}

        def _run(side: str) -> None:
            try:
                results[side] = self.run_gesture(side, names[side])
            except BaseException as exc:  # noqa: BLE001 - re-raised below
                errors[side] = exc

        threads = [threading.Thread(target=_run, args=(s,)) for s in names]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        if errors:
            raise next(iter(errors.values()))
        return results

    def _tick_hands(self) -> None:
        if self._motion_block_reason is not None:
            return
        for side, finished in self._active.items():
            if finished is None:
                continue
            state = self.robot.hands[side].read_state()
            if state is None or not np.isfinite(state.age_s):
                continue  # no feedback this tick; keep the last target
            runner = self._runners[side]
            force = getattr(state, "force", None)
            target = runner.tick(np.asarray(state.q, dtype=float), force=force, feedback_id=state.stamp_ns)
            if target is not None:
                self._hand_target[side] = np.asarray(target, dtype=float)
            status = runner.status
            if status.done or status.settle_status == "settle_timeout" or not status.feasible:
                self._active[side] = None
                finished.set()

    # -- command thread --------------------------------------------------------------
    def _action(self) -> dict[str, float]:
        action: dict[str, float] = {}
        for side in self.sides:
            for kind, backend, target in (
                ("arm", self.robot.arms[side], self._arm_target[side]),
                ("hand", self.robot.hands[side], self._hand_target[side]),
            ):
                for i, name in enumerate(backend.joint_names):
                    action[f"{side}_{kind}.{name}.pos"] = float(target[i])
        return action

    def _loop(self) -> None:
        from linker_lerobot.robots.arm.group_stop import request_group_hold
        from linker_lerobot.robots.arm.recovery_client import TargetValidationPending
        from linker_lerobot.robots.errors import StaleObservationError
        from linker_lerobot.scripts.initial_pose import poll_recovery

        period = 1.0 / float(self.config.control_hz)
        next_t = time.monotonic()
        while not self._stop.is_set():
            try:
                with self._lock:
                    self._check_fault()
                    poll_recovery(self.robot)
                    self._tick_hands()
                    self._hand_guard_tick()
                    self._check_fault()
                    if not self._command_pause.is_set():
                        try:
                            self.robot.send_action(self._action())
                            self._stale_since = None
                        except TargetValidationPending:
                            pass  # the driver is still validating; try again next tick
                        except StaleObservationError:
                            now = time.monotonic()
                            self._stale_since = self._stale_since or now
                            if now - self._stale_since > self.config.stale_grace_s:
                                raise
            except Exception as exc:  # noqa: BLE001 - latch, hold, stop commanding
                with self._lock:
                    self._fault = self._fault or f"{type(exc).__name__}: {exc}"
                    fault = self._fault
                print(f"[linker] FAULT: {fault} -- requesting a group hold")
                try:
                    request_group_hold(self.robot)
                except Exception as hold_exc:  # noqa: BLE001
                    print(f"[linker] group hold failed: {hold_exc}")
                for finished in self._active.values():
                    if finished is not None:
                        finished.set()
                return
            next_t += period
            delay = next_t - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            else:
                next_t = time.monotonic()  # overran; do not burst to catch up

    # -- cameras ----------------------------------------------------------------------
    def read_camera(self, name: str) -> np.ndarray:
        """Latest RGB frame (HxWx3 uint8) of the preset camera ``name``."""
        cam = self.robot.cameras.get(name)
        if cam is None:
            raise KeyError(f"camera {name!r} is not in the preset; cameras: {sorted(self.robot.cameras)}")
        with self._lock:
            if hasattr(cam, "read_frame"):
                frame = cam.read_frame()[0]
            elif hasattr(cam, "read_latest"):
                frame = cam.read_latest()
            else:
                frame = cam.async_read()
        return np.asarray(frame)


class LinkerArmView:
    """Per-arm duck-typed robot over a :class:`LinkerRig` (what the controllers drive)."""

    def __init__(self, rig: LinkerRig, side: str) -> None:
        self.rig = rig
        self.side = side
        # Open/closed from the last hand command (the pseudo width is only indicative).
        self.hand_closed: Optional[bool] = None
        self._hand_primitive: Optional[str] = None
        self._hand_action_status = "unknown"
        # False after a setpoint the IK rejected (the arm holds its last target).
        self.last_ik_ok = True

    def get_ee_pose(self) -> np.ndarray:
        return self.rig.ee_pose(self.side)

    def joint_limit_note(self) -> str:
        """Nearest joint-limit explanation for a stalled step (empty when clear)."""
        return self.rig.joint_limit_note(self.side)

    def update_desired_ee_pose(self, pose: np.ndarray) -> None:
        self.last_ik_ok = self.rig.set_ee_target(self.side, pose)

    def set_arm_joints(self, q: np.ndarray) -> bool:
        """Direct joint target for a pre-validated path (the caller owns the plan)."""
        self.last_ik_ok = self.rig.set_arm_joints(self.side, np.asarray(q, dtype=float))
        return self.last_ik_ok

    def sdk_move_arm(
        self, positions, *, velocity_scale: float = 0.2,
        acceleration_scale: float = 0.5, timeout_s: float = 60.0,
    ) -> None:
        """Controller-side SDK MoveAbsJ (smooth; the caller pre-checked the path)."""
        self.rig.sdk_move_arm(
            self.side, positions, velocity_scale=velocity_scale,
            acceleration_scale=acceleration_scale, timeout_s=timeout_s,
        )

    @property
    def motion_block_reason(self) -> Optional[str]:
        return self.rig.motion_block_reason

    def motion_batch(self) -> AbstractContextManager[None]:
        """Join the shared step's cancellation scope (also usable standalone)."""
        return self.rig.motion_batch()

    def preview_ee_target(self, pose: np.ndarray) -> bool:
        self.last_ik_ok = self.rig.preview_ee_target(self.side, pose)
        return self.last_ik_ok

    def preview_ee_path(self, poses: list[np.ndarray]) -> bool:
        self.last_ik_ok = self.rig.preview_ee_path(self.side, poses)
        return self.last_ik_ok

    def solve_ee_joints(
        self, pose: np.ndarray, seed: np.ndarray | None = None, *, check_jump: bool = True,
    ):
        """Return the IK joint endpoint for a pose, without moving or retargeting."""
        return self.rig.solve_ee_joints(self.side, pose, seed, check_jump=check_jump)

    def abort_motion(self, reason: str) -> None:
        self.rig.abort_motion(reason, side=self.side)

    def wait_reached(self, tolerance_rad: float, timeout_s: float) -> bool:
        return self.rig.wait_arm_reached(self.side, tolerance_rad, timeout_s)

    def invalidate_commanded_pose(self) -> None:
        """Hold where the arm is now (after the controller re-syncs to the measured pose)."""
        if self.rig.set_arm_joints(self.side, self.rig.arm_q(self.side)):
            self.last_ik_ok = True

    def get_joint_positions(self) -> np.ndarray:
        return self.rig.arm_q(self.side)

    def move_to_joint_positions(
        self, positions: np.ndarray, time_to_go: float = 0.0, *,
        speed_rad_s: float | None = None,
    ) -> None:
        """Joint-interpolate to ``positions`` and wait until the arm arrives."""
        del time_to_go  # the joint speed is bounded by speed_rad_s/begin_speed_rad_s
        self.rig.go_joints({self.side: positions}, speed_rad_s=speed_rad_s)

    def get_gripper_position(self) -> np.ndarray:
        """Pseudo jaw width (m): open_width_m at a flat hand, 0 at a full fist."""
        flex = self.rig.finger_flexion(self.side)
        return np.array([float(self.rig.config.open_width_m) * (1.0 - flex)])

    def control_gripper(self, close: bool) -> None:
        """GRASP / RELEASE: run the configured grasp / release gesture to completion."""
        cfg = self.rig.config
        primitive = cfg.grasp_gesture if close else cfg.release_gesture
        self._run_hand_action(primitive, closed=bool(close))

    def execute_gesture(self, primitive: str, timeout_s: Optional[float] = None) -> bool:
        cfg = self.rig.config
        closed = None
        if primitive == cfg.grasp_gesture:
            closed = True
        elif primitive == cfg.release_gesture:
            closed = False
        self._run_hand_action(primitive, closed=closed, timeout_s=timeout_s)
        return True

    def grasp_hand_contract(self) -> dict[str, Any]:
        return self.rig.grasp_hand_contract(self.side)

    def get_hand_joint_positions(self) -> np.ndarray:
        return self.rig.hand_q(self.side)

    def release_hand_positions(self) -> np.ndarray:
        """Final calibrated release pose in backend joint order, without commanding it."""
        return self.rig.hand_primitive_positions(
            self.side, self.release_primitive, self.get_hand_joint_positions(),
        )[-1].copy()

    def planned_hand_floor(self, pose: np.ndarray, positions: list[np.ndarray]) -> float:
        return self.rig.planned_hand_floor(self.side, pose, positions)

    def execute_hand_pose(
        self, positions: np.ndarray, *, closed: bool, duration_s: float, timeout_s: float,
    ) -> None:
        """Run an in-memory pose through the existing single-writer primitive runner."""
        with self.rig.temporary_hand_pose(self.side, positions, duration_s) as primitive:
            self._run_hand_action(primitive, closed=closed, timeout_s=timeout_s)

    def _run_hand_action(
        self, primitive: str, *, closed: Optional[bool], timeout_s: Optional[float] = None
    ) -> None:
        with self.rig._lock:
            self._hand_primitive = primitive
            self._hand_action_status = "unknown"
        try:
            if not self.rig.run_gesture(self.side, primitive, timeout_s=timeout_s):
                self.abort_motion(f"hand gesture {primitive!r} did not complete")
                raise MotionBlockedError(self.motion_block_reason)
        except MotionBlockedError:
            with self.rig._lock:
                self._hand_action_status = "blocked"
            raise
        except Exception:
            with self.rig._lock:
                self._hand_action_status = "error"
            raise
        with self.rig._lock:
            # A custom gesture's open/closed meaning comes from the controller spec.
            self.hand_closed = closed
            settled = self.rig.gesture_settle_status(self.side)
            self._hand_action_status = {
                "settled": "completed", "settle_timeout": "unsettled"
            }.get(settled, "unknown")

    def hand_feedback(self) -> dict[str, Any]:
        """Describe the last hand command without inferring object retention or jaw width."""
        with self.rig._lock:
            command = "UNKNOWN"
            if self._hand_action_status == "completed" and self.hand_closed is not None:
                command = "CLOSED" if self.hand_closed else "OPEN"
            return {
                "gripper_state_source": "hand_gesture",
                "gripper_command_name": command,
                "hand_primitive": self._hand_primitive,
                "hand_action_status": self._hand_action_status,
                "object_grasp_state": "unverified",
            }

    # -- lowest-point hand guard (what LinkerAtomicController reads) -----------------
    @property
    def grasp_primitive(self) -> str:
        """The hand primitive GRASP runs (rig config ``grasp_gesture``)."""
        return self.rig.config.grasp_gesture

    @property
    def release_primitive(self) -> str:
        """The hand primitive RELEASE runs (rig config ``release_gesture``)."""
        return self.rig.config.release_gesture

    @property
    def table_z_m(self) -> Optional[float]:
        """Calibrated tabletop height in the aligned torso/world frame (None: unguarded)."""
        return self.rig.hand_table_z(self.side)

    def z_floor_for(self, pose7: np.ndarray) -> Optional[float]:
        return self.rig.z_floor_for(self.side, pose7)

    def hand_change_floor(self, primitive: str, pose7: np.ndarray) -> Optional[float]:
        return self.rig.hand_change_floor(self.side, primitive, pose7)

    def hand_guard_description(self) -> str:
        return self.rig.hand_guard_description(self.side)

    def close(self) -> None:
        """The rig owns the connection; closing one arm view is a no-op."""
