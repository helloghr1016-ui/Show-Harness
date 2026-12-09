"""Linker rig (Rokae arm + LinkerHand) real-robot atomic-action controller.

The translation -> Cartesian-setpoint machinery is inherited from
:class:`interpreters.real_atomic_controller.RealAtomicController`. The robot is a
:class:`core.linker.linker_interface.LinkerArmView`: a setpoint becomes a joint target
through the rig's DLS IK, and the rig's 50 Hz command thread drives it through
``send_action`` (which rate-limits every tick). This subclass adds only what is
specific to that backend:

* **Settle on arrival** -- after the base settle the controller waits until the
  measured joints reach the target, so the next observation shows the finished move.
* **Hand state** -- the hand has no jaw width. Open/closed comes from the last hand
  command (GRASP / RELEASE / a gesture word), not from the pseudo width.
* **Motion guard** -- preflight the full target before interpolation. IK rejection,
  failure to arrive, or insufficient measured progress cancels the shared motion
  batch and re-syncs setpoints to measured poses. Blocked results reach the policy
  as execution feedback instead of leaving unreachable targets active.

GRASP / RELEASE run the rig's configured grasp / release gestures; ``HAND_*`` gesture
words run through the base controller's gesture branch (``robot.execute_gesture``).
"""
from __future__ import annotations

import threading
import time
from contextlib import contextmanager, nullcontext
from typing import Any, Iterator, Optional

import numpy as np
from scipy.spatial.transform import Rotation as R

from core.action_units import MOVE_ATOMS, ROTATE_ATOMS, TILT_ATOMS
from core.linker.linker_interface import LIMIT_CLIP_MARKER, MotionBlockedError as _MotionBlocked
from interpreters.real_atomic_controller import (
    AtomicStepResult,
    RealAtomicController,
    euler_to_quat,
    quat_to_euler,
)

# Retained for base-controller configuration compatibility. Linker hand state uses
# command feedback, including UNKNOWN before the first command, rather than width.
LINKER_GRIPPER_CLOSE_THRESHOLD_M = 0.04
# Measured-vs-setpoint gap (m) that triggers a setpoint re-sync.
DEFAULT_DIVERGENCE_RESYNC_M = 0.03
# A previewed rotation must raise the tightest joint margin by at least this much to be
# worth suggesting to the policy; a 5 deg turn that gains under ~1 deg is not a relief.
MIN_ROTATION_RELIEF_RAD = 0.02


class LinkerAtomicController(RealAtomicController):
    """Maps atomic VLM tokens to motion on one arm of the linker rig."""

    LOG_TAG = "linker-atomic"
    gripper_state_source = "hand_gesture"

    def __init__(
        self,
        robot: Any,
        *args: Any,
        reach_tolerance_rad: float = 0.01,
        reach_timeout_s: float = 3.0,
        divergence_resync_m: Optional[float] = DEFAULT_DIVERGENCE_RESYNC_M,
        gripper_close_threshold_m: float = LINKER_GRIPPER_CLOSE_THRESHOLD_M,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            robot, *args, gripper_close_threshold_m=gripper_close_threshold_m, **kwargs
        )
        self.reach_tolerance_rad = float(reach_tolerance_rad)
        self.reach_timeout_s = float(reach_timeout_s)
        self.divergence_resync_m = (
            None if divergence_resync_m is None else float(divergence_resync_m)
        )
        self._preflight_barrier: Optional[threading.Barrier] = None
        self._step_delta = np.zeros(3)
        self._step_yaw = 0.0
        self._step_rotation = np.zeros(3)
        self._step_kind = ""
        # Euler yaw is ambiguous after pitch/roll. Account only for measured world-Z
        # travel from explicit yaw actions, including partially completed actions.
        self._world_yaw_total = 0.0
        primitives = kwargs.get("atomic_primitives", {})
        self._tilt_axes = {}
        for token in TILT_ATOMS:
            if token in primitives:
                axis = np.asarray(primitives[token], dtype=float)
                if axis.shape != (3,) or not np.isfinite(axis).all() or not np.isclose(np.linalg.norm(axis), 1):
                    raise ValueError(f"{token} must define a finite unit world axis")
                self._tilt_axes[token] = axis

    @contextmanager
    def motion_preflight(self, barrier: threading.Barrier) -> Iterator[None]:
        """Let a dual runner wait for both full targets before either ramp starts."""
        self._preflight_barrier = barrier
        try:
            yield
        finally:
            self._preflight_barrier = None

    def step(
        self,
        token: str,
        target_in_wrist: Optional[bool] = None,
        continuous: bool = False,
        motion_frame: Optional[str] = None,
        step_override_m: Optional[float] = None,
    ) -> AtomicStepResult:
        batch = getattr(self.robot, "motion_batch", None)
        with batch() if callable(batch) else nullcontext():
            self._ensure_synced()
            pre_pose = np.asarray(self.robot.get_ee_pose(), dtype=float)
            self._step_delta = np.zeros(3)
            self._step_yaw = 0.0
            self._step_rotation = np.zeros(3)
            self._step_kind = ""
            try:
                # Motion tokens must first resolve their intended delta, even when
                # their peer has already blocked, so feedback preserves the request.
                normalized = token.strip().upper()
                if normalized in ROTATE_ATOMS + TILT_ATOMS:
                    return self._rotate_world(normalized, pre_pose)
                if normalized not in MOVE_ATOMS:
                    self._check_motion_blocked()
                result = super().step(
                    token, target_in_wrist=target_in_wrist, continuous=continuous,
                    motion_frame=motion_frame, step_override_m=step_override_m,
                )
                self._check_motion_blocked()
                return result
            except _MotionBlocked as exc:
                result = AtomicStepResult(
                    token=token.strip().upper(), kind=self._step_kind or "stop",
                    intended_delta_m=self._step_delta.copy(), intended_yaw_rad=self._step_yaw,
                    intended_rotation_vector_rad=self._step_rotation.copy(),
                    pre_pose=pre_pose, gripper_closed=self.gripper_closed,
                )
                return self.mark_motion_blocked(result, str(exc))
            finally:
                # Release a peer waiting in preflight if this step returned early or
                # raised a real driver error. Such errors still propagate unchanged.
                if self._preflight_barrier is not None:
                    self._preflight_barrier.abort()

    def _check_motion_blocked(self) -> None:
        reason = getattr(self.robot, "motion_block_reason", "")
        if reason:
            raise _MotionBlocked(str(reason))

    def _block_motion(self, reason: str) -> None:
        abort = getattr(self.robot, "abort_motion", None)
        if callable(abort):
            abort(reason)
        self._check_motion_blocked()
        raise _MotionBlocked(reason)

    def mark_motion_blocked(self, result: AtomicStepResult, reason: str) -> AtomicStepResult:
        """Resync after a shared hold, including a peer that finished before the hold."""
        self._stream_hot = False
        self._stream_dir = None
        measured = np.asarray(self.robot.get_ee_pose(), dtype=float)
        self._target_pos = measured[:3].copy()
        self._target_euler = quat_to_euler(measured[3:])
        invalidate = getattr(self.robot, "invalidate_commanded_pose", None)
        if callable(invalidate):
            invalidate()
        result.target_pose = self.target_pose
        result.post_pose = measured
        result.motion_blocked = True
        result.blocked_condition = "motion"
        result.done = False
        relief = self._limit_relief_note(result, reason)
        result.note = f"motion blocked: {reason}"
        if relief:
            result.note += f"; {relief}"
        result.note += "; setpoint re-synced to measured"
        return result

    def _limit_relief_note(self, result: AtomicStepResult, reason: str) -> str:
        """Advisory, previewed adjustment for a blocked IK step.

        Two cases get a concrete suggestion instead of leaving the model to repeat
        STILL: a joint clipped at its inset limit (a rotation can raise its margin),
        and an IK residual with no clipping (the requested step is beyond the pose
        reachable from this configuration; a small adjustment can change the geometry
        so the same step becomes reachable). Nothing is commanded; every suggestion
        still passes the complete execution guard.
        """
        side = getattr(self.robot, "side", None)
        text = str(reason)
        if side not in ("left", "right") or not text.startswith(f"{side}:"):
            # In dual mode the runner refreshes the peer with the same reason; only the
            # blocked arm gets a relief suggestion.
            return ""
        rig = getattr(self.robot, "rig", None)
        if rig is None:
            return ""
        if LIMIT_CLIP_MARKER in text:
            plugin = self.rotation_plugin
            if plugin is None or not getattr(plugin, "enabled", False):
                return ""
            return self._rotation_margin_relief(side, rig)
        if "IK position error" in text or "IK orientation error" in text:
            return self._reach_relief(side, rig, result)
        return ""

    def _rotation_tokens(self, pose: np.ndarray) -> list[tuple[str, np.ndarray]]:
        """Offered world rotation tokens as ``(token, rotation vector)`` from this pose."""
        plugin = self.rotation_plugin
        if plugin is None or not getattr(plugin, "enabled", False):
            return []
        angle = float(min(self.yaw_step_rad, self.max_rotation_delta_rad))
        if not np.isfinite(angle) or angle <= 1e-9:
            return []
        candidates: list[tuple[str, np.ndarray]] = []
        accumulated = float(getattr(self, "_world_yaw_total", 0.0))
        yaw_cap = float(getattr(plugin, "max_accumulated_yaw_rad", np.inf))
        allowed = max(yaw_cap, abs(accumulated))
        for token in ROTATE_ATOMS:
            step = float(self.yaw_signs[token]) * angle
            if abs(accumulated + step) > allowed + 1e-9:
                continue
            candidates.append((token, np.array([0.0, 0.0, step])))
        if getattr(plugin, "world_frame", False):
            for token, axis in self._tilt_axes.items():
                candidates.append((token, np.asarray(axis, dtype=float) * angle))
        return candidates

    def _rotation_margin_relief(self, side: str, rig: Any) -> str:
        """Name the offered rotation that most increases the tightest joint margin."""
        preview = getattr(rig, "preview_pose_margins", None)
        if not callable(preview):
            return ""
        try:
            pose = np.asarray(self.robot.get_ee_pose(), dtype=float)
        except Exception:
            return ""
        if pose.shape != (7,) or not np.isfinite(pose).all():
            return ""
        start = R.from_quat(pose[3:])
        best: Optional[tuple[float, str, np.ndarray, dict[str, Any]]] = None
        for token, rotvec in self._rotation_tokens(pose):
            quat = (R.from_rotvec(rotvec) * start).as_quat()
            candidate = np.concatenate([pose[:3], quat])
            try:
                measured = preview(side, candidate)
            except Exception:
                measured = None
            if not isinstance(measured, dict) or not measured.get("feasible"):
                continue
            after = measured.get("margin_after_rad")
            if (
                not isinstance(after, (int, float))
                or isinstance(after, bool)
                or not np.isfinite(after)
            ):
                continue
            if best is None or float(after) > best[0]:
                best = (float(after), token, rotvec, measured)
        if best is None:
            return (
                "rotation relief preview found no reachable single-step turn from this "
                "pose; a translation or a different route is needed"
            )
        after, token, rotvec, measured = best
        before = measured.get("margin_before_rad")
        if (
            not isinstance(before, (int, float))
            or isinstance(before, bool)
            or not np.isfinite(before)
        ):
            return ""
        if after < float(before) + MIN_ROTATION_RELIEF_RAD:
            return (
                "rotation relief preview found no single-step turn that increases the "
                "tightest joint margin; a translation or a different route is needed"
            )
        angle = float(np.linalg.norm(rotvec))
        return (
            f"rotation relief preview (not executed): {token} {np.degrees(angle):.0f} deg "
            f"around the world axis raises the tightest joint margin from "
            f"{np.degrees(float(before)):.1f} deg ({measured.get('joint_before')}) to "
            f"{np.degrees(after):.1f} deg ({measured.get('joint_after')}); the chosen turn "
            "still passes the full execution guard"
        )

    def _reach_relief(self, side: str, rig: Any, result: AtomicStepResult) -> str:
        """Name a small adjustment after which the same blocked step is reachable.

        The requested step can miss by a millimetre or two at the reachable boundary
        even though no joint is clipped (observed: a carry repeatedly stepping left
        until the IK residual blocked it, then STILL because no alternative was
        visible). For each offered small adjustment, preview the adjustment and then
        the blocked translation from the adjusted pose; name the ones that make the
        retry feasible. Undoing the blocked direction and repeating it is skipped
        because it cannot make progress.
        """
        preview = getattr(rig, "preview_pose_sequence", None)
        if not callable(preview):
            return ""
        delta = getattr(result, "intended_delta_m", None)
        try:
            delta = np.asarray(delta, dtype=float).reshape(-1)
        except (TypeError, ValueError):
            return ""
        if delta.shape != (3,) or not np.isfinite(delta).all():
            return ""
        magnitude = float(np.linalg.norm(delta))
        if magnitude <= 1e-6:
            return ""
        try:
            pose = np.asarray(self.robot.get_ee_pose(), dtype=float)
        except Exception:
            return ""
        if pose.shape != (7,) or not np.isfinite(pose).all():
            return ""
        direction = delta / magnitude
        blocked = str(getattr(result, "token", "")).strip().upper() or "move"
        feasible: list[tuple[float, str, str, str]] = []
        for token in MOVE_ATOMS:
            if token == blocked:
                continue
            vector = np.asarray(self.move_vectors[token], dtype=float)
            if float(np.dot(vector, direction)) < -0.9:
                # Retreating and then repeating the blocked step cannot progress.
                continue
            try:
                step, _ = self._effective_step_m(token, pose, None)
            except Exception:
                continue
            if not np.isfinite(step) or step <= 0:
                continue
            adjusted = pose.copy()
            adjusted[:3] += vector * float(step)
            retry = adjusted.copy()
            retry[:3] += delta
            try:
                outcome = preview(side, [adjusted, retry])
            except Exception:
                outcome = None
            if not isinstance(outcome, dict) or not outcome.get("feasible"):
                continue
            margins = outcome.get("margins") or [{}]
            last = margins[-1] if isinstance(margins[-1], dict) else {}
            feasible.append((
                float(last.get("margin_rad", 0.0)), token,
                f"{float(step) * 1000:.0f} mm", str(last.get("joint", "")),
            ))
        start = R.from_quat(pose[3:])
        for token, rotvec in self._rotation_tokens(pose):
            quat = (R.from_rotvec(rotvec) * start).as_quat()
            adjusted = np.concatenate([pose[:3], quat])
            retry = adjusted.copy()
            retry[:3] += delta
            try:
                outcome = preview(side, [adjusted, retry])
            except Exception:
                outcome = None
            if not isinstance(outcome, dict) or not outcome.get("feasible"):
                continue
            margins = outcome.get("margins") or [{}]
            last = margins[-1] if isinstance(margins[-1], dict) else {}
            feasible.append((
                float(last.get("margin_rad", 0.0)), token,
                f"{np.degrees(np.linalg.norm(rotvec)):.0f} deg", str(last.get("joint", "")),
            ))
        if not feasible:
            return (
                "reach relief preview found no single small adjustment from this pose "
                "that makes the blocked move reachable; a different route is needed"
            )
        feasible.sort(key=lambda item: item[0], reverse=True)
        parts = [
            f"{token} {size} then the same {blocked} is reachable "
            f"(tightest margin {np.degrees(margin):.1f} deg, {joint})"
            for margin, token, size, joint in feasible[:2]
        ]
        return (
            "reach relief preview (not executed): the requested step is beyond the IK "
            "tolerance from this pose; " + "; ".join(parts)
            + ". Every choice still passes the full execution guard"
        )

    def _drive_to_target(
        self, start_pos: np.ndarray, start_euler: np.ndarray, continuous: bool = False
    ) -> None:
        self._preflight_target()
        super()._drive_to_target(start_pos, start_euler, continuous=continuous)

    def _preflight_target(self) -> None:
        """Validate the full target and join the peer before sending any waypoints."""
        self._check_motion_blocked()
        preview = getattr(self.robot, "preview_ee_target", None)
        if callable(preview) and not preview(self.target_pose):
            self._block_motion("IK rejected the full motion target")
        barrier, self._preflight_barrier = self._preflight_barrier, None
        if barrier is not None:
            try:
                barrier.wait(timeout=max(1.0, self.reach_timeout_s))
            except threading.BrokenBarrierError:
                self._block_motion("peer motion preflight did not complete")
        self._check_motion_blocked()

    def _rotate_world(self, token: str, pre_pose: np.ndarray) -> AtomicStepResult:
        """Rotate about a fixed world axis at the measured TCP, without Euler ramps."""
        self._step_kind = "rotate"
        plugin = self.rotation_plugin
        if token in TILT_ATOMS:
            if plugin is None or not plugin.enabled or not plugin.world_frame:
                self._block_motion("pitch/roll actions are not enabled")
            if token not in self._tilt_axes:
                self._block_motion(f"missing world rotation axis for {token}")
            axis = self._tilt_axes[token]
        else:
            axis = np.asarray([0.0, 0.0, self.yaw_signs[token]])
        angle = float(np.clip(self.yaw_step_rad, 0.0, self.max_rotation_delta_rad))
        self._step_rotation = axis * angle
        self._step_yaw = float(self._step_rotation[2])
        self._check_motion_blocked()
        if angle <= 1e-12:
            self._block_motion("rotation step is zero")
        if token in ROTATE_ATOMS and plugin is not None and plugin.enabled:
            # Allow a reverse step back toward the allowed range after a slight
            # measured overshoot, and tolerate quaternion round-off at the boundary.
            limit = max(plugin.max_accumulated_yaw_rad, abs(self._world_yaw_total))
            if abs(self._world_yaw_total + self._step_yaw) > limit + 1e-9:
                self._block_motion("accumulated yaw limit reached; reverse yaw or choose another axis")
        start = R.from_quat(pre_pose[3:])

        def pose_at(fraction: float) -> np.ndarray:
            quat = (R.from_rotvec(self._step_rotation * fraction) * start).as_quat()
            return np.concatenate([pre_pose[:3], quat])

        target = pose_at(1.0)
        self._target_pos = target[:3].copy()
        self._target_euler = quat_to_euler(target[3:])
        smooth = self.smooth_plugin
        fractions, dt_s = smooth.plan(0.0, 0.0, 0.0) if smooth is not None and smooth.enabled else ([1.0], 0.0)
        # Check the interior of the arc as well as every commanded waypoint before
        # either arm starts. Recheck hand geometry during execution as well.
        samples = max(1, int(np.ceil(angle / np.radians(0.5))))
        for fraction in sorted(set(np.linspace(0.0, 1.0, samples + 1)) | set(fractions)):
            self._check_rotation_floor(pose_at(fraction))
        self._preflight_target()
        self._stream_hot = False
        self._stream_dir = None
        post_pose = None
        try:
            for fraction in fractions:
                self._update_desired_ee_pose(pose_at(fraction))
                if dt_s > 0:
                    time.sleep(dt_s)
            self._settle(re_command=True)
            post_pose = np.asarray(self.robot.get_ee_pose(), dtype=float)
            measured = (R.from_quat(post_pose[3:]) * start.inv()).as_rotvec()
            travelled = float(np.dot(measured, axis))
            if travelled <= 0.01:
                self._block_motion(
                    f"no measured rotation along requested axis: requested {np.degrees(angle):.2f} deg, "
                    f"measured {np.degrees(travelled):.2f} deg"
                )
            config = getattr(getattr(self.robot, "rig", None), "config", None)
            tolerance = float(getattr(config, "ik_orientation_tolerance_rad", 0.035))
            error = float((R.from_quat(post_pose[3:]) * R.from_quat(target[3:]).inv()).magnitude())
            if error > tolerance:
                self._block_motion(f"measured orientation error {np.degrees(error):.2f} deg > {np.degrees(tolerance):.2f} deg")
            position_error = float(np.linalg.norm(post_pose[:3] - target[:3]))
            position_tolerance = float(getattr(config, "ik_position_tolerance_m", 0.002))
            if position_error > position_tolerance:
                self._block_motion(f"TCP drift during rotation: {position_error * 1000:.1f} mm > {position_tolerance * 1000:.1f} mm")
            return AtomicStepResult(
                token=token, kind="rotate", intended_yaw_rad=self._step_yaw,
                intended_rotation_vector_rad=self._step_rotation.copy(),
                pre_pose=pre_pose, target_pose=target, post_pose=post_pose,
                gripper_closed=self.gripper_closed,
            )
        finally:
            if token in ROTATE_ATOMS:
                # Reuse the completed observation; on failure account for partial
                # travel if feedback is available, without masking a driver fault.
                measured = post_pose
                if measured is None:
                    try:
                        measured = np.asarray(self.robot.get_ee_pose(), dtype=float)
                    except Exception:
                        measured = None
                if measured is not None and measured.shape == (7,) and np.isfinite(measured).all() and np.linalg.norm(measured[3:]) > 1e-12:
                    self._world_yaw_total += float((R.from_quat(measured[3:]) * start.inv()).as_rotvec()[2])

    def _check_rotation_floor(self, pose: np.ndarray) -> None:
        self._check_motion_blocked()
        floor = self._z_floor_for_pose(pose)
        if floor is not None and float(pose[2]) < floor - 1e-6:
            self._block_motion(
                f"rotation clearance blocked: TCP z {pose[2]:.4f} m < required {floor:.4f} m "
                "along the hand rotation arc; lift with MV_UP if clear, then reassess"
            )

    def _update_desired_ee_pose(self, pose: np.ndarray) -> None:
        self._check_motion_blocked()
        if self._step_kind == "rotate":
            self._check_rotation_floor(pose)
        super()._update_desired_ee_pose(pose)
        self._check_motion_blocked()
        if not bool(getattr(self.robot, "last_ik_ok", True)):
            self._block_motion("IK rejected the setpoint")

    def sync_from_robot(self) -> np.ndarray:
        pose = super().sync_from_robot()
        commanded = getattr(self.robot, "hand_closed", None)
        # Unknown command state must not inherit the base class's pseudo-width guess.
        self.gripper_closed = None if commanded is None else bool(commanded)
        return pose

    # -- hand lowest-point floor -------------------------------------------------
    def _setpoint_pose(self) -> np.ndarray:
        return np.concatenate([self._target_pos, euler_to_quat(self._target_euler)])

    def _active_z_floor(self) -> Optional[float]:
        """The scalar floor AND the hand's lowest-point floor for this setpoint.

        The rig computes ``table + clearance + drop(measured hand q, setpoint
        orientation)`` from the O6 URDF, so an extended hand, a curled fist and a
        rotated wrist each get their own correct limit. Sides without a calibrated
        hand.floor entry fall back to the scalar ``z_floor_m`` unchanged.
        """
        return self._z_floor_for_pose(self._setpoint_pose())

    def _z_floor_for_pose(self, pose: np.ndarray) -> Optional[float]:
        floors: list[float] = []
        if self.z_floor_m is not None:
            floors.append(float(self.z_floor_m))
        resolve = getattr(self.robot, "z_floor_for", None)
        if callable(resolve):
            hand_floor = resolve(pose)
            if hand_floor is not None:
                floors.append(float(hand_floor))
        return max(floors) if floors else None

    def _lift_for_hand_change(
        self, primitive: Optional[str], token: str, pre_pose: np.ndarray
    ) -> str:
        """Raise the TCP until the incoming hand pose can reshape without touching.

        The fingers sweep below the TCP by a pose- (and orientation-) dependent amount;
        opening a fist above the table extends the fingers several centimetres lower.
        The rig previews the primitive's nominal trajectory and returns the TCP height
        it needs; this lifts there in max-delta chunks before the hand moves.
        """
        if not primitive:
            return ""
        resolve = getattr(self.robot, "hand_change_floor", None)
        if not callable(resolve):
            return ""
        required = resolve(str(primitive), self._setpoint_pose())
        if required is None:
            return ""
        start_z = float(self._target_pos[2])
        if float(required) <= start_z + 1e-4:
            return ""
        self.end_stream()  # the lift is its own motion; do not blend into a descent
        for _ in range(12):
            remaining = float(required) - float(self._target_pos[2])
            if remaining <= 1e-4:
                break
            chunk = min(remaining, float(self.max_position_delta_m))
            self._apply_motion(
                np.asarray([0.0, 0.0, chunk], dtype=float),
                0.0,
                kind="lift",
                pre_pose=pre_pose,
                token=token,
            )
        lifted = float(self._target_pos[2]) - start_z
        # Judge the gate on the MEASURED height: an IK that misses the setpoint by a few
        # millimetres to centimetres still counts as "arrived" in the setpoint, and the
        # fingers must not reshape while the physical arm is below the floor.
        measured_z = float(np.asarray(self.robot.get_ee_pose(), dtype=float)[2])
        shortfall = float(required) - measured_z
        if shortfall > 1e-3:
            # Gate the reshape: with the arm this far below the clearance floor, moving
            # the fingers would sweep them into the table (the reactive tick guard holds
            # in the same IK-reject case). Block the hand change instead of warning.
            raise RuntimeError(
                f"{token}: refusing to reshape the hand to {primitive!r}: the measured TCP is "
                f"{shortfall:.3f} m below the {float(required):.3f} m it needs to keep the "
                "fingertips above the table (IK / joint limit?)"
            )
        if lifted <= 1e-6:
            return ""
        if self.verbose:
            print(
                f"[{self.LOG_TAG}] {token:<9} lifted {lifted:.3f} m before the hand "
                f"changed to {primitive!r} (fingertips would have reached the table)"
            )
        return f"lifted {lifted:.3f} m before reshaping to {primitive}"

    def _apply_gripper(self, close: bool, pre_pose: np.ndarray, token: str) -> AtomicStepResult:
        previous = self.gripper_closed
        primitive = getattr(self.robot, "grasp_primitive" if close else "release_primitive", None)
        snapshot = getattr(self.robot, "hand_feedback", None)
        if callable(snapshot):
            feedback = snapshot()
            status = feedback.get("hand_action_status", "unknown")
            if feedback.get("hand_primitive") != primitive or status in (
                "unknown", "blocked", "error",
            ) or (not close and status == "unsettled"):
                # Two closing poses can be different actions (e.g. fist vs recorded grasp).
                # An unfinished OPEN must be retryable. Preserve close deduplication:
                # an unsettled close may be contact, and replaying it can squeeze an object.
                self.gripper_closed = None
        changed = self.gripper_closed is None or bool(self.gripper_closed) != bool(close)
        lift_note = ""
        try:
            if changed:
                lift_note = self._lift_for_hand_change(primitive, token, pre_pose)
            result = super()._apply_gripper(close, pre_pose=pre_pose, token=token)
        except Exception:
            self.gripper_closed = previous
            raise
        if lift_note:
            result.note = f"{lift_note}; {result.note}" if result.note else lift_note
        return result

    def _apply_gesture(self, token: str, pre_pose: np.ndarray) -> AtomicStepResult:
        spec = self.gesture_plugin.spec(token)
        lift_note = self._lift_for_hand_change(spec.primitive, token, pre_pose)
        result = super()._apply_gesture(token, pre_pose=pre_pose)
        # Keep the view's hand state in step, or the next sync_from_robot undoes it.
        if hasattr(self.robot, "hand_closed"):
            self.robot.hand_closed = bool(self.gripper_closed)
        if lift_note:
            result.note = f"{lift_note}; {result.note}" if result.note else lift_note
        return result

    def _settle(self, re_command: bool) -> None:
        self._check_motion_blocked()
        super()._settle(re_command)
        self._check_motion_blocked()
        wait = getattr(self.robot, "wait_reached", None)
        if callable(wait) and not wait(self.reach_tolerance_rad, self.reach_timeout_s):
            explain = getattr(self.robot, "joint_limit_note", None)
            limit_note = explain() if callable(explain) else ""
            self._block_motion(
                f"arm did not reach its target within {self.reach_timeout_s:.1f}s"
                + (f". {limit_note}" if limit_note else "")
            )
        self._check_motion_blocked()

    def _apply_motion(
        self,
        delta_pos: np.ndarray,
        yaw: float,
        kind: str,
        pre_pose: np.ndarray,
        token: str,
        continuous: bool = False,
    ) -> AtomicStepResult:
        self._step_delta = np.clip(delta_pos, -self.max_position_delta_m, self.max_position_delta_m)
        self._step_yaw = float(np.clip(yaw, -self.max_rotation_delta_rad, self.max_rotation_delta_rad))
        self._step_kind = kind
        if kind == "rotate" and abs(self._step_yaw) < 1e-12:
            self._block_motion("rotation has no permitted yaw: accumulated yaw limit reached")
        result = super()._apply_motion(
            delta_pos, yaw, kind=kind, pre_pose=pre_pose, token=token, continuous=continuous
        )
        if not continuous and result.post_pose is not None:
            if kind in ("rotate", "realign") and abs(self._step_yaw) > 0.01:
                before_q = np.asarray(pre_pose[3:], dtype=float)
                after_q = np.asarray(result.post_pose[3:], dtype=float)
                norms = float(np.linalg.norm(before_q) * np.linalg.norm(after_q))
                if not np.isfinite(norms) or norms < 1e-12:
                    self._block_motion("invalid measured orientation after rotation")
                cosine = np.clip(abs(float(before_q @ after_q)) / norms, 0.0, 1.0)
                angle = float(2.0 * np.arccos(cosine))
                if angle <= 0.01:
                    self._block_motion(
                        f"no measured rotation: requested {np.degrees(abs(self._step_yaw)):.2f} deg, "
                        f"measured {np.degrees(angle):.2f} deg"
                    )
            expected = self._target_pos - pre_pose[:3]
            distance = float(np.linalg.norm(expected))
            config = getattr(getattr(self.robot, "rig", None), "config", None)
            tolerance = float(getattr(config, "ik_position_tolerance_m", 0.002))
            if distance > 2 * tolerance:
                travelled = float(np.dot(result.post_pose[:3] - pre_pose[:3], expected / distance))
                if travelled <= tolerance:
                    self._block_motion(
                        f"no measured progress: requested {distance * 1000:.1f} mm, "
                        f"travelled {travelled * 1000:.1f} mm along the requested direction"
                    )
        return self._guard_divergence(result)

    def _guard_divergence(self, result: AtomicStepResult) -> AtomicStepResult:
        if result.post_pose is None or self.divergence_resync_m is None:
            return result
        measured = np.asarray(result.post_pose, dtype=float)
        gap = float(np.linalg.norm(self._target_pos - measured[:3]))
        ik_ok = bool(getattr(self.robot, "last_ik_ok", True))
        if gap <= self.divergence_resync_m and ik_ok:
            return result
        cause = "IK rejected the setpoint" if not ik_ok else "the arm did not follow"
        self._block_motion(f"divergence: measured pose {gap:.3f}m from the setpoint ({cause})")
