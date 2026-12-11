"""Bounded visual empty-grasp recovery for the unified Linker controller.

Visual labels are model observations, never tactile measurements. Generic UNKNOWN
does not authorize motion. Every selected action still runs through the normal guard.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Any

import numpy as np

from core.action_units import MOVE_ATOMS, ROTATE_ATOMS, TILT_ATOMS
from core.view_guidance import resolve_view_guidance
from plugins.recovery.plugin import RecoveryDecision

GRASP_OBSERVATIONS = ("UNKNOWN", "EMPTY", "CONTACT", "HELD")

# Directions a blocked-motion relief may use to change the configuration. Never
# MV_DOWN: lowering a possibly-held object outside its destination is the one
# adjustment the reach note forbids. RELEASE/DONE are refused earlier.
RELIEF_TOKENS = tuple(
    token for token in MOVE_ATOMS + ROTATE_ATOMS + TILT_ATOMS if token != "MV_DOWN"
)


def relief_previewed(note: str) -> bool:
    """True when the controller previewed a concrete adjustment for a blocked step.

    ``_limit_relief_note`` emits ``... relief preview (not executed): ...`` only after
    it verified that the adjustment makes the blocked step reachable. The
    no-adjustment messages say "found no ..." and must not authorize motion.
    """
    text = str(note or "")
    return "relief preview" in text and "not executed" in text


@dataclass(frozen=True)
class VisualGraspConfig:
    max_retries: int = 3
    approach_step_m: float = 0.01
    probe_lift_m: float = 0.01
    max_probe_steps: int = 3
    max_probe_lift_m: float = 0.03
    max_descent_m: float = 0.12


def resolve_visual_grasp_config(cfg: dict, *, mode: str) -> VisualGraspConfig | None:
    value = cfg.get("visual_grasp_recovery")
    if value is None:
        return None
    if not isinstance(value, dict) or type(value.get("enabled")) is not bool:
        raise ValueError("visual_grasp_recovery requires an explicit boolean enabled")
    if not value["enabled"]:
        return None
    if mode != "B" or resolve_view_guidance(cfg) is None:
        raise ValueError("visual_grasp_recovery requires Linker view guidance in unified mode B")
    if (cfg.get("plugins") or {}).get("gesture", False):
        raise ValueError("visual_grasp_recovery uses GRASP / RELEASE, not extra hand gestures")
    unknown = set(value) - {
        "enabled",
        "max_retries",
        "approach_step_m",
        "probe_lift_m",
        "max_descent_m",
        "max_probe_steps",
        "max_probe_lift_m",
    }
    if unknown:
        raise ValueError(f"unknown visual_grasp_recovery settings: {sorted(unknown)}")
    settings = VisualGraspConfig(**{k: v for k, v in value.items() if k != "enabled"})
    if type(settings.max_retries) is not int or not 1 <= settings.max_retries <= 10:
        raise ValueError("visual_grasp_recovery.max_retries must be an integer from 1 to 10")
    if type(settings.max_probe_steps) is not int or not 1 <= settings.max_probe_steps <= 5:
        raise ValueError("visual_grasp_recovery.max_probe_steps must be an integer from 1 to 5")
    for key in ("approach_step_m", "probe_lift_m", "max_descent_m", "max_probe_lift_m"):
        number = getattr(settings, key)
        if (
            isinstance(number, bool)
            or not isinstance(number, (int, float))
            or not isfinite(number)
            or number <= 0
        ):
            raise ValueError(f"visual_grasp_recovery.{key} must be finite and positive")
    if max(settings.approach_step_m, settings.probe_lift_m) > 0.02:
        raise ValueError("visual grasp approach and probe steps must be at most 20 mm")
    if settings.max_descent_m < settings.approach_step_m:
        raise ValueError("visual grasp descent budget must allow at least one approach step")
    if not settings.probe_lift_m <= settings.max_probe_lift_m <= 0.06:
        raise ValueError("visual grasp lift budget must allow one probe and be at most 60 mm")
    return settings


@dataclass
class GraspAction:
    token: str
    step_m: float | None = None
    note: str = ""
    reopen: bool = False
    verification_lift: bool = False


class VisualGraspRecovery:
    def __init__(self, settings: VisualGraspConfig):
        self.settings = settings
        self.retries = 0
        self.descent_commanded_m = 0.0
        self.grasp_index: int | None = None
        self.closed = False
        self.close_completed = False
        self.close_contact = False
        self.probed = False
        self.probe_steps = 0
        self.probe_lift_used_m = 0.0
        self.last_probe_progress = False
        self.verified = False
        self.ever_held = False
        self.check_state = "UNKNOWN"
        self.check_reason = ""
        self.retry_adjustment = "UNKNOWN"
        self.needs_correction = False
        self.last_close_z: float | None = None
        self.last_close_pose: np.ndarray | None = None
        self.retry_below_z: float | None = None
        self.reopening = False
        self.failure_reason = ""
        self.note = ""
        self.before_close: dict | None = None
        self.before_move: dict | None = None
        self.actual_delta_m: list | None = None
        self.actual_rotation_rad = 0.0
        self.target = "target object"
        # The last attempted move was stopped by the execution guard, so there is no
        # measured before/after motion. The independent check must not read that as a
        # failed retention check. A previewed relief lets one guard-approved
        # adjustment through while retention is otherwise unverified.
        self.last_move_blocked = False
        self.last_blocked_relief = False

    def evidence_request(self, side: str, step: int, motion: str) -> dict | None:
        if not self.closed:
            return None
        return {
            "side": side,
            "step": step,
            "motion": motion,
            "target": self.target,
            "before_close": self.before_close,
            "before_move": self.before_move,
            "actual_delta_m": self.actual_delta_m,
            "actual_rotation_rad": self.actual_rotation_rad,
            "last_move_blocked": self.last_move_blocked,
            "blocked_relief": self.last_blocked_relief,
            "previous_state": self.check_state,
            "previous_reason": self.check_reason,
            "probed": self.probed,
            "ever_held": self.ever_held,
            "probe_step_m": self.settings.probe_lift_m,
            "probe_steps": self.probe_steps,
            "max_probe_steps": self.settings.max_probe_steps,
            "probe_lift_used_m": self.probe_lift_used_m,
            "max_probe_lift_m": self.settings.max_probe_lift_m,
            "last_probe_progress": self.last_probe_progress,
            "probe_budget_exhausted": not self._probe_budget_available(),
        }

    def capture(self, token: str, result: Any, *, step: int, front, wrist, target: str) -> None:
        """Retain exactly the pre-action pixels already saved in this step's log."""

        def snapshot():
            return {
                "step": step,
                "front": np.array(front, copy=True) if front is not None else None,
                "wrist": np.array(wrist, copy=True) if wrist is not None else None,
            }

        if token == "GRASP" and self.closed:
            self.before_close = snapshot()
            self.before_move = None
            self.actual_delta_m = None
            self.actual_rotation_rad = 0.0
            self.target = target
            self.last_move_blocked = self.last_blocked_relief = False
        elif token == "RELEASE" and not self.closed:
            self.before_close = self.before_move = None
            self.actual_delta_m = None
            self.actual_rotation_rad = 0.0
            self.last_move_blocked = self.last_blocked_relief = False
        elif self.closed and result is not None:
            # An attempted move supersedes the preceding move even if it stalled.
            # Do not reuse an older successful lift to authorize another probe.
            if token.startswith("MV_") or token.startswith("RT_") or token.startswith("ROTATE_"):
                self.before_move = snapshot()
                self.actual_delta_m = None
                self.actual_rotation_rad = 0.0
                self.verified = False
                self.last_move_blocked = bool(getattr(result, "motion_blocked", False))
                self.last_blocked_relief = (
                    self.last_move_blocked
                    and relief_previewed(getattr(result, "note", ""))
                )
            before, after = getattr(result, "pre_pose", None), getattr(result, "post_pose", None)
            if before is not None and after is not None:
                before, after = np.asarray(before), np.asarray(after)
                if before.shape == (7,) and after.shape == (7,) and np.isfinite([before, after]).all():
                    delta = after[:3] - before[:3]
                    qnorm = np.linalg.norm(before[3:]) * np.linalg.norm(after[3:])
                    angle = (
                        2 * np.arccos(np.clip(abs(np.dot(before[3:], after[3:])) / qnorm, 0, 1))
                        if qnorm > 0
                        else 0
                    )
                    if np.linalg.norm(delta) > 0.002 or angle > 0.01:
                        self.before_move = snapshot()
                        self.actual_delta_m = delta.tolist()
                        self.actual_rotation_rad = float(angle)
                        self.verified = False  # the next scene must earn a new verification

    def context(self) -> str:
        """Compact state line; deterministic policy is enforced in :meth:`prepare`."""
        correction = ""
        if self.needs_correction and self.retry_below_z is not None:
            correction = (
                f" Retry correction: require measured TCP Z <= {self.retry_below_z:.4f} m, "
                "below the failed close, or a measured XY correction before reclose; reassess "
                "fresh images, never descend just because the earlier checker suggested LOWER."
            )
        return (
            f"VISUAL GRASP: retries {self.retries}/{self.settings.max_retries}; "
            f"probe {self.probe_steps}/{self.settings.max_probe_steps} "
            f"(lift {self.probe_lift_used_m * 1000:.1f}/{self.settings.max_probe_lift_m * 1000:g} mm); "
            f"approach step {self.settings.approach_step_m * 1000:g} mm, "
            f"descent {max(0, self.settings.max_descent_m - self.descent_commanded_m) * 1000:.1f} mm left; "
            f"close attempted={self.closed}, completed={self.close_completed}, "
            f"probe observed={self.probed}; previous check={self.check_state}. "
            "EMPTY -> reopen and return to GRASP. UNKNOWN without a probe -> keep STILL; do not "
            "carry, descend or release. PROBE_READY with budget -> one MV_UP@BOTH verification "
            "lift, then reobserve. A completed close or pseudo width proves nothing; a new scene "
            "must revalidate retention."
            + (f" Note: {self.note}" if self.note else "")
            + correction
        )

    def _probe_budget_available(self) -> bool:
        return (
            self.probe_steps < self.settings.max_probe_steps
            and self.probe_lift_used_m + self.settings.probe_lift_m <= self.settings.max_probe_lift_m + 1e-9
        )

    def prepare(
        self,
        token: str,
        observation: str,
        *,
        index: int,
        motion: str,
        hand_feedback: dict,
        retention_check: dict | None = None,
        reference_view: str | None = None,
    ) -> GraspAction:
        """Called only for a current, validated model decision, before execution."""
        grasp_stage = motion.upper() == "GRASP"
        if observation not in GRASP_OBSERVATIONS:
            return GraspAction("STILL", note="A valid visual grasp observation is required.")
        if self.failure_reason:
            return GraspAction("STILL", note=self.failure_reason)
        if not self.closed:
            self.check_state = "UNKNOWN"
            self.check_reason = "Hand open; no current retention check required."
        if grasp_stage and self.grasp_index is None:
            self.grasp_index = index
        if self.grasp_index is None:
            return GraspAction(token)
        open_confirmed = (
            hand_feedback.get("gripper_command_name") == "OPEN"
            and hand_feedback.get("hand_action_status") == "completed"
        )

        if self.closed:
            check = retention_check or {}
            self.check_state = check.get("state", "UNKNOWN")
            self.check_reason = check.get("reason", "")
            self.verified = False
            if self.check_state == "EMPTY":
                observation = "EMPTY"
                self.retry_adjustment = check.get("retry_adjustment", "UNKNOWN")
            elif self.check_state == "HELD" and self.close_completed and self.probed:
                observation = "HELD"
                self.verified = self.ever_held = True
            elif (
                self.check_state == "SUPPORTED" and self.ever_held and motion.upper() in ("PLACE", "RELEASE")
            ):
                observation = "HELD"
                self.verified = True
            elif self.probed or observation in ("HELD", "EMPTY"):
                # A policy's confident HELD cannot overrule absent/uncertain temporal evidence.
                observation = "UNKNOWN"

        if observation == "EMPTY" and self.closed:
            if not self.reopening:
                if self.retries >= self.settings.max_retries:
                    self.failure_reason = "visual_grasp_retry_budget_exceeded"
                    return GraspAction("STILL", note=self.failure_reason)
                self.retries += 1
                self.reopening = True
            self.note = "Independent check found an empty hand: reopen, return to GRASP and correct the miss before closing again."
            return GraspAction("RELEASE", note=self.note, reopen=True)
        if self.reopening:
            # A previously refused release needs current EMPTY evidence again.
            return GraspAction("STILL", note="Reopening awaits current visual EMPTY confirmation.")
        if self.closed and not self.verified and grasp_stage and not self.ever_held:
            if self.probe_steps and not self._probe_budget_available():
                self.failure_reason = "visual_grasp_probe_budget_exceeded"
                return GraspAction("STILL", note=self.failure_reason)
        if token == "DONE" and (grasp_stage or not self.verified):
            if not (self.closed and self.verified):
                return GraspAction(
                    "STILL", note="Grasp DONE requires a completed close and verified object motion."
                )
        if token == "GRASP":
            if (
                not grasp_stage
                or self.closed
                or not open_confirmed
                or self.needs_correction
                or observation != "CONTACT"
            ):
                return GraspAction(
                    "STILL", note="Before GRASP: open, approach grasp height, then report CONTACT."
                )
        if self.closed and not self.verified:
            first_probe = self.probe_steps == 0 and observation in ("CONTACT", "HELD")
            extra_probe = (
                self.probed
                and self.last_probe_progress
                and self.check_state == "PROBE_READY"
                and reference_view == "BOTH"
            )
            if (
                token == "MV_UP"
                and grasp_stage
                and not self.ever_held
                and self.close_completed
                and (
                    self.close_contact
                    or (
                        hand_feedback.get("gripper_command_name") == "CLOSED"
                        and hand_feedback.get("hand_action_status") == "completed"
                    )
                )
                and self._probe_budget_available()
                and (first_probe or extra_probe)
            ):
                return GraspAction(
                    token,
                    self.settings.probe_lift_m,
                    f"Verification lift {self.probe_steps + 1}/{self.settings.max_probe_steps}; reobserve before continuing.",
                    verification_lift=True,
                )
            if (
                token in RELIEF_TOKENS
                and self.last_move_blocked
                and self.last_blocked_relief
            ):
                # The guard stopped the last step and the controller previewed a
                # concrete adjustment that makes the same move reachable. Let that
                # one small adjustment through: it keeps the grasp, changes the
                # configuration, and every setpoint still passes the full guard.
                self.note = (
                    "Blocked-motion relief: keep the grasp, make one small "
                    "guard-approved adjustment, then reobserve before retrying. "
                    "Do not release, descend or carry on yet."
                )
                return GraspAction(token, note=self.note)
            if token != "STILL":
                return GraspAction(
                    "STILL",
                    note="Retention unverified: report EMPTY to retry or HELD after the verification lift.",
                )
        if token == "MV_DOWN" and grasp_stage and not self.closed:
            if not open_confirmed:
                return GraspAction(
                    "STILL", note="Approach descent requires a confirmed completed OPEN hand action."
                )
            step = self.settings.approach_step_m
            if self.descent_commanded_m + step > self.settings.max_descent_m + 1e-9:
                self.failure_reason = "visual_grasp_descent_budget_exceeded"
                return GraspAction("STILL", note=self.failure_reason)
            # Reserve actual dispatched commands, including blocked attempts; never refund on a rollback.
            self.descent_commanded_m += step
            return GraspAction(
                token, step, "Open-hand approach; reobserve height and clearance after this step."
            )
        if (
            grasp_stage
            and self.retries
            and open_confirmed
            and not self.closed
            and token in ("MV_FWD", "MV_BACK", "MV_LEFT", "MV_RIGHT")
        ):
            return GraspAction(
                token, self.settings.approach_step_m, "Small XY correction after an empty close."
            )
        return GraspAction(token)

    def after_step(self, action: GraspAction, result: Any, feedback: dict) -> RecoveryDecision | None:
        if action.note:
            self.note = action.note
        # Charge dispatched probes, including blocked/stalled attempts and manual lifts
        # before the first verified hold. A failed move must not renew its own budget.
        if action.token == "MV_UP" and self.closed and not self.ever_held:
            self.probe_steps += 1
            self.last_probe_progress = False
            commanded = action.step_m or self.settings.probe_lift_m
            intended = getattr(result, "intended_delta_m", None)
            if intended is not None and np.shape(intended) == (3,) and np.isfinite(intended).all():
                commanded = max(commanded, float(intended[2]))
            before, after = getattr(result, "pre_pose", None), getattr(result, "post_pose", None)
            if (
                before is not None
                and after is not None
                and np.shape(before) == np.shape(after) == (7,)
                and np.isfinite([before, after]).all()
            ):
                dz = float(after[2] - before[2])
                commanded = max(commanded, dz)
                self.last_probe_progress = not getattr(result, "motion_blocked", False) and dz > min(
                    0.002, self.settings.probe_lift_m * 0.2
                )
            self.probe_lift_used_m += commanded
        if result is None or getattr(result, "motion_blocked", False):
            return None
        token = action.token
        completed = feedback.get("hand_action_status") == "completed"
        command = feedback.get("gripper_command_name")
        if token == "GRASP":
            self.record_close_attempt(result, feedback)
        elif token == "RELEASE" and completed and command == "OPEN":
            self.closed = self.probed = self.verified = False
            self.ever_held = False
            self.close_completed = False
            if action.reopen:
                self.reopening = False
                self.needs_correction = True
                self.retry_below_z = (
                    self.last_close_z - self.settings.approach_step_m
                    if self.last_close_z is not None
                    else None
                )
                return RecoveryDecision(
                    event="visual_empty_grasp",
                    reason=self.note,
                    rollback_index=self.grasp_index,
                    block_done=True,
                    reset_history=True,
                    grasp_empty=True,
                    grasp_unverified=True,
                    prompt_note=self.note,
                )
            self.grasp_index = None
            self.needs_correction = self.reopening = False
            self.retry_below_z = None
        elif token.startswith("MV_"):
            before, after = getattr(result, "pre_pose", None), getattr(result, "post_pose", None)
            if before is not None and after is not None:
                before, after = np.asarray(before), np.asarray(after)
                if before.shape == (7,) and after.shape == (7,) and np.isfinite([before, after]).all():
                    dz = float(after[2] - before[2])
                    lower_corrected = (
                        token == "MV_DOWN"
                        and dz < -min(0.002, self.settings.approach_step_m * 0.2)
                        and not self.closed
                        and self.retry_below_z is not None
                        and after[2] <= self.retry_below_z + min(0.001, self.settings.approach_step_m * 0.1)
                    )
                    xy_corrected = (
                        self.last_close_pose is not None
                        and token in ("MV_FWD", "MV_BACK", "MV_LEFT", "MV_RIGHT")
                        and np.linalg.norm(after[:2] - before[:2]) > 0.002
                        and np.linalg.norm(after[:2] - self.last_close_pose[:2])
                        >= self.settings.approach_step_m * 0.8
                    )
                    if not self.closed and (lower_corrected or xy_corrected):
                        self.needs_correction = False
                    if token == "MV_UP" and dz > min(0.002, self.settings.probe_lift_m * 0.2) and self.closed:
                        self.probed = True
        return None

    def record_close_attempt(self, result: Any, feedback: dict) -> None:
        """Latch possible retention even when a skill's close was interrupted."""
        if not self.closed:
            self.probe_steps = 0
            self.probe_lift_used_m = 0.0
            self.last_probe_progress = False
        self.closed = True
        settled = (
            not getattr(result, "motion_blocked", False)
            and feedback.get("hand_action_status") == "completed"
            and feedback.get("gripper_command_name") == "CLOSED"
        )
        self.close_contact = (
            not settled
            and str(getattr(result, "skill_record", {}).get("close_settle", "")) == "unsettled"
        )
        self.close_completed = settled or self.close_contact
        self.probed = self.verified = self.ever_held = False
        pose = getattr(result, "post_pose", None)
        self.last_close_z = float(pose[2]) if pose is not None and np.isfinite(pose).all() else None
        self.last_close_pose = np.array(pose, copy=True) if pose is not None else None
        self.note = (
            "Close completed; retention requires one small verification lift and fresh visual evidence."
            if settled
            else (
                "Close stopped on contact; make one small verification lift and reobserve. "
                "An empty hand or a jam still reports EMPTY there."
                if self.close_contact
                else "Close was attempted but did not complete; hold still. Reopen only after fresh independent EMPTY evidence."
            )
        )

    def record(self, observation: str, action: GraspAction) -> dict:
        return {
            "observation": observation,
            "source": "policy_and_independent_temporal_visual_assessment",
            "note": action.note,
            "retries": self.retries,
            "descent_commanded_m": self.descent_commanded_m,
            "probe_completed": self.probed,
            "probe_steps": self.probe_steps,
            "probe_lift_used_m": self.probe_lift_used_m,
            "max_probe_steps": self.settings.max_probe_steps,
            "max_probe_lift_m": self.settings.max_probe_lift_m,
            "last_probe_progress": self.last_probe_progress,
            "verification_lift": action.verification_lift,
            "retention_verified": self.verified,
            "independent_check": self.check_state,
            "independent_reason": self.check_reason,
            "retry_adjustment": self.retry_adjustment,
            "needs_correction": self.needs_correction,
            "needs_lowering": self.needs_correction,  # compatibility with earlier rollout readers
            "step_override_m": action.step_m,
            "retry_below_z": self.retry_below_z,
            "failure_reason": self.failure_reason,
        }
