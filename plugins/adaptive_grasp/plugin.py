"""A bounded LinkerGrasp call within a harness-owned GRASP stage."""

from __future__ import annotations

import json
import math
import shutil
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from core.linker.hug_crop import hug_target_window
from core.linker.view_geometry import transform_matrix
from interpreters.real_atomic_controller import AtomicStepResult
from plugins.config import PluginsConfig

from .capture import GraspCapture, ground_target, verify_current_image

ROOT = Path(__file__).resolve().parents[2]
TOKEN = "ADAPTIVE_GRASP"


class AdaptiveGraspPlugin:
    """Offer configured O6 grasp planners, retaining task and verification in the harness."""

    def __init__(self, *, enabled=False, settings=None, client=None):
        self.enabled = enabled
        self.settings = settings or {}
        self.client = client
        self.capture_observation = None
        self.cancel_requested = lambda: False
        self._grounder = None
        self._attempts = {}
        self._invocations = {}
        # Measured TCP -> grasped-object point vector, in the TCP frame. The
        # grounder located a surface point on the fruit before the close; the
        # grasp is rigid, so this vector tracks the object during the carry.
        # Without it, carry guidance would use the TCP as if it were the object.
        self._fruit_offset_tcp = {}
        self.sides = tuple(self.settings.get("sides", ("right",)))

    def fruit_offset_tcp(self, side):
        """TCP-frame vector to the measured grasped-object point, or ``None``."""
        value = self._fruit_offset_tcp.get(side)
        return None if value is None else np.array(value, copy=True)

    def clear_fruit_offset(self, side=None):
        """Forget a measured fruit offset after release or before a new grasp.

        The offset is rigid only for the grasp that measured it. A later manual
        grasp (or a retried skill) must not inherit the previous object point.
        """
        if side is None:
            self._fruit_offset_tcp.clear()
        else:
            self._fruit_offset_tcp.pop(side, None)

    @classmethod
    def from_config(cls, cfg, hardware, mode="B", client=None):
        enabled = PluginsConfig.from_config(cfg).enabled("adaptive_grasp", default=False)
        if not enabled:
            return cls(client=client)
        from core.linker.grasp_execution import GraspExecutionSettings
        from core.linker.grasp_recovery import resolve_visual_grasp_config

        if hardware != "linker" or mode != "B":
            raise ValueError("adaptive_grasp requires hardware: linker and unified mode B")
        if resolve_visual_grasp_config(cfg, mode=mode) is None:
            raise ValueError("adaptive_grasp requires visual_grasp_recovery for post-close verification")
        if not (cfg.get("calibrated_depth") or {}).get("enabled"):
            raise ValueError("adaptive_grasp requires calibrated_depth for metric RGB-D planning")
        raw = cfg.get("adaptive_grasp")
        if not isinstance(raw, dict):
            raise ValueError("adaptive_grasp settings are required")
        unknown = set(raw) - {
            "repo_path", "python_executable", "planning_timeout_s", "checkpoint",
            "calibration_world_to_runtime_world", "max_target_shift_m", "max_attempts_per_stage",
            "execution", "sides", "device", "planning_threads",
        }
        if unknown:
            raise ValueError(f"Unknown adaptive_grasp settings: {sorted(unknown)}")
        settings = dict(raw)
        sides = raw.get("sides", ["right"])
        if (not isinstance(sides, (list, tuple)) or not sides
                or any(side not in ("left", "right") for side in sides)
                or len(set(sides)) != len(sides)):
            raise ValueError("adaptive_grasp.sides must contain left, right, or both without duplicates")
        active = (cfg.get("linker") or {}).get("active_sides", ("left", "right"))
        if not set(sides).issubset(active):
            raise ValueError("adaptive_grasp.sides must be enabled in linker.active_sides")
        settings["sides"] = list(sides)
        device = raw.get("device", "auto")
        if device not in {"auto", "cpu", "cuda"}:
            raise ValueError("adaptive_grasp.device must be auto, cpu or cuda")
        settings["device"] = device
        planning_threads = raw.get("planning_threads", 4)
        if type(planning_threads) is not int or not 1 <= planning_threads <= 8:
            raise ValueError("adaptive_grasp.planning_threads must be an integer from 1 to 8")
        settings["planning_threads"] = planning_threads
        repo = Path(raw.get("repo_path", "../LinkerGrasp")).expanduser()
        repo = (ROOT / repo).resolve() if not repo.is_absolute() else repo.resolve()
        if not (repo / "dexHandRetarget/planning/hand_grasp_plan.py").is_file():
            raise ValueError(f"LinkerGrasp repository not found: {repo}")
        settings["repo_path"] = str(repo)
        if "left" in sides and not (repo / "dexHandRetarget/pipelines/hug/left_grasp.py").is_file():
            raise ValueError("LinkerGrasp is missing the O6 left-hand planning pipeline")
        python = raw.get("python_executable")
        if not isinstance(python, str) or not python.strip():
            raise ValueError("adaptive_grasp.python_executable must name the LinkerGrasp environment Python")
        resolved = shutil.which(str(Path(python).expanduser()))
        if resolved is None:
            raise ValueError("adaptive_grasp.python_executable is not executable")
        settings["python_executable"] = resolved
        settings["calibration_world_to_runtime_world"] = transform_matrix(
            raw.get("calibration_world_to_runtime_world")
        ).tolist()
        for name, default, maximum in (
            ("planning_timeout_s", 180.0, 600.0), ("max_target_shift_m", 0.01, 0.03),
        ):
            value = raw.get(name, default)
            if type(value) not in (int, float) or not math.isfinite(value) or not 0 < value <= maximum:
                raise ValueError(f"adaptive_grasp.{name} must be positive and at most {maximum}")
            settings[name] = float(value)
        attempts = raw.get("max_attempts_per_stage", 2)
        if type(attempts) is not int or not 1 <= attempts <= 3:
            raise ValueError("adaptive_grasp.max_attempts_per_stage must be an integer from 1 to 3")
        settings["max_attempts_per_stage"] = attempts
        execution = raw.get("execution", {})
        if not isinstance(execution, dict):
            raise ValueError("adaptive_grasp.execution must be a mapping")
        try:
            GraspExecutionSettings(**execution)
        except TypeError as exc:
            raise ValueError(f"Invalid adaptive_grasp.execution: {exc}") from exc
        settings["execution"] = execution
        return cls(enabled=True, settings=settings, client=client)

    def bind_session(self, session):
        if self.enabled:
            # Grasp capture only needs the head stereo pair; waiting for the
            # wrist views can age the head pair out of its freshness window.
            self.capture_observation = (
                getattr(session, "get_grasp_observation", None) or session.get_observation
            )

    def bind_dagger(self, dagger):
        if self.enabled and getattr(dagger, "enabled", False):
            from core.runners.preemption import InterruptibleDecider

            self.cancel_requested = dagger.has_intent
            self._grounder = InterruptibleDecider(dagger, lambda **kw: ground_target(**kw))

    def _ground(self, capture, subgoal):
        arguments = {"client": self.client, "capture": capture, "subgoal": subgoal}
        result = ground_target(**arguments) if self._grounder is None else self._grounder.decide(arguments)
        if result is None:
            raise RuntimeError("Adaptive grasp grounding cancelled by operator input")
        return result

    _TRANSIENT_CAPTURE_MARKERS = (
        "Grasp capture is stale",
        "requires a current calibrated front stereo capture",
    )

    def _capture_front(self):
        """Take the front RGB-D capture, retrying one transient stream hiccup."""
        last = None
        for attempt in range(2):
            try:
                return GraspCapture.from_observation(
                    self.capture_observation(),
                    self.settings["calibration_world_to_runtime_world"],
                )
            except ValueError as exc:
                if attempt or not any(
                    marker in str(exc) for marker in self._TRANSIENT_CAPTURE_MARKERS
                ):
                    raise
                last = exc
                time.sleep(0.25)
        raise last

    def action_tokens(self, side):
        return (TOKEN,) if self.enabled and side in self.sides else ()

    def render_planner_prompt(self):
        if not self.enabled:
            return ""
        return (
            f"Callable skill: ADAPTIVE_GRASP (O6 hands: {', '.join(self.sides)}). It plans an object-specific "
            "palm pose and finger closure with LinkerGrasp, moves the open hand to a pregrasp above "
            "and to the side of the grasp, then to the grasp pose, and closes. "
            "Use motion=GRASP, describe the exact target and graspable part, and name this skill "
            "in the description when the object needs adaptive hand shaping. Keep LIFT, transport, "
            "RELEASE and RETREAT as subsequent stages. GRASP completion requires visible retention "
            "after a verification lift; a returned plan or closed hand alone is insufficient. "
            "Arrange the other arm clear of the grasp workspace before invoking this skill."
        )

    def _approach_budget(self):
        execution = self.settings.get("execution") or {}
        return {
            "mode": str(execution.get("approach_mode", "cartesian")),
            "height_m": float(execution.get("pregrasp_height_m", 0.10)),
            "side_m": float(execution.get("pregrasp_side_m", 0.10)),
            "fine_m": float(execution.get("max_translation_m", 0.15)),
            "fine_rad": float(execution.get("max_rotation_rad", 0.8)),
            "gross_m": float(execution.get("gross_max_translation_m", 0.50)),
            "gross_rad": float(execution.get("gross_max_rotation_rad", 3.0)),
        }

    def render_prompt(self):
        if not self.enabled:
            return ""
        budget = self._approach_budget()
        if budget["mode"] == "joint":
            approach = (
                "The skill follows LinkerGrasp's joint-space endpoint approach: it moves the "
                f"open hand to a pregrasp {budget['height_m'] * 100:.0f} cm above and "
                f"{budget['side_m'] * 100:.0f} cm to the side with the grasp orientation, then "
                "moves to the grasp pose and closes. The harness still runs the hand/table guard "
                "throughout the joint move. You do not need to pre-descend; use ordinary moves "
                "only if the target is outside reach or the route is not clear. If a call is "
                "refused, move closer in the reported direction before retrying; repeating the "
                "same pose wastes a planning attempt."
            )
        else:
            approach = (
                f"The skill first moves the open hand to a pregrasp {budget['height_m'] * 100:.0f} cm "
                f"above and {budget['side_m'] * 100:.0f} cm to the side with the grasp orientation "
                f"(gross approach up to {budget['gross_m'] * 100:.0f} cm / {budget['gross_rad']:.1f} rad), "
                f"then makes a fine approach within {budget['fine_m'] * 100:.0f} cm / "
                f"{budget['fine_rad']:.2f} rad and closes. You do not need to descend to the target "
                "yourself; use ordinary moves only if the target is outside the gross range or the "
                "route is not clear. If a call is refused for the path budget, move closer in the "
                "reported direction before retrying; repeating the same pose wastes a planning attempt."
            )
        return (
            f"ADAPTIVE_GRASP: call only on {', '.join(s.upper() for s in self.sides)} during a GRASP stage, "
            "with the hand confirmed OPEN, "
            "the named object clearly visible on a support, the peer clear and STILL, and a clear "
            "gross approach. LinkerGrasp chooses the grasp pose and fingers from calibrated RGB-D. "
            "It may move/rotate the acting wrist and close that hand; the peer stays STILL for the call. "
            "Use ordinary moves first if outside reach. Do not require CONTACT "
            "before invoking; the skill performs its own approach. Do not repeatedly call while "
            "holding an object. A successful return means CLOSED_UNVERIFIED. Remain in GRASP and "
            "follow visual grasp verification before DONE. A failure gives a reason; reassess or "
            "reopen/reposition within the retry budget. Do not bypass a failure with DONE or an "
            "unrelated target. " + approach
        )

    @staticmethod
    def _attempt_key(side, subgoal):
        """Stable per-stage budget key; None when this is not a usable GRASP stage."""
        if subgoal is None:
            return None
        if isinstance(subgoal, dict):
            motion = str(subgoal.get("motion", "")).upper()
            stage_id = str(subgoal.get("id", ""))
            target = str(subgoal.get("target", "")).strip()
            affordance = str(subgoal.get("affordance", "")).strip()
        else:
            motion = str(subgoal.motion).upper()
            stage_id = str(subgoal.id)
            target = str(subgoal.target).strip()
            affordance = str(subgoal.affordance).strip()
        if motion != "GRASP" or not target:
            return None
        return side, stage_id, target, affordance

    def render_status(self, side, subgoal):
        """Per-step budget note for the controller prompt; empty when not applicable."""
        if not self.enabled or side not in self.sides:
            return ""
        key = self._attempt_key(side, subgoal)
        if key is None:
            return ""
        maximum = int(self.settings.get("max_attempts_per_stage", 2))
        remaining = max(0, maximum - int(self._attempts.get(key, 0)))
        if remaining == 0:
            return (
                "ADAPTIVE_GRASP: no planning attempts remain for this stage. Do not call it "
                "again; hold still, correct the scene if possible, or wait for operator "
                "intervention."
            )
        return (
            f"ADAPTIVE_GRASP: {remaining} of {maximum} planning attempt(s) remain for this stage. "
            "A capture, grounding, or preflight frame/crop failure does not consume an attempt; "
            "a planning attempt does."
        )

    def execute(self, side, controller, subgoal, obs, run_dir, step_idx):
        from core.linker.grasp_execution import GraspExecutionSettings, execute_grasp_plan
        from .backend import LinkerGraspPlanner, PlanningPreflightError

        record = {"name": "linkergrasp", "status": "rejected", "side": side, "step": step_idx}
        # A new attempt measures its own fruit point; never reuse the previous grasp's.
        self.clear_fruit_offset(side)
        directory = None
        execution_started = False
        try:
            if self.cancel_requested():
                raise RuntimeError("Adaptive grasp cancelled by operator input")
            if TOKEN not in self.action_tokens(side):
                raise ValueError(f"ADAPTIVE_GRASP is enabled only for O6 sides {self.sides}")
            if subgoal is None or subgoal.motion.upper() != "GRASP" or not subgoal.target.strip():
                raise ValueError("ADAPTIVE_GRASP requires a GRASP stage with a named target")
            feedback = controller.robot.hand_feedback()
            if feedback.get("gripper_command_name") != "OPEN" or feedback.get("hand_action_status") != "completed":
                raise ValueError("ADAPTIVE_GRASP requires a completed OPEN hand command")
            if self.client is None or self.capture_observation is None:
                raise ValueError("Adaptive grasp requires a bound VLM client and capture session")
            key = self._attempt_key(side, subgoal)
            if key is None:
                raise ValueError("ADAPTIVE_GRASP requires a GRASP stage with a named target")
            planning_attempt = self._attempts.get(key, 0) + 1
            if planning_attempt > self.settings["max_attempts_per_stage"]:
                raise ValueError("Adaptive grasp stage retry budget exhausted")
            # The planning budget is consumed only when planning actually starts; a
            # stale capture or failed grounding must not burn the last attempt.
            invocation = self._invocations.get(key, 0) + 1
            self._invocations[key] = invocation
            record.update(stage=subgoal.to_prompt_dict(), attempt=invocation)
            directory = Path(run_dir) / "skills" / f"step_{int(step_idx):04d}_{side}_{invocation}"
            directory.mkdir(parents=True, exist_ok=False)
            record["artifacts"] = str(directory)
            before_pose = np.asarray(controller.robot.get_ee_pose(), dtype=float)
            capture = self._capture_front()
            capture.save(directory / "input")
            point, rect, grounding = self._ground(capture, subgoal)
            target = capture.target_point(point)
            record.update(grounding=grounding, target_world_m=target.tolist())
            # HUG's encoder accepts a square input and center-crops it internally.
            # When the grounded target falls outside the fixed centered square, feed
            # the planner an equivalent square window shifted to contain the whole
            # object (the camera frame is unchanged; only cx/cy move with the crop)
            # instead of rejecting a reachable target on framing alone.
            plan_source = directory / "input"
            plan_point, plan_rect = point, rect
            window = hug_target_window(
                capture.rgb.shape[1], capture.rgb.shape[0], point, rect
            )
            if window is not None:
                capture.cropped_square(*window).save(directory / "plan_input")
                plan_source = directory / "plan_input"
                plan_point = (point[0] - window[0], point[1] - window[1])
                plan_rect = (rect[0] - window[0], rect[1] - window[1], rect[2], rect[3])
                record["plan_crop"] = {
                    "left": window[0], "top": window[1], "edge": window[2],
                    "source_size": [int(capture.rgb.shape[1]), int(capture.rgb.shape[0])],
                }
            planner = LinkerGraspPlanner(
                repo_path=Path(self.settings["repo_path"]),
                python_executable=self.settings["python_executable"],
                timeout_s=self.settings["planning_timeout_s"],
                calib_dir=plan_source / "calibration", anchor_camera="head",
                hand_side=side,
                checkpoint=self.settings.get("checkpoint"),
                device=self.settings.get("device", "auto"),
                threads=self.settings.get("planning_threads", 4),
            )
            record.update(
                planning_device=self.settings.get("device", "auto"),
                planning_threads=self.settings.get("planning_threads", 4),
            )
            # Planning is the expensive, per-stage-bounded step. Consume the
            # attempt now, not when the invocation starts.
            self._attempts[key] = planning_attempt
            record["planning_attempt"] = planning_attempt
            record["status"] = "planning"
            try:
                plan = planner.plan(
                    plan_source, directory / "plan", plan_point, plan_rect,
                    cancel_event=SimpleNamespace(is_set=self.cancel_requested),
                )
            except PlanningPreflightError:
                # Cheap frame/crop/input rejection: no worker started, so
                # restore the planning budget.
                self._attempts[key] = planning_attempt - 1
                record.pop("planning_attempt", None)
                raise
            # Model inference may take seconds. Recheck the object on a fresh capture
            # while both arms still hold; never execute a stale plan after target motion.
            fresh = self._capture_front()
            fresh.save(directory / "recheck")
            new_point, new_rect, new_grounding = self._ground(fresh, subgoal)
            shift = float(np.linalg.norm(fresh.target_point(new_point) - target))
            record.update(recheck_grounding=new_grounding, target_shift_m=shift)
            if fresh.metadata["calibration_digest"] != capture.metadata["calibration_digest"]:
                raise ValueError("Camera calibration changed during grasp planning")
            if shift > self.settings["max_target_shift_m"]:
                raise ValueError("Target moved during grasp planning; discard this plan")
            if np.max(np.abs(np.asarray(new_rect[2:]) / rect[2:] - 1)) > 0.2:
                raise ValueError("Target extent changed during grasp planning; discard this plan")
            after_pose = np.asarray(controller.robot.get_ee_pose(), dtype=float)
            if (np.linalg.norm(after_pose[:3] - before_pose[:3]) > 0.003
                    or abs(np.dot(after_pose[3:], before_pose[3:])) < np.cos(0.02 / 2)):
                raise ValueError("Arm moved during grasp planning; reassess the approach")
            record["final_frame_check"] = verify_current_image(
                self.capture_observation(), fresh, new_rect,
            )
            if self.cancel_requested():
                raise RuntimeError("Adaptive grasp cancelled by operator input")
            execution_started = True
            result = execute_grasp_plan(
                controller, plan, capture.world_T_camera,
                GraspExecutionSettings(**self.settings["execution"]),
                cancel_requested=self.cancel_requested,
            )
            record.update(result.skill_record)
            if result.skill_closed and result.post_pose is not None:
                # The grounder's object surface point and the rigid grasp let the
                # carry guidance track the object, not just the TCP (the hand
                # mount offsets the fruit from the TCP by several centimetres).
                from scipy.spatial.transform import Rotation

                tcp = np.asarray(result.post_pose, dtype=float).reshape(-1)
                target = np.asarray(record.get("target_world_m"), dtype=float).reshape(-1)
                if (tcp.shape == (7,) and target.shape == (3,)
                        and np.isfinite(tcp).all() and np.isfinite(target).all()):
                    rotation = Rotation.from_quat(tcp[3:])
                    self._fruit_offset_tcp[side] = rotation.inv().apply(target - tcp[:3])
                    record["fruit_offset_tcp"] = self._fruit_offset_tcp[side].tolist()
            record["status"] = (
                "closed_unverified" if result.skill_closed and not result.motion_blocked else "failed"
            )
            result.skill_record = record
            return result
        except Exception as exc:
            record.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            if execution_started:
                # Guard refusals return a result. Raised driver faults must terminate
                # the episode rather than erase an uncertain physical close attempt.
                raise
            return AtomicStepResult(
                token=TOKEN, kind="gripper", motion_blocked=True,
                gripper_closed=getattr(controller, "gripper_closed", None),
                note=f"adaptive grasp failed: {exc}", skill_record=record,
            )
        finally:
            if directory is not None and directory.is_dir():
                (directory / "result.json").write_text(json.dumps(record, indent=2) + "\n")
