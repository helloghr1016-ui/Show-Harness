"""Dual-arm VLM closed-loop rollout runner (unified control, "Mode B").

The dual counterpart of :class:`core.runners.real.RealEpisodeRunner`. One
:class:`~plugins.subgoal.dual_plugin.DualSubgoalPlanner` call expands the task into TWO
concurrent subgoal tracks (one per arm), and each step ONE
:class:`~core.vlm.dual_roles.DualControllerAgent` call sees three images (front + both
wrists) and returns one atomic token PER ARM (``MV_*`` / ``GRASP`` / ``RELEASE`` /
``DONE`` / ``STILL``). Both tokens are executed **simultaneously** (one thread per
arm -- the arms are independent ROS nodes on separate CAN buses), so the arms move in
parallel instead of taking turns.

Control contract per arm is unchanged from the single-arm runner: ``DONE`` advances
that arm's track; ``DONE`` on an arm's final stage finishes that arm; BOTH arms
finished completes the task. ``STILL`` is the explicit no-op -- an arm waits for the
other (handover, a WAIT stage) or has finished its track. Waiting is expressed through
stage descriptions/completions the VLM reasons over, never through runner-side gates.

Recovery (measured-width grasp verification), move memory, per-stage step caps, and
logging all run PER ARM, reusing the same plugins as the single-arm path. Logging
reuses :class:`~core.record.episode_logger.EpisodeLogger` with the two wrist views side by
side in the wrist slot, so the on-disk layout and the analysis video stay familiar.
"""
from __future__ import annotations

import threading
import time
from contextlib import ExitStack
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import numpy as np
from scipy.spatial.transform import Rotation as R

import core.ui.console as console
from core.action_units import MOVE_ATOMS, ROTATE_ATOMS, TILT_ATOMS, STOP_ATOM, is_gesture_token
from core.runners.preemption import InterruptibleDecider
from core.record.episode_logger import EpisodeLogger, status_flags
from core.record.images import to_uint8_hwc
from core.record.motion import motion_record
from core.linker.grasp_recovery import GraspAction, VisualGraspConfig, VisualGraspRecovery
from core.vlm.depth_evidence import depth_action_rejection
from core.view_guidance import reference_rejection
from core.runners.real import EMPTY_GRASP_LABEL, descend_travel, video_fps
from core.v0_types import EpisodeResult, Subgoal, V0Config
from core.vlm.dual_roles import SIDES, STILL_TOKEN
from plugins.recovery.plugin import RecoveryDecision
from interpreters.real_atomic_controller import AtomicStepResult

DONE_TOKEN = "DONE"
GRASP_TOKEN = "GRASP"
RELEASE_TOKEN = "RELEASE"
ADAPTIVE_GRASP_TOKEN = "ADAPTIVE_GRASP"
NO_DIRECTION = "NONE"


@dataclass
class _ArmState:
    """Per-arm rollout bookkeeping (the single-arm runner's loop locals, per side)."""

    controller: Any
    recovery_plugin: Any
    subgoals: list[Subgoal] = field(default_factory=list)
    index: int = 0
    stage_start_step: int = 0
    recent_moves: list[str] = field(default_factory=list)
    current_direction: Optional[str] = None
    recovery_note: str = ""
    execution_note: str = ""
    blocked_condition: str = ""
    blocked_steps: int = 0
    reference_rejections: int = 0
    reference_note: str = ""
    view_hold_steps: int = 0
    finished: bool = False
    failed_reason: str = ""
    # True once a finished arm has been parked back at its BEGIN pose (see _retire_arm).
    homed: bool = False
    # Last MV_DOWN's (actually travelled, commanded) height in meters, or None when the
    # arm's last motion was not a descent. Fed to the proprioception tool, which reports
    # a descent that did not happen (see _note_descend).
    descend: Optional[tuple[float, float]] = None

    @property
    def subgoal(self) -> Optional[Subgoal]:
        if self.finished or self.index >= len(self.subgoals):
            return None
        return self.subgoals[self.index]

    @subgoal.setter
    def subgoal(self, value: Optional[Subgoal]) -> None:
        """Replace the current subgoal, or append one when the arm has none."""
        if value is None:
            if self.index < len(self.subgoals):
                del self.subgoals[self.index]
            return
        if self.index < len(self.subgoals):
            self.subgoals[self.index] = value
        else:
            self.subgoals.append(value)


class _DisabledController:
    """Observation placeholder only; never binds a hardware backend."""

    gripper_closed = None
    gripper_state_source = "hand_gesture"
    z_floor_m = None

    def __init__(self):
        self.robot = self

    def hand_feedback(self):
        return {"gripper_state_source": "hand_gesture", "gripper_command_name": "UNKNOWN",
                "hand_action_status": "disabled", "object_grasp_state": "unverified"}

    def step(self, *args, **kwargs):
        raise RuntimeError("Cannot command an inactive arm")


class DualEpisodeRunner:
    """Closed-loop unified dual-arm VLM rollout on the physical Piper rig."""

    def __init__(
        self,
        *,
        session: Any,
        controllers: dict[str, Any],
        planner: Any,
        controller_agent: Any,
        logger: EpisodeLogger,
        config: V0Config,
        task: str,
        max_steps: int,
        loop_period_s: float,
        debug: bool,
        recovery_tools: Optional[dict[str, Any]] = None,
        recent_moves_max: int = 3,
        viewer: Any = None,
        home_arm: Optional[Callable[[str], None]] = None,
        view_select_plugin: Any = None,
        affordance_plugin: Any = None,
        dagger_plugin: Any = None,
        gesture_plugin: Any = None,
        visual_grasp_config: VisualGraspConfig | None = None,
        adaptive_grasp_plugin: Any = None,
        active_sides: Optional[tuple[str, ...]] = None,
    ) -> None:
        self.session = session
        self.planner = planner
        self.agent = controller_agent
        self.logger = logger
        self.config = config
        self.task = str(task)
        self.active_sides = tuple(SIDES if active_sides is None else active_sides)
        if (not self.active_sides or len(set(self.active_sides)) != len(self.active_sides)
                or any(side not in SIDES or side not in controllers for side in self.active_sides)):
            raise ValueError("active_sides must name configured left/right controllers")
        if set(self.active_sides) != set(SIDES):
            disabled = ", ".join(s.upper() for s in SIDES if s not in self.active_sides)
            self.task += (
                f"\nHardware constraint: {disabled} is DISABLED and cannot be commanded or homed. "
                "Give every disabled arm an empty stage track and always choose STILL for it."
            )
        self.max_steps = int(max_steps)
        self.loop_period_s = float(loop_period_s)
        self.debug = bool(debug)
        self.recent_moves_max = max(1, int(recent_moves_max))
        self.viewer = viewer
        # Multi-view action selection: maps each arm's reported guiding view to the
        # motion frame its move executes in (WRIST -> wrist, FRONT -> base). None or
        # disabled -> no overrides; every move runs in the controller's configured frame.
        self.view_select_plugin = view_select_plugin
        # Affordance dots: grounds each arm's stage contact point on stage entry and
        # premarks it on the front image every consumer sees (controller, live view,
        # video); once an arm is wrist-guided it also tracks the point on that arm's
        # wrist frame per step. None/disabled -> the frames pass through untouched.
        self.affordance_plugin = affordance_plugin
        # Each arm's guiding view from the PREVIOUS step ("WRIST"/"FRONT"), used to
        # gate wrist-dot tracking (the report for step N is only known after step N's
        # decision, so the premark uses N-1's). Empty until the first decision.
        self._prev_views: dict[str, Optional[str]] = {}
        # DAGGER: real-time human keyboard override (plugins.dagger). Keys arrive on
        # the live view's stream thread; the runner consumes them at step
        # boundaries and preempts/drops in-flight VLM decisions (see
        # _decide_interruptible). None/disabled -> the loop is byte-identical.
        self.dagger_plugin = dagger_plugin
        # Hand-gesture words (plugins.gesture): a [close] gesture counts as a grasp for
        # stage bookkeeping, and every gesture is remembered in the move history.
        # None/disabled -> only GRASP is a grasp, exactly as before.
        self.gesture_plugin = gesture_plugin
        self.adaptive_grasp_plugin = adaptive_grasp_plugin
        self._skill_obs: dict[str, Any] | None = None
        self._skill_step_idx = 0
        self._grasp_tokens = {GRASP_TOKEN} | set(
            gesture_plugin.closing_tokens() if gesture_plugin is not None else ()
        )
        # The single in-flight preemptible decision (DAGGER only).
        self._decider: Optional[InterruptibleDecider] = None
        # Sends ONE arm back to its BEGIN pose (the caller owns the poses/hardware).
        # None -> a finished arm just holds where it stopped.
        self.home_arm = home_arm
        self._replans = 0
        recovery_tools = recovery_tools or {}
        self.arms: dict[str, _ArmState] = {
            side: _ArmState(
                controller=controllers[side] if side in self.active_sides else _DisabledController(),
                recovery_plugin=recovery_tools.get(side) if side in self.active_sides else None,
            )
            for side in SIDES
        }
        self.visual_grasp = {
            side: VisualGraspRecovery(visual_grasp_config) for side in self.active_sides
        } if visual_grasp_config is not None else {}
        if self.visual_grasp and (
            not getattr(self.agent, "visual_grasp_recovery", False)
            or any(getattr(a.controller, "gripper_state_source", None) != "hand_gesture"
                   for a in self.arms.values())
        ):
            raise ValueError("Visual grasp recovery requires Linker hand feedback and visual observation reporting")
        if getattr(adaptive_grasp_plugin, "enabled", False) and not self.visual_grasp:
            raise ValueError("Adaptive grasp requires visual grasp recovery")

    # -- main loop ---------------------------------------------------------
    def _validate_active_tracks(self, tracks: dict[str, Any]) -> None:
        invalid = [side for side in SIDES if side not in self.active_sides and tracks.get(side)]
        if invalid:
            raise RuntimeError(f"Planner assigned work to inactive arms: {', '.join(invalid)}")

    def run(self) -> EpisodeResult:
        success = False
        end_reason = "max_steps_exceeded"
        steps = 0
        raw_plan = ""
        self._replans = 0
        self._t0 = time.monotonic()
        self._last_vlm_ms: Optional[int] = None
        video_path: Any = self.logger.run_dir / "rollout_failure.mp4"

        try:
            # Start from a known, open-gripper state on BOTH arms. Inside the try so a
            # refused hand change (e.g. the FK hand guard declining to reshape) still
            # runs the finally that finalizes the logger/video.
            initial = self._execute({side: RELEASE_TOKEN for side in self.active_sides})
            blocked_initial = {
                side: result.note
                for side, result in initial.items()
                if self._motion_blocked(result)
            }
            if blocked_initial:
                end_reason = "initial_release_blocked"
                details = "; ".join(f"{side}: {note}" for side, note in blocked_initial.items())
                raise RuntimeError(f"Initial RELEASE blocked: {details}")
            obs = self.session.get_observation()
            agentview, wrist_left, wrist_right = self._images(obs)
            tracks, raw_plan = self.planner.plan(
                self.task, agentview, wrist_left=wrist_left, wrist_right=wrist_right,
                debug=self.debug,
            )
            self._validate_active_tracks(tracks)
            for side in SIDES:
                self.arms[side].subgoals = tracks.get(side, [])
                # An empty track is a valid plan: that arm has no work.
                self.arms[side].finished = not self.arms[side].subgoals
            self.logger.write_plan(
                {
                    "task": self.task,
                    "raw_plan": raw_plan,
                    "subgoals": {
                        side: [sg.to_prompt_dict() for sg in self.arms[side].subgoals]
                        for side in SIDES
                    },
                }
            )
            self._print_plan()

            for step_idx in range(self.max_steps):
                loop_started = time.monotonic()

                # A blocked motion or unverified hand grasp cannot be skipped at the cap.
                for side in SIDES:
                    self._apply_stage_cap(self.arms[side], step_idx)

                blocked_caps = {
                    side: arm.failed_reason
                    for side, arm in self.arms.items()
                    if arm.failed_reason in (
                        "motion_blocked_stage_cap_exceeded", "grasp_unverified_stage_cap_exceeded",
                        "view_guidance_stage_cap_exceeded",
                    )
                }
                if blocked_caps:
                    end_reason = "; ".join(f"{side}: {reason}" for side, reason in blocked_caps.items())
                    break

                # Both tracks done (a per-arm DONE last step, or a cap-finish above):
                # final visual check of the WHOLE task, then success / replan / fail.
                # (Not counted in `steps`: no robot motion happens on this iteration.)
                if all(arm.finished for arm in self.arms.values()):
                    outcome, reason = self._completion_outcome(step_idx)
                    if outcome == "success":
                        success = True
                        end_reason = "plan_complete"
                        break
                    if outcome == "failed":
                        end_reason = reason
                        break
                    continue  # replanned: fresh tracks, keep stepping

                # One arm done while the other still works: park it at BEGIN so it stops
                # blocking the workspace / occluding the front view. Done BEFORE the
                # observation, so the still-working arm's next decision sees a clear scene.
                for side in SIDES:
                    self._retire_arm(side)

                steps = step_idx + 1

                obs = self.session.get_observation()
                agentview, wrist_left, wrist_right = self._images(obs)
                agentview, wrist_left, wrist_right = self._premark_affordance(
                    agentview, wrist_left, wrist_right
                )
                self._show_live(
                    step_idx,
                    (agentview, wrist_left, wrist_right),
                    "deciding ...",
                    steps_done=step_idx,
                )

                # Recovery pre-decision (per arm): a measured-width intervention
                # overrides that arm's token for this step.
                overrides: dict[str, Optional[Any]] = {}
                for side in SIDES:
                    overrides[side] = self._recovery_before_decision(side, obs)
                    if overrides[side] is not None and self.affordance_plugin is not None:
                        # The grasp measurably failed, so the scene was likely
                        # disturbed: re-ground this arm's dot on the next observation.
                        self.affordance_plugin.clear(side)

                decision = None
                human: dict[str, tuple[str, str]] = {}
                tokens: dict[str, str] = {}
                for side in SIDES:
                    arm = self.arms[side]
                    if arm.finished:
                        tokens[side] = STILL_TOKEN
                    elif overrides[side] is not None and overrides[side].token:
                        tokens[side] = overrides[side].token
                # Sides whose token did NOT come from this step's decision (finished /
                # recovery override): the model's view report does not apply to them,
                # and a human DAGGER intent does not either (a measured-width recovery
                # keeps priority -- it corrects a physical fact, not a preference).
                overridden = set(tokens)
                if len(tokens) < len(SIDES):
                    decide_kwargs = dict(
                        task=self.task,
                        subgoals={
                            side: (
                                arm.subgoal.to_prompt_dict()
                                if arm.subgoal is not None
                                else None
                            )
                            for side, arm in self.arms.items()
                        },
                        gripper_states={
                            side: self._observed_gripper_state(side, obs)
                            for side in SIDES
                        },
                        recent_moves={
                            side: self._recent_moves_text(arm.recent_moves)
                            for side, arm in self.arms.items()
                        },
                        previous_directions={
                            side: arm.current_direction or NO_DIRECTION
                            for side, arm in self.arms.items()
                        },
                        recovery_contexts={
                            side: self._recovery_prompt(side)
                            for side in SIDES
                        },
                        proprios={side: self._proprio(side, obs) for side in SIDES},
                        agentview_image=agentview,
                        wrist_left_image=wrist_left,
                        wrist_right_image=wrist_right,
                        debug=self.debug,
                    )
                    if self.visual_grasp:
                        decide_kwargs["grasp_checks"] = {
                            side: check for side, tool in self.visual_grasp.items()
                            if self.arms[side].subgoal is not None
                            and (check := tool.evidence_request(side, step_idx, self.arms[side].subgoal.motion))
                        }
                    if "depth_scene" in obs:
                        decide_kwargs["depth_scene"] = obs["depth_scene"]
                    if getattr(self.dagger_plugin, "enabled", False):
                        # DAGGER: the VLM call is preemptible -- the moment human
                        # keys arrive it is abandoned (and its result later dropped);
                        # None means the human owns this step.
                        decision = self._decide_interruptible(decide_kwargs)
                    else:
                        decision = self.agent.decide(**decide_kwargs)
                    if decision is not None:
                        for side in SIDES:
                            tokens.setdefault(side, decision.tokens.get(side, STILL_TOKEN))
                        latency_s = (decision.payload or {}).get("latency_s")
                        if latency_s is not None:
                            self._last_vlm_ms = int(round(float(latency_s) * 1000.0))
                    else:
                        # Human step: consume the intents; an arm without one holds
                        # STILL (never execute a model token beside a human one --
                        # the joint decision it came from is stale by definition).
                        human = self.dagger_plugin.drain()
                        for side in SIDES:
                            if side in tokens:
                                continue
                            token, kind = human.get(side, (STILL_TOKEN, "still"))
                            if kind == "gripper":
                                # Teleop's flush-time contract: the toggle direction
                                # comes from the controller's ACTUAL state.
                                token = (
                                    RELEASE_TOKEN
                                    if self.arms[side].controller.gripper_closed
                                    else GRASP_TOKEN
                                )
                            tokens[side] = token

                every = int(getattr(self.config, "controller_prompt_log_every", 0) or 0)
                audited = getattr(self.agent, "view_guidance", None) is not None
                if not audited and decision is not None and every > 0 and step_idx % every == 0:
                    prompt_text = getattr(self.agent, "last_prompt", "")
                    if prompt_text:
                        self.logger.save_controller_prompt(
                            step_idx, prompt_text, media=getattr(self.agent, "last_media", None)
                        )

                # Multi-view action selection: each decided arm's move executes in the
                # frame of the view the model reported as its guide (WRIST -> wrist,
                # FRONT -> base). Tool off / no decision / no view -> no override, the
                # controller's configured frame applies (today's behavior).
                views: dict[str, Optional[str]] = {}
                frames: dict[str, Optional[str]] = {}
                if getattr(self.view_select_plugin, "enabled", False) and decision is not None:
                    for side in SIDES:
                        if side in overridden:
                            continue
                        views[side] = decision.views.get(side)
                        frames[side] = self.view_select_plugin.frame_for(views[side])
                # Remember this step's guiding views so the NEXT step's affordance
                # premark knows which arms are wrist-guided (see _premark_affordance).
                self._prev_views = dict(views)

                # Check the evidence contract again at the execution boundary. Reporting
                # a wrist view never changes the configured base frame.
                for side, arm in self.arms.items():
                    if audited and decision is not None and side not in overridden:
                        payload = decision.payload or {}
                        reason = (payload.get("view_rejections") or {}).get(side)
                        reason = reason or reference_rejection(
                            tokens[side], getattr(decision, "reference_views", {}).get(side),
                            self.agent.tokens_by_side[side],
                        )
                        if reason:
                            tokens[side] = STILL_TOKEN
                            arm.reference_note = reason
                            arm.reference_rejections += 1
                        elif tokens[side] != STILL_TOKEN or (
                            side in self.visual_grasp
                            and payload.get("grasp_checks", {}).get(side, {}).get("state") == "EMPTY"
                            and self.visual_grasp[side].closed
                        ):
                            arm.reference_note = ""
                            arm.reference_rejections = 0
                        elif arm.reference_note:
                            arm.reference_rejections += 1
                    elif side in human:
                        arm.reference_note = ""
                        arm.reference_rejections = 0

                # Execute BOTH arms simultaneously (Z floors enforced inside each
                # controller). STILL executes nothing: no re-command, the arm holds.
                grasp_actions: dict[str, GraspAction] = {}
                step_overrides: dict[str, float] = {}
                depth_rejections = {}
                skill_sides = {side for side in SIDES if tokens[side] == ADAPTIVE_GRASP_TOKEN}
                skill_waits = set(SIDES) - skill_sides if skill_sides else set()
                for side in skill_waits:
                    tokens[side] = STILL_TOKEN
                    overridden.add(side)
                for side, recovery_tool in self.visual_grasp.items():
                    arm = self.arms[side]
                    if decision is None or side in overridden or arm.reference_note or arm.subgoal is None:
                        continue
                    observation = (decision.payload or {}).get("grasp_observations", {}).get(side)
                    action = recovery_tool.prepare(
                        tokens[side], observation, index=arm.index, motion=arm.subgoal.motion,
                        hand_feedback=obs[side].get("hand_feedback") or {},
                        retention_check=(decision.payload or {}).get("grasp_checks", {}).get(side),
                        reference_view=getattr(decision, "reference_views", {}).get(side),
                    )
                    grasp_actions[side] = action
                    tokens[side] = action.token
                    if action.step_m is not None:
                        step_overrides[side] = action.step_m
                if "depth_scene" in obs and decision is not None:
                    for side, arm in self.arms.items():
                        if side in overridden or arm.subgoal is None:
                            continue
                        reason = depth_action_rejection(
                            tokens[side], arm.subgoal.motion,
                            (decision.payload or {}).get("depth_evidence"), side,
                            obs["depth_scene"].provider.config.close_height_tolerance_m,
                        )
                        if reason:
                            tokens[side] = STILL_TOKEN
                            grasp_actions[side] = GraspAction(STILL_TOKEN, note=reason)
                            step_overrides.pop(side, None)
                            depth_rejections[side] = reason
                if any(tool.failure_reason for tool in self.visual_grasp.values()):
                    tokens = {side: STILL_TOKEN for side in SIDES}
                    step_overrides.clear()
                    grasp_actions = {side: GraspAction(STILL_TOKEN, note=a.note)
                                     for side, a in grasp_actions.items()}
                self._skill_obs = obs
                self._skill_step_idx = step_idx
                results = self._execute(tokens, frames, step_overrides) if step_overrides else self._execute(tokens, frames)
                progress = {
                    side: self._motion_made_progress(results.get(side)) for side in SIDES
                }

                # Per-arm bookkeeping (mirrors the single-arm runner, per side).
                records: dict[str, dict[str, Any]] = {}
                stage_done: dict[str, bool] = {}
                recoveries: dict[str, Any] = {}
                for side in SIDES:
                    arm = self.arms[side]
                    token = tokens[side]
                    result = results.get(side)
                    done = bool(getattr(result, "done", False)) or token == DONE_TOKEN
                    if self._motion_blocked(result):
                        done = False
                    recovery = overrides[side]
                    post = self._recovery_after_step(side, token, result, obs, done)
                    if post is not None:
                        recovery = post
                    if side in self.visual_grasp:
                        feedback = getattr(getattr(arm.controller, "robot", None), "hand_feedback", None)
                        hand_feedback = feedback() if callable(feedback) else {}
                        # A completed open hand ends this grasp; the measured fruit
                        # offset must not leak into a later manual grasp.
                        clear_offset = getattr(
                            self.adaptive_grasp_plugin, "clear_fruit_offset", None
                        )
                        if (
                            token == RELEASE_TOKEN
                            and not self._motion_blocked(result)
                            and hand_feedback.get("gripper_command_name") == "OPEN"
                            and hand_feedback.get("hand_action_status") == "completed"
                            and callable(clear_offset)
                        ):
                            clear_offset(side)
                        recovery_token = token
                        if (token == ADAPTIVE_GRASP_TOKEN
                                and getattr(result, "skill_closed", False)):
                            recovery_token = GRASP_TOKEN
                            grasp_actions[side] = GraspAction(GRASP_TOKEN)
                            if self._motion_blocked(result):
                                self.visual_grasp[side].record_close_attempt(result, hand_feedback)
                        visual_recovery = self.visual_grasp[side].after_step(
                            grasp_actions.get(side, GraspAction(token)), result,
                            hand_feedback,
                        )
                        if visual_recovery is not None:
                            recovery = visual_recovery
                            arm.reference_note = ""
                            arm.reference_rejections = arm.view_hold_steps = 0
                            if self.affordance_plugin is not None:
                                self.affordance_plugin.clear(side)
                        self.visual_grasp[side].capture(
                            recovery_token, result, step=step_idx, front=agentview,
                            wrist=wrist_left if side == "left" else wrist_right,
                            target=arm.subgoal.target if arm.subgoal is not None else "target object",
                        )
                    if recovery is not None and recovery.release:
                        arm.controller.step(RELEASE_TOKEN)
                    if recovery is not None and recovery.block_done:
                        done = False
                    # A close that measurably holds expires any lingering recovery
                    # note BEFORE a fresh this-step note (if any) is applied below.
                    self._expire_grasp_note(arm, token, result)
                    if recovery is not None and recovery.prompt_note:
                        arm.recovery_note = recovery.prompt_note
                    self._note_blocked_reach(arm, result)
                    if arm.execution_note and not arm.finished:
                        # Waiting for a progressing peer is useful coordination. Human
                        # takeover is also outside the autonomous recovery budget.
                        if side in human or (
                            token == STILL_TOKEN and any(progress[s] for s in SIDES if s != side)
                        ):
                            arm.blocked_steps = 0
                        else:
                            arm.blocked_steps += 1
                        # A stale DONE cannot bypass an unresolved execution failure.
                        done = False
                    else:
                        arm.blocked_steps = 0
                    if (audited and decision is not None and side not in overridden
                            and token == STILL_TOKEN and arm.subgoal is not None
                            and arm.subgoal.motion.upper() != "WAIT"
                            and not any(progress[s] for s in SIDES if s != side)):
                        arm.view_hold_steps += 1
                    else:
                        arm.view_hold_steps = 0
                    self._note_descend(arm, token, result)
                    stage_done[side] = done
                    recoveries[side] = recovery
                    self._update_move_memory(arm, token, recovery, done, views.get(side), result)
                    records[side] = self._arm_record(side, token, result, obs, done, recovery)
                    records[side].update(motion_record(obs[side], result, arm.controller, frames.get(side)))
                    records[side]["src"] = "model" if decision is not None and side not in overridden else "override"
                    if side in skill_waits:
                        records[side]["src"] = "adaptive_grasp_wait"
                    if decision is not None:
                        payload = decision.payload or {}
                        records[side]["model_act"] = (payload.get("model_tokens") or decision.tokens).get(side)
                        if side not in overridden:
                            records[side]["reference_view"] = getattr(decision, "reference_views", {}).get(side)
                    if arm.view_hold_steps:
                        records[side]["view_hold_steps"] = arm.view_hold_steps
                    if side in depth_rejections:
                        records[side]["depth_rejection"] = depth_rejections[side]
                    if side in grasp_actions:
                        records[side]["visual_grasp"] = self.visual_grasp[side].record(
                            (decision.payload or {}).get("grasp_observations", {}).get(side),
                            grasp_actions[side],
                        )
                        if tokens[side] != decision.tokens.get(side):
                            records[side]["src"] = "visual_grasp_recovery"
                    if arm.reference_note:
                        records[side]["reference_rejection"] = arm.reference_note
                        records[side]["reference_rejections"] = arm.reference_rejections
                    if views.get(side):
                        records[side]["view"] = views[side]
                    if side in human and side not in overridden:
                        records[side]["src"] = "human"
                    if self.affordance_plugin is not None:
                        dot = self.affordance_plugin.point_of(side)
                        if dot:
                            records[side]["afford_dot"] = dot
                        wrist_dot = self.affordance_plugin.wrist_point_of(side)
                        if wrist_dot:
                            records[side]["afford_wrist"] = wrist_dot

                self._show_live(
                    step_idx,
                    (agentview, wrist_left, wrist_right),
                    "executed",
                    steps_done=step_idx + 1,
                    tokens=tokens,
                    records=records,
                    reason=(
                        decision.reasoning
                        if decision is not None
                        else (
                            "human override (DAGGER)"
                            if human
                            else "recovery override -- no VLM call this step"
                        )
                    ),
                )
                self._print_step(step_idx, tokens, decision, recoveries, records)
                self.logger.log_step(
                    step_idx=step_idx,
                    agentview=agentview,
                    wrist=[wrist_left, wrist_right],
                    record=self._record(step_idx, tokens, records, decision, obs),
                )

                if audited and decision is not None:
                    self.logger.save_controller_prompt(
                        step_idx, self.agent.last_prompt, media=self.agent.last_media
                    )
                    self.logger.log_debug_payload(step_idx, decision.payload)
                    for side, check in (decision.payload or {}).get("grasp_checks", {}).items():
                        self.logger.save_grasp_check(step_idx, side, check)
                grasp_failures = {side: tool.failure_reason for side, tool in self.visual_grasp.items()
                                  if tool.failure_reason}
                if grasp_failures:
                    end_reason = "; ".join(f"{side}: {reason}" for side, reason in grasp_failures.items())
                    break
                if any(max(a.reference_rejections, a.view_hold_steps) >= self._blocked_step_limit
                       for a in self.arms.values()):
                    # Distinguish a view-guidance hold from a depth capture that
                    # never delivered: the model was told to wait for depth.
                    depth_errors = getattr(obs.get("depth_scene"), "errors", {}) or {}
                    end_reason = (
                        "depth_capture_needs_intervention: "
                        + "; ".join(f"{view}: {reason}" for view, reason in depth_errors.items())
                        if depth_errors else "view_guidance_needs_intervention"
                    )
                    break

                stalled = {
                    side: arm for side, arm in self.arms.items()
                    if not arm.finished and arm.blocked_steps >= self._blocked_step_limit
                }
                if stalled:
                    for arm in stalled.values():
                        arm.failed_reason = "motion_blocked_needs_intervention"
                    end_reason = "; ".join(
                        f"{side}: {arm.failed_reason}" for side, arm in stalled.items()
                    )
                    print(
                        "[run-dual] blocked motion has no measured recovery; "
                        "operator intervention required"
                    )
                    break

                for side in SIDES:
                    self._advance_arm(side, stage_done[side], recoveries[side], step_idx)

                # All-finished handling happens at the TOP of the next iteration (the
                # final visual check needs a fresh, retreated observation anyway).

                elapsed = time.monotonic() - loop_started
                if self.loop_period_s > elapsed:
                    time.sleep(self.loop_period_s - elapsed)
            else:
                # Step budget exhausted. If the tracks DID finish on the very last
                # step, still run the final check (no budget for a replan) so a
                # genuinely complete episode is not reported as max_steps_exceeded.
                if all(arm.finished for arm in self.arms.values()):
                    outcome, reason = self._completion_outcome(
                        self.max_steps, allow_replan=False
                    )
                    if outcome == "success":
                        success = True
                        end_reason = "plan_complete"
                    else:
                        end_reason = reason
        except KeyboardInterrupt:
            end_reason = "interrupted"
            print(
                "\n[run-dual] Ctrl+C received -- stopping rollout and compiling the "
                "visualization video..."
            )
        except Exception as exc:
            if end_reason == "max_steps_exceeded":
                end_reason = f"error: {type(exc).__name__}: {exc}"
            raise
        finally:
            diagnostics = self._motion_diagnostics()
            video_path = self.logger.close(
                success=success, fps=video_fps(self.config.video_fps)
            )
            self.logger.write_summary(
                {
                    "success": success,
                    "steps": steps,
                    "max_steps": self.max_steps,
                    "unresolved_motion": {
                        side: {"reason": arm.execution_note, "blocked_steps": arm.blocked_steps,
                               "blocked_condition": arm.blocked_condition}
                        for side, arm in self.arms.items()
                        if arm.execution_note and not arm.finished
                    },
                    "end_reason": end_reason,
                    "video_path": str(video_path),
                    "run_dir": str(self.logger.run_dir),
                    "control_mode": "real_dual",
                    "active_sides": list(self.active_sides),
                    "task": self.task,
                    "z_floor_m": {
                        side: self.arms[side].controller.z_floor_m for side in SIDES
                    },
                    "raw_plan": raw_plan,
                    **diagnostics,
                    "subgoals": {
                        side: [sg.to_prompt_dict() for sg in self.arms[side].subgoals]
                        for side in SIDES
                    },
                    # Every affordance grounding of the episode (metadata.json is
                    # written before the run, so its copy is always empty).
                    **(
                        {"affordance": self.affordance_plugin.metadata()}
                        if getattr(self.affordance_plugin, "enabled", False)
                        else {}
                    ),
                }
            )

        return EpisodeResult(
            success=success,
            steps=steps,
            end_reason=end_reason,
            video_path=str(video_path),
            run_dir=str(self.logger.run_dir),
        )

    # -- execution -----------------------------------------------------------
    def _motion_diagnostics(self) -> dict[str, Any]:
        snapshot = getattr(getattr(self.session, "rig", None), "motion_diagnostics", None)
        if not callable(snapshot):
            return {}
        try:
            return {"motion_diagnostics": snapshot()}
        except Exception as exc:  # diagnostics must not hide the original driver fault
            return {"motion_diagnostics": {"error": f"{type(exc).__name__}: {exc}"}}

    def _execute(
        self, tokens: dict[str, str], frames: Optional[dict[str, Optional[str]]] = None,
        step_overrides: Optional[dict[str, float]] = None,
    ) -> dict[str, Any]:
        """Coordinate preflight and cancellation when the arms share a Linker rig."""
        tokens = {side: token for side, token in tokens.items() if side in self.active_sides}
        rig = getattr(self.session, "rig", None)
        batch = getattr(rig, "motion_batch", None)
        if not callable(batch):
            return self._execute_parallel(tokens, frames, step_overrides)
        with batch(), ExitStack() as stack:
            moving = [
                self.arms[side].controller
                for side, token in tokens.items()
                if token in MOVE_ATOMS + ROTATE_ATOMS + TILT_ATOMS + (STOP_ATOM,)
                and callable(getattr(self.arms[side].controller, "motion_preflight", None))
            ]
            if len(moving) > 1:
                barrier = threading.Barrier(len(moving))
                for controller in moving:
                    stack.enter_context(controller.motion_preflight(barrier))
            results = self._execute_parallel(tokens, frames, step_overrides)
            reason = rig.motion_block_reason
            if reason:
                # A peer may have completed before the cancellation. Refresh both
                # records only after joining, so neither is logged as a normal move.
                for side, arm in self.arms.items():
                    if side not in self.active_sides:
                        continue
                    result = results.get(side)
                    if result is None:
                        result = AtomicStepResult(token=tokens.get(side, STILL_TOKEN), kind="stop")
                    results[side] = arm.controller.mark_motion_blocked(result, str(reason))
            return results

    def _execute_parallel(
        self, tokens: dict[str, str], frames: Optional[dict[str, Optional[str]]] = None,
        step_overrides: Optional[dict[str, float]] = None,
    ) -> dict[str, Any]:
        """Run both arms' tokens SIMULTANEOUSLY (one thread per acting arm).

        STILL -> no controller call at all (the arm holds its setpoint). ``frames``
        carries the view-select per-arm motion-frame override (absent/None -> the
        controller's configured frame). Exceptions are joined-then-reraised so one
        arm's fault never silently strands the other mid-motion (same policy as
        :func:`core.piper.poses.go_begin_dual`).
        """
        tokens = {side: token for side, token in tokens.items() if side in self.active_sides}
        results: dict[str, Any] = {}
        errors: dict[str, BaseException] = {}
        frames = frames or {}
        step_overrides = step_overrides or {}
        skill_sides = [side for side, token in tokens.items() if token == ADAPTIVE_GRASP_TOKEN]
        if skill_sides:
            if len(skill_sides) != 1:
                return {
                    side: self._skill_rejected(side, "Only one adaptive grasp may run at a time")
                    for side in skill_sides
                }
            side = skill_sides[0]
            return {side: self._execute_adaptive_grasp(side)}

        def _step(side: str, token: str):
            kwargs = {"motion_frame": frames.get(side)}
            if side in step_overrides:
                kwargs["step_override_m"] = step_overrides[side]
            return self.arms[side].controller.step(token, **kwargs)

        def _run(side: str, token: str) -> None:
            try:
                results[side] = _step(side, token)
            except BaseException as exc:  # noqa: BLE001 - re-raised after join
                errors[side] = exc

        acting = {
            side: token
            for side, token in tokens.items()
            if token and token != STILL_TOKEN
        }
        if len(acting) == 1:
            side, token = next(iter(acting.items()))
            results[side] = _step(side, token)
            return results
        threads = [
            threading.Thread(target=_run, args=(side, token), name=f"arm-{side}")
            for side, token in acting.items()
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        if errors:
            side, exc = next(iter(errors.items()))
            raise RuntimeError(f"{side} arm step failed: {exc}") from exc
        return results

    def _skill_rejected(self, side: str, reason: str, *, blocked_condition: str = "") -> AtomicStepResult:
        result = AtomicStepResult(
            token=ADAPTIVE_GRASP_TOKEN,
            kind="skill",
            motion_blocked=True,
            gripper_closed=self.arms[side].controller.gripper_closed,
            note=reason,
            blocked_condition=blocked_condition,
        )
        result.skill_closed = False
        result.skill_record = {"skill": "adaptive_grasp", "status": "rejected", "reason": reason}
        return result

    def _execute_adaptive_grasp(self, side: str) -> AtomicStepResult:
        """Execute one bounded skill while the peer holds its existing setpoint."""
        plugin = self.adaptive_grasp_plugin
        arm = self.arms[side]
        if (not getattr(plugin, "enabled", False)
                or ADAPTIVE_GRASP_TOKEN not in plugin.action_tokens(side)):
            return self._skill_rejected(side, "Adaptive grasp is not enabled for this arm")
        if arm.subgoal is None or arm.subgoal.motion.upper() != GRASP_TOKEN:
            return self._skill_rejected(side, "Adaptive grasp requires an active GRASP stage")
        recovery = self.visual_grasp.get(side)
        if recovery is None or recovery.closed or recovery.reopening or recovery.failure_reason:
            return self._skill_rejected(side, "Adaptive grasp requires an open hand with active visual recovery")
        feedback = self._hand_feedback(side) or {}
        if (feedback.get("gripper_command_name") != "OPEN"
                or feedback.get("hand_action_status") != "completed"):
            return self._skill_rejected(
                side, "Adaptive grasp requires a confirmed completed OPEN hand action",
                blocked_condition="hand_open",
            )
        if self._skill_obs is None:
            return self._skill_rejected(side, "Adaptive grasp has no current observation")
        result = plugin.execute(
            side=side,
            controller=arm.controller,
            subgoal=arm.subgoal,
            obs=self._skill_obs,
            run_dir=self.logger.run_dir,
            step_idx=self._skill_step_idx,
        )
        # A completed close still needs a verification lift and fresh retention evidence.
        result.done = False
        feedback = self._hand_feedback(side) or {}
        # A close that stops on the fruit reports ``unsettled`` (settle_timeout),
        # which is contact, not a blocked motion; the visual check decides retention.
        contact_close = (
            str(getattr(result, "skill_record", {}).get("close_settle", "")) == "unsettled"
        )
        if not self._motion_blocked(result) and (
            not getattr(result, "skill_closed", False)
            or (
                not contact_close
                and (
                    feedback.get("gripper_command_name") != "CLOSED"
                    or feedback.get("hand_action_status") != "completed"
                )
            )
        ):
            result.motion_blocked = True
            result.note = "Adaptive grasp did not report a confirmed completed close"
        return result

    # -- DAGGER: preemptible VLM decisions -------------------------------------------
    def _decide_interruptible(self, decide_kwargs: dict[str, Any]) -> Optional[Any]:
        """One controller ``decide``, preempted by human DAGGER keys.

        Delegates to :class:`core.runners.preemption.InterruptibleDecider`; ``None`` means
        the human owns this step (the runner executes the human intent instead)."""
        if self._decider is None:
            self._decider = InterruptibleDecider(
                self.dagger_plugin, lambda **kw: self.agent.decide(**kw)
            )
        return self._decider.decide(decide_kwargs)

    # -- retire a finished arm -----------------------------------------------------
    def _retire_arm(self, side: str) -> None:
        """Return a just-finished arm to its BEGIN pose, clearing the shared workspace.

        An arm that reached the end of its track otherwise freezes wherever it stopped --
        typically right over the destination it just used -- where it blocks the other
        arm's approach and occludes the front view both arms reason from. Homing it
        parks it at the known start pose, out of the way.

        No-op when BOTH arms are done (the episode is ending; the caller homes both
        together) or when no ``home_arm`` callback was provided. The gripper is left as
        it is: a finished arm has already released, and force-opening one that (against
        expectation) still holds something would drop it mid-air.
        """
        arm = self.arms[side]
        if side not in self.active_sides or self.home_arm is None or not arm.finished or arm.homed:
            return
        if all(a.finished for a in self.arms.values()):
            return
        print(
            _c(_DIM, f"  {side.upper()} finished -- returning to BEGIN to clear the workspace")
        )
        try:
            self.home_arm(side)
        except Exception as exc:  # noqa: BLE001 - homing must not abort the other arm's run
            print(_c(_YELLOW, f"  {side.upper()} go-begin failed: {exc}"))
            return
        arm.homed = True
        # The joint move invalidates the controller's cached Cartesian setpoint. Re-sync
        # so that if a replan hands this arm new work, it resumes from where it actually
        # is instead of lunging back to the stale pre-homing setpoint.
        arm.controller.sync_from_robot()

    # -- completion: final visual check + bounded replan --------------------------
    def _completion_outcome(
        self, step_idx: int, allow_replan: bool = True
    ) -> tuple[str, str]:
        """Both tracks are finished: decide ``success`` / ``replanned`` / ``failed``.

        Per-stage DONE is judged while a gripper often occludes the drop point, so
        "plan complete" can hide a missed placement (seen on hardware: banana released
        at the plate rim, ended beside it). This re-judges the WHOLE task from a fresh
        observation; if incomplete and the ``v0.max_replans`` budget allows, the dual
        planner replans the REMAINING work from the live scene and stepping continues.
        Reasoning stays in the VLM -- the runner only routes the outcome.
        """
        failed = {
            side: arm.failed_reason
            for side, arm in self.arms.items()
            if arm.failed_reason
        }
        if failed:
            return "failed", "; ".join(f"{s}: {r}" for s, r in failed.items())
        obs = self.session.get_observation()
        agentview, wrist_left, wrist_right = self._images(obs)
        complete, reason = self.agent.verify_task(
            self.task, agentview, wrist_left, wrist_right, debug=self.debug
        )
        verdict = _c(_GREEN, "COMPLETE") if complete else _c(_YELLOW, "NOT complete")
        print(f"\n{_c(_DIM, '─── final check ' + '─' * 47)}")
        print(f"  {verdict}")
        for line in _wrap_reason(reason):
            print(f"  {_c(_DIM, '·')} {line}")
        if complete:
            return "success", ""
        if not allow_replan or self._replans >= self.config.max_replans:
            return "failed", f"final_check_failed: {reason}"
        self._replans += 1
        print(
            _c(
                _DIM,
                f"  replanning the remaining work from the live scene "
                f"(replan {self._replans}/{self.config.max_replans}) ...",
            )
        )
        try:
            tracks, raw_plan = self.planner.plan(
                self.task, agentview, wrist_left=wrist_left, wrist_right=wrist_right,
                debug=self.debug,
            )
            self._validate_active_tracks(tracks)
        except RuntimeError as exc:
            return "failed", f"final_check_failed: {reason} (replan failed: {exc})"
        for side in SIDES:
            arm = self.arms[side]
            arm.subgoals = tracks.get(side, [])
            arm.index = 0
            arm.stage_start_step = step_idx + 1
            arm.recent_moves.clear()
            arm.current_direction = None
            arm.recovery_note = ""
            arm.execution_note = ""
            arm.blocked_condition = ""
            arm.blocked_steps = 0
            arm.finished = not arm.subgoals
            arm.failed_reason = ""
            # Fresh work -> this arm can be retired again once it finishes the new track.
            arm.homed = False
        self.logger.write_plan(
            {
                "task": self.task,
                "replan": self._replans,
                "replan_reason": reason,
                "raw_plan": raw_plan,
                "subgoals": {
                    side: [sg.to_prompt_dict() for sg in self.arms[side].subgoals]
                    for side in SIDES
                },
            }
        )
        self._print_plan()
        return "replanned", ""

    # -- per-arm bookkeeping ---------------------------------------------------
    def _apply_stage_cap(self, arm: _ArmState, step_idx: int) -> None:
        if arm.finished or arm.subgoal is None:
            return
        if step_idx - arm.stage_start_step < self.config.max_subgoal_steps:
            return
        if arm.reference_note or arm.view_hold_steps:
            arm.failed_reason = "view_guidance_stage_cap_exceeded"
            return
        if arm.execution_note:
            # A blocked stage is unfinished; do not skip it or home an arm holding cloth.
            arm.failed_reason = "motion_blocked_stage_cap_exceeded"
            return
        if (
            getattr(arm.controller, "gripper_state_source", None) == "hand_gesture"
            and (self._is_grasp_stage(arm.subgoal) or any(
                self.arms[side] is arm and tool.grasp_index is not None and not tool.verified
                for side, tool in self.visual_grasp.items()
            ))
        ):
            arm.failed_reason = "grasp_unverified_stage_cap_exceeded"
            return
        arm.index += 1
        arm.stage_start_step = step_idx
        arm.current_direction = None
        arm.recent_moves.clear()
        if arm.index >= len(arm.subgoals):
            arm.finished = True
            arm.failed_reason = "subgoal_step_cap_exceeded"

    def _advance_arm(
        self, side: str, stage_done: bool, recovery: Any, step_idx: int
    ) -> None:
        arm = self.arms[side]
        if arm.finished:
            return
        if recovery is not None and getattr(recovery, "rollback_index", None) is not None:
            arm.index = int(recovery.rollback_index)
            arm.stage_start_step = step_idx + 1
            arm.current_direction = None
            arm.recent_moves.clear()
            if getattr(recovery, "grasp_empty", False):
                arm.recent_moves.insert(0, EMPTY_GRASP_LABEL)
            return
        if stage_done:
            arm.execution_note = ""
            arm.blocked_condition = ""
            arm.blocked_steps = 0
            if self._is_grasp_stage(arm.subgoal):
                arm.recovery_note = ""
            arm.index += 1
            arm.stage_start_step = step_idx + 1
            arm.current_direction = None
            arm.recent_moves.clear()
            if arm.index >= len(arm.subgoals):
                arm.finished = True

    def _update_move_memory(
        self,
        arm: _ArmState,
        token: str,
        recovery: Any,
        stage_done: bool,
        view: Optional[str] = None,
        result: Any = None,
    ) -> None:
        if self._motion_blocked(result):
            label = f"{token}@{view}" if view else token
            arm.recent_moves.insert(0, f"{label}(blocked)")
            del arm.recent_moves[self.recent_moves_max:]
            arm.current_direction = None
        elif token in MOVE_ATOMS and arm.execution_note:
            label = f"{token}@{view}" if view else token
            arm.recent_moves.insert(0, f"{label}(no measured progress)")
            del arm.recent_moves[self.recent_moves_max:]
            arm.current_direction = None
        elif recovery is not None and getattr(recovery, "reset_history", False):
            arm.current_direction = None
            arm.recent_moves.clear()
        elif token in MOVE_ATOMS:
            # Under view select the remembered move carries its guiding view
            # ("MV_FWD@WRIST"): the stateless per-step controller can only detect a
            # futile same-view pattern (kept pushing on a view whose goal is not
            # visible) from this line. current_direction stays the BARE token -- it
            # doubles as the degraded-output fallback and must remain a valid action.
            arm.recent_moves.insert(0, f"{token}@{view}" if view else token)
            del arm.recent_moves[self.recent_moves_max:]
            arm.current_direction = token
        elif token in ROTATE_ATOMS + TILT_ATOMS:
            arm.recent_moves.insert(0, token)
            del arm.recent_moves[self.recent_moves_max:]
            arm.current_direction = None
        elif token in (GRASP_TOKEN, ADAPTIVE_GRASP_TOKEN) or is_gesture_token(token):
            label = f"{token}(noop)" if self._hand_action_noop(arm, result) else token
            arm.recent_moves.insert(0, label)
            del arm.recent_moves[self.recent_moves_max:]
            arm.current_direction = None
        elif token in (RELEASE_TOKEN, DONE_TOKEN) or stage_done:
            arm.current_direction = None
        # STILL: no memory update -- waiting is not a move.

    # -- recovery ---------------------------------------------------------------

    @staticmethod
    def _hand_action_noop(arm: _ArmState, result: Any) -> bool:
        return (
            getattr(arm.controller, "gripper_state_source", None) == "hand_gesture"
            and getattr(result, "kind", None) == "gripper"
            and "(noop)" in str(getattr(result, "note", "") or "")
        )

    def _retry_unsettled_open(self, side: str, obs: dict[str, Any]) -> Optional[RecoveryDecision]:
        """Finish an already requested OPEN before spending another policy request.

        Restricted to the adaptive skill's pre-close GRASP phase. Never infer an
        empty hand from pseudo width, or reopen an unsettled close/contact.
        """
        arm = self.arms[side]
        tool = self.visual_grasp.get(side)
        plugin = self.adaptive_grasp_plugin
        if (arm.finished or not self._is_grasp_stage(arm.subgoal)
                or not getattr(plugin, "enabled", False)
                or ADAPTIVE_GRASP_TOKEN not in plugin.action_tokens(side)
                or tool is None or tool.closed or tool.reopening or tool.failure_reason
                or (arm.execution_note and arm.blocked_condition != "hand_open")
                or arm.controller.gripper_closed is not False):
            return None
        if getattr(self.dagger_plugin, "enabled", False) and self.dagger_plugin.has_intent():
            return None
        feedback = self._hand_feedback(side, obs) or {}
        primitive = getattr(getattr(arm.controller, "robot", None), "release_primitive", None)
        if (not primitive or feedback.get("hand_primitive") != primitive
                or feedback.get("hand_action_status") != "unsettled"):
            return None
        reason = "The previous OPEN did not settle; retry RELEASE and require completed OPEN feedback."
        if not arm.execution_note:
            self._note_blocked_reach(
                arm, self._skill_rejected(side, reason, blocked_condition="hand_open"),
            )
        return RecoveryDecision(
            event="retry_unsettled_open", reason=reason, token=RELEASE_TOKEN, block_done=True,
        )

    def _recovery_before_decision(self, side: str, obs: dict[str, Any]):
        arm = self.arms[side]
        retry = self._retry_unsettled_open(side, obs)
        if retry is not None:
            return retry
        if arm.recovery_plugin is None or arm.finished:
            return None
        return arm.recovery_plugin.before_decision(
            current_index=arm.index,
            subgoals=arm.subgoals,
            measured_width_m=self._measured_width(side, obs),
            gripper_closed=bool(arm.controller.gripper_closed),
        )

    def _recovery_after_step(
        self, side: str, token: str, result: Any, obs: dict[str, Any], stage_done: bool
    ):
        arm = self.arms[side]
        if arm.recovery_plugin is None or result is None:
            return None
        return arm.recovery_plugin.after_step(
            token=token,
            result=result,
            current_index=arm.index,
            subgoals=arm.subgoals,
            measured_width_m=self._measured_width(side, obs),
            subgoal_done=stage_done,
            gripper_closed=bool(result.gripper_closed),
        )

    def _recovery_prompt(self, side: str) -> str:
        arm = self.arms[side]
        recovery = (
            arm.recovery_plugin.render_prompt_context(arm.recovery_note)
            if arm.recovery_plugin is not None else ""
        )
        execution = (
            f"Execution feedback ({side.upper()}): {arm.execution_note}"
            if arm.execution_note else ""
        )
        if execution and not arm.finished:
            remaining = max(0, self._blocked_step_limit - arm.blocked_steps)
            execution += (
                f"\nUnresolved blocked motion for {arm.blocked_steps} decisions; "
                f"{remaining} recovery decisions remain before operator intervention. "
                "Repeated STILL without a changing obstacle does not resolve this constraint."
            )
        reference = (
            f"View guidance held this arm: {arm.reference_note}. Reassess using the front view; "
            "use STILL if a direction remains uncertain."
            if arm.reference_note else ""
        )
        visual = self.visual_grasp[side].context() if side in self.visual_grasp else ""
        # "Supported" is judgeable only as a visible rim relation: a small tray
        # hides the underside, and waiting for a support gap that cannot be seen
        # deadlocks PLACE while the fruit is already seated.
        placement = (
            "\nPLACE CRITERION: the container may hide the underside. When the fruit's "
            "visible outline is inside the rim and the fingertips are at the rim, DONE "
            "this stage and RELEASE; do not hold for a support gap that cannot be seen."
            if arm.subgoal is not None
            and str(arm.subgoal.motion).upper() == "PLACE"
            else ""
        )
        return "\n".join(
            part for part in (recovery, execution, reference, visual, placement) if part
        )

    @property
    def _blocked_step_limit(self) -> int:
        return max(1, int(getattr(self.config, "max_blocked_steps", 4)))

    # Execution feedback remains available even when optional prompt plugins are off.
    _REACH_NOTE = (
        "The execution guard stopped this step; it did not complete the stage. "
        "A target appearing in that direction in the images does not establish reachability. "
        "Do not repeat the blocked direction from the same pose. Use the rejecting side "
        "and reason above to distinguish your own constraint from a shared stop caused by "
        "the other arm. Reassess the route: a visually clear retreat opposite the blocked "
        "move or an adjustment along another axis is allowed, even if it temporarily moves "
        "away from the target. This recovery is exempt from the oscillation rule. "
        "Alternatives are not prevalidated; every chosen motion still goes through the guard. "
        "Keep a held object grasped and clear of obstacles; do not lower or release outside "
        "its destination to escape a block. If no safe adjustment is apparent, choose STILL "
        "for operator intervention, not indefinite waiting."
    )

    def _expire_grasp_note(self, arm: _ArmState, token: str, result: Any) -> None:
        """Drop a lingering recovery note once a GRASP measurably HOLDS.

        The note describes a PAST event, but it stays until the stage completes --
        observed on hardware (rollout 20-16-46): a step-18 "Empty close" note was
        still in the prompt at step 28, where it primed the model to call a real
        15 mm hold "closed empty" and RELEASE the object. A non-empty close (the
        controller verifies settled width against the empty band) makes any prior
        grasp/reach note stale; a fresh note from THIS step is applied after this.
        """
        if getattr(arm.controller, "gripper_state_source", None) == "hand_gesture":
            return  # a completed hand gesture does not verify object retention
        if (
            token in self._grasp_tokens
            and result is not None
            and bool(getattr(result, "gripper_closed", False))
            and not bool(getattr(result, "grasp_empty", False))
        ):
            arm.recovery_note = ""

    @staticmethod
    def _note_descend(arm: _ArmState, token: str, result: Any) -> None:
        """Record how much of a commanded MV_DOWN this arm actually travelled, for the
        NEXT prompt (the proprioception tool reports a descent that stalled against
        something). Same measurement as the single-arm runner, kept per arm."""
        arm.descend = descend_travel(token, result, arm.descend)

    def _note_blocked_reach(self, arm: _ArmState, result: Any) -> None:
        """Keep execution facts independent of optional grasp recovery and move memory."""
        if result is None:
            return
        note = str(getattr(result, "note", "") or "")
        if self._motion_blocked(result):
            if getattr(result, "blocked_condition", "") == "hand_open":
                # An unmet skill prerequisite cannot replace an unresolved IK/guard failure.
                if not arm.execution_note or arm.blocked_condition == "hand_open":
                    arm.blocked_condition = "hand_open"
                    arm.execution_note = (
                        f"{note} The skill did not move or close. Complete RELEASE in place "
                        "and confirm OPEN before retrying ADAPTIVE_GRASP. Arm motion does not "
                        "resolve this hand prerequisite."
                    )
                return
            arm.blocked_condition = "motion"
            token = str(getattr(result, "token", "move"))
            progress = self._motion_progress(result)
            measured = ""
            if progress is not None:
                requested, travelled = progress
                measured = (
                    f"; requested {requested * 1000:.1f} mm, measured {travelled * 1000:.1f} mm "
                    "along the requested direction"
                )
            rotation = self._rotation_progress(result)
            if rotation is not None:
                requested, travelled = rotation
                measured += (
                    f"; requested {np.degrees(requested):.2f} deg, measured {np.degrees(travelled):.2f} deg "
                    "along the requested world rotation axis"
                )
            if getattr(result, "token", "") == ADAPTIVE_GRASP_TOKEN:
                # A skill precondition/planning failure is not a reach problem;
                # the arm-motion advice would misdirect the controller.
                arm.execution_note = f"{token} blocked{measured}. {note}".strip()
            else:
                arm.execution_note = f"{token} blocked{measured}. {note} {self._REACH_NOTE}".strip()
        elif arm.blocked_condition == "hand_open":
            snapshot = getattr(getattr(arm.controller, "robot", None), "hand_feedback", None)
            feedback = snapshot() if callable(snapshot) else {}
            if (getattr(result, "token", "") == RELEASE_TOKEN
                    and not self._hand_action_noop(arm, result)
                    and feedback.get("gripper_command_name") == "OPEN"
                    and feedback.get("hand_action_status") == "completed"):
                arm.execution_note = ""
                arm.blocked_condition = ""
        elif self._motion_made_progress(result) or getattr(result, "skill_closed", False):
            arm.execution_note = ""
            arm.blocked_condition = ""

    @classmethod
    def _motion_made_progress(cls, result: Any) -> bool:
        """A reported successful command alone must not erase a blocked-motion episode."""
        if result is None or cls._motion_blocked(result):
            return False
        kind = getattr(result, "kind", "")
        if kind == "move":
            progress = cls._motion_progress(result)
            return progress is not None and progress[1] > 0.001
        if kind not in ("rotate", "realign"):
            return False
        rotation = cls._rotation_progress(result)
        if rotation is not None:
            return rotation[1] > 0.01
        try:
            before = np.asarray(result.pre_pose, dtype=float).reshape(-1)
            after = np.asarray(result.post_pose, dtype=float).reshape(-1)
        except (AttributeError, TypeError, ValueError):
            return False
        if before.size != 7 or after.size != 7 or not np.isfinite([before, after]).all():
            return False
        if kind == "realign" and np.linalg.norm(after[:3] - before[:3]) > 0.001:
            return True
        norms = np.linalg.norm(before[3:]) * np.linalg.norm(after[3:])
        if norms < 1e-12:
            return False
        cosine = np.clip(abs(float(before[3:] @ after[3:])) / norms, 0.0, 1.0)
        return bool(2.0 * np.arccos(cosine) > 0.01)

    @staticmethod
    def _rotation_progress(result: Any) -> Optional[tuple[float, float]]:
        """Requested angle and signed measured rotation about its world axis (radians)."""
        try:
            delta = np.asarray(result.intended_rotation_vector_rad, dtype=float)
            before = np.asarray(result.pre_pose, dtype=float)
            after = np.asarray(result.post_pose, dtype=float)
        except (AttributeError, TypeError, ValueError):
            return None
        if delta.shape != (3,) or before.shape != (7,) or after.shape != (7,):
            return None
        if not all(np.isfinite(value).all() for value in (delta, before, after)):
            return None
        requested = float(np.linalg.norm(delta))
        if requested <= 1e-12 or min(np.linalg.norm(before[3:]), np.linalg.norm(after[3:])) < 1e-12:
            return None
        measured = (R.from_quat(after[3:]) * R.from_quat(before[3:]).inv()).as_rotvec()
        return requested, float(measured @ (delta / requested))

    @staticmethod
    def _motion_blocked(result: Any) -> bool:
        note = str(getattr(result, "note", "") or "")
        return bool(getattr(result, "motion_blocked", False)) or any(
            marker in note for marker in ("reach clamp", "reach fallback")
        )

    @staticmethod
    def _motion_progress(result: Any) -> Optional[tuple[float, float]]:
        """Return requested distance and signed measured travel along that direction, in meters."""
        values = [getattr(result, key, None) for key in ("intended_delta_m", "pre_pose", "post_pose")]
        if any(value is None for value in values):
            return None
        delta, before, after = [np.asarray(value, dtype=float).reshape(-1)[:3] for value in values]
        if any(value.size != 3 or not np.all(np.isfinite(value)) for value in (delta, before, after)):
            return None
        requested = float(np.linalg.norm(delta))
        if requested <= 1e-12:
            return None
        return requested, float(np.dot(after - before, delta / requested))

    # -- observation helpers ------------------------------------------------------
    def _images(self, obs: dict[str, Any]):
        return (
            to_uint8_hwc(obs["agentview"]),
            to_uint8_hwc(obs["wrist_left"]),
            to_uint8_hwc(obs["wrist_right"]),
        )

    def _premark_affordance(self, agentview, wrist_left, wrist_right):
        """Affordance dots on ALL THREE images. Per arm: ground the front dot once on
        stage entry (the 'which part' anchor), then -- while that arm is wrist-guided
        (its PREVIOUS step's guiding view was WRIST) -- re-locate that part on THIS
        step's wrist frame and draw it there too. Every consumer (controller, live
        view, video) sees the annotated frames. Tool off/absent -> frames pass through.

        Wrist tracking keys on the view-select report, so it engages only when
        plugins.view_select is on (both are mode-B plugins); without it the tool stays
        front-only, exactly as before."""
        tool = self.affordance_plugin
        if tool is None or not getattr(tool, "enabled", False):
            return agentview, wrist_left, wrist_right
        wrists = {"left": wrist_left, "right": wrist_right}
        for side in SIDES:
            arm = self.arms[side]
            subgoal = arm.subgoal
            tool.ensure(
                slot=side,
                stage_key=_affordance_stage_key(arm),
                task=self.task,
                subgoal=subgoal.to_prompt_dict() if subgoal is not None else None,
                agentview=agentview,
                debug=self.debug,
            )
            tool.update_wrist(
                slot=side,
                wrist_image=wrists[side],
                active=self._prev_views.get(side) == "WRIST",
                task=self.task,
                debug=self.debug,
            )
        return (
            tool.annotate(agentview),
            tool.annotate_wrist("left", wrist_left),
            tool.annotate_wrist("right", wrist_right),
        )

    def _proprio(self, side: str, obs: dict[str, Any]) -> Optional[dict[str, Any]]:
        if side not in self.active_sides:
            return None
        ee_pose = np.asarray(obs[side].get("ee_pose", []), dtype=float).reshape(-1)
        arm = self.arms[side]
        proprio: dict[str, Any] = {
            "eef_pos": ee_pose[:3].tolist() if ee_pose.size >= 3 else [],
            "eef_quat": ee_pose[3:7].tolist() if ee_pose.size >= 7 else [],
        }
        feedback = self._hand_feedback(side, obs)
        if feedback is not None:
            proprio.update(feedback)
        else:
            proprio.update({
                "gripper_width": self._measured_width(side, obs),
                "gripper_command_name": "CLOSED" if arm.controller.gripper_closed else "OPEN",
            })
        if arm.descend is not None:
            proprio["descend_moved_m"], proprio["descend_commanded_m"] = arm.descend
        return proprio

    @staticmethod
    def _measured_width(side: str, obs: dict[str, Any]) -> float:
        return float(obs[side].get("gripper_width", 0.0))

    def _observed_gripper_state(self, side: str, obs: dict[str, Any]) -> str:
        """Real jaw width for grippers; completed hand commands for dexterous hands."""
        feedback = self._hand_feedback(side, obs)
        if feedback is not None:
            return str(feedback.get("gripper_command_name", "UNKNOWN"))
        thr = float(
            getattr(self.arms[side].controller, "gripper_close_threshold_m", 0.07)
        )
        return "CLOSED" if self._measured_width(side, obs) < thr else "OPEN"

    def _hand_feedback(
        self, side: str, obs: Optional[dict[str, Any]] = None
    ) -> Optional[dict[str, Any]]:
        """Use the observation for decisions, and a fresh command snapshot after actions."""
        controller = self.arms[side].controller
        if side not in self.active_sides:
            return controller.hand_feedback()
        if obs is not None:
            feedback = obs[side].get("hand_feedback")
        else:
            snapshot = getattr(getattr(controller, "robot", None), "hand_feedback", None)
            feedback = snapshot() if callable(snapshot) else None
        if isinstance(feedback, dict) and feedback.get("gripper_state_source") == "hand_gesture":
            return dict(feedback)
        if getattr(controller, "gripper_state_source", None) == "hand_gesture":
            # Missing command feedback must not silently fall back to pseudo width.
            return {
                "gripper_state_source": "hand_gesture",
                "gripper_command_name": "UNKNOWN",
                "hand_primitive": None,
                "hand_action_status": "unknown",
                "object_grasp_state": "unverified",
            }
        return None

    @staticmethod
    def _hand_status_label(feedback: dict[str, Any]) -> str:
        status = str(feedback.get("hand_action_status", "unknown"))
        if status == "disabled":
            return "DISABLED"
        command = feedback.get("gripper_command_name")
        if status == "completed" and command in ("CLOSED", "OPEN"):
            return "GRASP DONE" if command == "CLOSED" else "RELEASE DONE"
        return status.upper()

    @staticmethod
    def _recent_moves_text(recent_moves: list[str]) -> str:
        return ", ".join(recent_moves) if recent_moves else "none"

    def _is_grasp_stage(self, subgoal: Optional[Subgoal]) -> bool:
        return str(getattr(subgoal, "motion", "") or "").upper() in self._grasp_tokens

    def _viewer_arm(
        self, side: str, token: Optional[str] = None, rec: Optional[dict[str, Any]] = None
    ) -> dict[str, Any]:
        """The live window's per-arm status payload (STAGE label, token, grip, flags)."""
        arm = self.arms[side]
        if side not in self.active_sides:
            stage = "DISABLED"
        elif arm.subgoal is None:
            stage = "FINISHED"
        else:
            stage = f"STAGE {arm.index + 1}/{len(arm.subgoals)} · {arm.subgoal.motion}"
        payload: dict[str, Any] = {
            "stage": stage,
            "grip": "CLOSED" if arm.controller.gripper_closed else "OPEN",
        }
        feedback = (rec or {}).get("hand_feedback") or self._hand_feedback(side)
        if feedback is not None:
            payload["grip"] = self._hand_status_label(feedback)
        if token is not None:
            payload["token"] = token
        if rec is not None:
            payload["flags"] = status_flags(rec)
        return payload

    def _telemetry_text(self, steps_done: int) -> str:
        elapsed = time.monotonic() - self._t0
        parts = [f"total {int(elapsed // 60):02d}:{int(elapsed % 60):02d}"]
        if steps_done > 0:
            parts.append(f"avg {elapsed / steps_done:.1f} s/step")
        if self._last_vlm_ms is not None:
            parts.append(f"VLM {self._last_vlm_ms} ms")
        return "  ·  ".join(parts)

    def _show_live(
        self,
        step_idx: int,
        images: tuple[np.ndarray, np.ndarray, np.ndarray],
        phase: str,
        steps_done: int,
        tokens: Optional[dict[str, str]] = None,
        records: Optional[dict[str, dict[str, Any]]] = None,
        reason: str = "",
    ) -> None:
        if self.viewer is None:
            return
        agentview, wrist_left, wrist_right = images
        self.viewer.show_dual(
            step=step_idx,
            agentview=agentview,
            wrist_left=wrist_left,
            wrist_right=wrist_right,
            task=self.task,
            phase=phase,
            telemetry=self._telemetry_text(steps_done),
            arms={
                side: self._viewer_arm(
                    side,
                    tokens.get(side) if tokens else None,
                    records.get(side) if records else None,
                )
                for side in SIDES
            },
            reason=reason,
        )

    def _print_plan(self) -> None:
        """Both arms' stage tracks, side by side (also printed on a replan)."""
        print(f"\n{_c(_DIM, '  plan')}")
        for side in SIDES:
            arm = self.arms[side]
            head = _c(_SIDE_COLOR[side], f"  {side.upper():<5}")
            if side not in self.active_sides:
                print(f"{head} {_c(_DIM, '(disabled; no hardware commands)')}")
                continue
            if not arm.subgoals:
                print(f"{head} {_c(_DIM, '(no work for this arm)')}")
                continue
            n = len(arm.subgoals)
            print(f"{head} {_c(_DIM, f'{n} stage' + ('s' if n != 1 else ''))}")
            for i, sg in enumerate(arm.subgoals):
                print(
                    f"        STAGE {i + 1}  {sg.motion:<8} "
                    f"{_c(_DIM, _short(sg.completion, 68))}"
                )
        print()

    def _print_step(
        self,
        step_idx: int,
        tokens: dict[str, str],
        decision: Any,
        recoveries: dict[str, Any],
        records: dict[str, dict[str, Any]],
    ) -> None:
        """One readable block per step: a rule, one line per arm, then the reasoning.

        Deliberately NOT a coordinate dump -- the operator watches the arms and the
        camera window; what the terminal is for is WHY the model did what it did, and
        whether anything blocked it. Per-token controller chatter is silenced in this
        mode (see run_real_dual), so this is the whole per-step story.
        """
        print(_c(_DIM, f"\n─── step {step_idx:03d} " + "─" * 52))
        for side in SIDES:
            arm = self.arms[side]
            rec = records[side]
            stage = (
                f"STAGE {arm.index + 1}/{len(arm.subgoals)} {rec['stage']}"
                if arm.subgoal is not None
                else "done"
            )
            if side not in self.active_sides:
                stage = "disabled"
            token = tokens[side]
            tag = _c(_SIDE_COLOR[side], f"  {side[0].upper()}")
            act = token if token == STILL_TOKEN else _c(_BOLD, token)
            flags = []
            if rec.get("done"):
                flags.append(_c(_GREEN, "stage done"))
            if rec.get("grasp_fail"):
                flags.append(_c(_RED, "empty close -> reopened"))
            if rec.get("depth_rejection"):
                flags.append(_c(_YELLOW, "blocked: depth evidence"))
            grasp = rec.get("visual_grasp")
            if grasp:
                flags.append(_c(_DIM, f"grasp check: {grasp['independent_check']}"))
                if grasp.get("verification_lift"):
                    flags.append(_c(_DIM, f"probe {grasp['probe_steps']}/{grasp['max_probe_steps']}"))
            blocked = rec.get("blocked")
            if blocked == "z_floor":
                flags.append(_c(_YELLOW, "blocked: z-floor"))
            elif blocked == "reach":
                flags.append(_c(_YELLOW, "blocked: reach limit"))
            elif blocked == "motion":
                skill = rec.get("skill") if isinstance(rec.get("skill"), dict) else {}
                if rec.get("blocked_condition") == "hand_open":
                    label = "hand not confirmed open"
                elif skill.get("status") == "failed":
                    label = "skill failed"
                elif skill.get("status") == "rejected":
                    label = "skill rejected"
                else:
                    label = "motion cancelled"
                flags.append(_c(_YELLOW, f"blocked: {label}"))
            event = getattr(recoveries.get(side), "event", None)
            if event:
                flags.append(_c(_YELLOW, f"recovery: {event}"))
            # DAGGER: this arm's token came from the operator, not the model.
            if rec.get("src") == "human":
                flags.append(_c(_YELLOW, "human"))
            # View-select: which view guided this arm's move (and so its motion frame).
            view = rec.get("view")
            if view and token in MOVE_ATOMS:
                flags.append(_c(_DIM, f"{str(view).lower()} guided"))
            suffix = ("   " + " · ".join(flags)) if flags else ""
            feedback = rec.get("hand_feedback")
            grip_text = (
                "hand " + self._hand_status_label(feedback)
                if feedback is not None else "grip " + rec["grip"]
            )
            print(f"{tag}  {stage:<20} {act:<20} {_c(_DIM, grip_text)}{suffix}")
            if rec.get("blocked_reason"):
                for line in _wrap_reason(rec["blocked_reason"]):
                    print(f"  {_c(_YELLOW, '·')} {side}: {line}")
            if grasp and rec.get("src") == "visual_grasp_recovery":
                for line in _wrap_reason(grasp.get("independent_reason") or grasp.get("note", "")):
                    print(f"  {_c(_DIM, '·')} {side} grasp guard: {line}")
        if decision is None:
            if any(records[s].get("src") == "human" for s in SIDES):
                print(_c(_DIM, "  · human override (DAGGER) -- VLM decision skipped or dropped"))
            else:
                print(_c(_DIM, "  · recovery override -- no VLM call this step"))
            return
        depth_error = ((decision.payload or {}).get("depth_evidence") or {}).get("error")
        timings = (decision.payload or {}).get("timings")
        if timings:
            parts = [f"{name}={phase['elapsed_s']:.1f}s" for name, phase in timings.items()]
            retries = sum(phase.get("retries", 0) for phase in timings.values())
            backoff = sum(phase.get("backoff_s", 0.0) for phase in timings.values())
            parts.append(f"HTTP retries={retries}, backoff={backoff:.1f}s")
            stale_wait = (decision.payload or {}).get("preemption_wait_s", 0.0)
            if stale_wait:
                parts.append(f"discarded request wait={stale_wait:.1f}s")
            print(_c(_DIM, "  · timing: " + ", ".join(parts)))
        if depth_error:
            for line in _wrap_reason(depth_error):
                print(f"  {_c(_YELLOW, '·')} depth: {line}")
        for line in _wrap_reason(decision.reasoning):
            print(f"  {_c(_DIM, '·')} {line}")

    # -- logging -------------------------------------------------------------------
    def _arm_record(
        self,
        side: str,
        token: str,
        result: Any,
        obs: dict[str, Any],
        stage_done: bool,
        recovery: Any,
    ) -> dict[str, Any]:
        arm = self.arms[side]
        if side not in self.active_sides:
            return {
                "sg": 0, "n_sg": 0, "stage": "DISABLED", "sid": "-", "act": STILL_TOKEN,
                "eef": [], "w": 0.0, "grip": "UNKNOWN", "enabled": False,
                "hand_feedback": self._hand_feedback(side),
            }
        if result is not None and getattr(result, "post_pose", None) is not None:
            eef = np.asarray(result.post_pose, dtype=float).reshape(-1)[:3]
        else:
            eef = np.asarray(obs[side].get("ee_pose", []), dtype=float).reshape(-1)[:3]
        record: dict[str, Any] = {
            "sg": int(arm.index),
            "n_sg": len(arm.subgoals),
            "stage": arm.subgoal.motion if arm.subgoal is not None else "FINISHED",
            "sid": arm.subgoal.id if arm.subgoal is not None else "-",
            "act": token,
            "eef": [round(float(x), 3) for x in eef],
            "w": round(self._measured_width(side, obs), 5),
            "grip": "CLOSED" if arm.controller.gripper_closed else "OPEN",
        }
        # An action can change the hand after obs was captured; never label the old
        # observation as this step's completed grasp. Keep pseudo width as telemetry.
        feedback = self._hand_feedback(side, obs if result is None else None)
        if feedback is not None:
            record["hand_feedback"] = feedback
            record["grip"] = feedback["gripper_command_name"]
            record["w_kind"] = "pseudo_before_action"
            if self._hand_action_noop(arm, result):
                record["hand_action_noop"] = True
        note = getattr(result, "note", None) if result is not None else None
        if getattr(result, "skill_record", None):
            record["skill"] = result.skill_record
        rotation = self._rotation_progress(result)
        if rotation is not None:
            requested, travelled = rotation
            record["requested_rotation_deg"] = float(np.degrees(requested))
            record["travelled_rotation_deg"] = float(np.degrees(travelled))
            record["rotation_axis_world"] = (
                np.asarray(result.intended_rotation_vector_rad) / requested
            ).tolist()
        if arm.execution_note and not arm.finished:
            record["unresolved_motion"] = arm.execution_note
            record["blocked_condition"] = arm.blocked_condition
            record["blocked_steps"] = arm.blocked_steps
        if bool(getattr(result, "motion_blocked", False)):
            record["blocked"] = "motion"
            record["motion_blocked"] = True
            record["blocked_reason"] = str(note or "motion cancelled")
            progress = self._motion_progress(result)
            if progress is not None:
                record["requested_m"], record["travelled_m"] = progress
        elif note and "z-floor" in note:
            record["blocked"] = "z_floor"
        elif note and ("reach clamp" in note or "reach fallback" in note):
            record["blocked"] = "reach"
        if bool(getattr(result, "grasp_empty", False)) or bool(
            getattr(recovery, "grasp_empty", False)
        ):
            record["grasp_fail"] = note or True
        if recovery is not None:
            record["recover"] = {
                key: value
                for key in ("event", "reason", "rollback_index", "token", "release")
                if (value := getattr(recovery, key, None)) not in (None, "", False)
            }
        if stage_done:
            record["done"] = True
        return record

    def _record(
        self,
        step_idx: int,
        tokens: dict[str, str],
        arm_records: dict[str, dict[str, Any]],
        decision: Any,
        obs: dict[str, Any],
    ) -> dict[str, Any]:
        """One combined step record: analysis-frame-compatible top-level fields plus
        the full per-arm sub-records."""
        record: dict[str, Any] = {
            "i": int(step_idx),
            "sg": "|".join(f"{s[0].upper()}{arm_records[s]['sg']}" for s in SIDES),
            "stage": "|".join(
                f"{s[0].upper()}:{arm_records[s]['stage']}" for s in SIDES
            ),
            "act": "|".join(f"{s[0].upper()}:{tokens[s]}" for s in SIDES),
            "grip": "|".join(f"{s[0].upper()}:{arm_records[s]['grip']}" for s in SIDES),
            "w": self._measured_width("left", obs),
            "left": arm_records["left"],
            "right": arm_records["right"],
        }
        if "image_metadata" in obs:
            record["image_metadata"] = obs["image_metadata"]
        if "depth_scene" in obs:
            record["calibrated_depth"] = obs["depth_scene"].metadata
            if decision is not None:
                record["depth_evidence"] = (decision.payload or {}).get("depth_evidence")
        if decision is not None and getattr(self.agent, "view_guidance", None) is not None:
            record["view_guidance"] = self.agent.view_guidance.metadata()
            record["request_media"] = self.agent.last_media
        elapsed = time.monotonic() - self._t0
        record["t_s"] = round(elapsed, 1)
        record["avg_s"] = round(elapsed / max(1, step_idx + 1), 2)
        if decision is not None:
            latency_s = (decision.payload or {}).get("latency_s")
            for key in ("policy_latency_s", "timings", "preemption_wait_s"):
                if key in (decision.payload or {}):
                    record[key] = decision.payload[key]
            c_entry: dict[str, Any] = {}
            if latency_s is not None:
                c_entry["ms"] = int(round(float(latency_s) * 1000.0))
                record["vlm_ms"] = c_entry["ms"]
            if decision.reasoning:
                c_entry["why"] = decision.reasoning
            if c_entry:
                record["vlm"] = {"c": c_entry}
        if self._replans:
            record["replan"] = self._replans
        human_sides = [s for s in SIDES if arm_records[s].get("src") == "human"]
        if human_sides:
            record["dagger"] = "|".join(s[0].upper() for s in human_sides)
        if all(arm_records[s].get("done") for s in SIDES):
            record["done"] = True
        return record


def _short(value: Any, limit: int) -> str:
    text = " ".join(str(value).split())
    return text if len(text) <= limit else text[: max(0, limit - 3)] + "..."


def _affordance_stage_key(arm: _ArmState) -> str:
    """Identity of the arm's CURRENT stage for affordance grounding. Content-based
    (index + the fields the pointer consumes), so a replaced plan whose same-index
    stage differs re-grounds while an unchanged stage never re-pays the VLM call."""
    subgoal = arm.subgoal
    if subgoal is None:
        return ""
    return f"{arm.index}:{subgoal.id}:{subgoal.target}:{subgoal.affordance}"


# -- console formatting ------------------------------------------------------------
# Shared ANSI styling (core.ui.console): same palette/behavior as the single-arm path.
_DIM, _BOLD = console.DIM, console.BOLD
_GREEN, _YELLOW, _RED = console.GREEN, console.YELLOW, console.RED
_SIDE_COLOR = console.SIDE_COLOR
_c = console.c

# The trailing machine-readable ``FINAL: LEFT=... RIGHT=...`` line is stripped: the
# tokens are already shown above the reasoning.
_FINAL_LINE = r"\s*FINAL:\s*LEFT\s*=\s*\S+\s+RIGHT\s*=\s*\S+\s*$"


def _wrap_reason(reasoning: Any) -> list[str]:
    return console.wrap_reason(reasoning, strip=_FINAL_LINE)
