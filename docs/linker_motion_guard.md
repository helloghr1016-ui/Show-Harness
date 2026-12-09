# Linker motion rejection and offline checks

The Linker unified dual-arm runner (Mode B) rejects an unreachable Cartesian command before sending
its approximate IK solution. This prevents repeated `MV_FWD` requests from continually
adjusting joint targets at a reach or joint limit.

## Execution behavior

- Each Cartesian move is checked from measured joints before its ramp. In dual mode,
  both arms finish this preflight before either starts sending the move.
- An IK position error above `linker.ik_position_tolerance_m` (default `0.002` m), a
  quaternion orientation error above `linker.ik_orientation_tolerance_rad` (default
  `0.035` rad, about 2 degrees), a joint jump above `ik_max_jump_rad`, or non-finite
  results reject the target. The controller also checks arrival and measured
  translation/rotation progress during execution.
- A rejection cancels the shared step. Both arms and hands hold measured joints,
  active hand primitives stop, and remaining substeps, settle commands and new hand
  actions in that step cannot overwrite the hold. A failed or cancelled hand gesture
  does not report a successful grasp or release.
- The result reports `motion_blocked` and the rejecting side and reason. For moves,
  the next model prompt also includes the requested distance and measured travel
  along the requested direction. This feedback remains available with `mem_text`
  and grasp recovery disabled. A blocked stage remains unfinished.
- When the failing IK solve reports joint-limit clipping, the reason includes the
  joint names, upper/lower limits, measured angles, signed remaining margins and
  candidate angles (all in radians). These are the limits used by that IK solver;
  clipping a candidate does not imply the measured joint is already at its limit.
  A residual without clipping reports an unconfirmed cause rather than claiming a
  mechanical limit.
- For a clipped joint the controller also previews each offered rotation token from
  the measured pose (through the rig's IK, without commanding or releasing the hold).
  When one turn raises the tightest joint margin by at least 0.02 rad, the blocked
  feedback names that token and the before/after margins; otherwise it says no
  single-step turn helps, so a translation or a different route is needed. The model
  still chooses the action, and the chosen turn must pass every normal motion check
  (joint jump, position/orientation tolerance, floor and hand guard). The preview is
  skipped when the rotation plugin is disabled, because those tokens are not offered.
- When an IK position or orientation residual rejects a step **without** clipping
  (the requested pose is slightly beyond what this configuration can reach), the
  controller previews small adjustments from the measured pose: each offered
  translation and rotation is applied in IK, then the same blocked translation is
  retried from the adjusted pose. Adjustments that make the retry feasible are named
  in the blocked feedback with their size and the resulting tightest joint margin;
  an adjustment opposite the blocked direction is not suggested because undoing the
  step and repeating it cannot make progress. If none helps, the feedback says a
  different route is needed instead of leaving the model to repeat STILL. These are
  previews only: every suggested action still passes the full execution guard.
- The controller may choose a visually clear retreat opposite the rejected move or
  an adjustment along another axis, even if it temporarily moves away from the goal.
  Move-memory rules explicitly permit such recovery. Alternatives still require the
  normal motion checks; this feedback does not certify obstacle-free trajectories.
  Do not lower or release a held object outside its destination to escape a block.
- `v0.max_blocked_steps` defaults to **4**: the initial rejection plus three further
  decisions to recover. Continued `STILL`, rejected moves, hand-only actions or
  `DONE` cannot clear an unresolved block. Without measured recovery, the runner
  ends with `motion_blocked_needs_intervention`, retaining pose and hand state on
  Linker. The original per-stage cap still applies if reached earlier.
  Waiting while the other arm makes measured progress, and human override, reset
  the waiting arm's counter. Ordinary waiting without a block is unaffected.
  Recovery clears the block after more than 1 mm of measured travel along the
  requested direction, or more than 0.01 rad of measured rotation; a realignment
  may also clear it by translating more than 1 mm.
  Step records and the summary preserve `unresolved_motion` even after a later
  `STILL` clears the rig's per-batch cancellation latch. This is a bounded controller
  recovery attempt; it does not invoke the final-completion replanner or automatically
  choose a retreat direction.
- A skill rejected solely for missing completed OPEN feedback records
  `blocked_condition: hand_open`. A newly executed RELEASE with completed OPEN
  feedback clears that prerequisite; a noop, unsettled release or arm movement
  does not. An existing IK/guard failure cannot be replaced by this prerequisite
  or cleared by opening the hand. The original blocked-step budget still applies.
- The next step is checked again from measured joints. Another `MV_FWD` at the same
  unreachable pose is rejected again; a reachable retreat can proceed. An explicit
  new joint move can recover after a cancelled step, while nested commands cannot
  clear an active cancellation.
- A failed Mode B Linker rollout does not automatically return to BEGIN or open the hands.
  A blocked initial RELEASE also stops before the task planner is called.

The lowest-point hand guard remains active during a hold. A floor violation while
holding, invalid feedback needed to establish the hold, or a driver safety failure
enters the existing rig fault and group-hold path. These faults are not converted
into recoverable IK rejection.

## Optional world yaw, pitch and roll in Mode B

Linker Mode B offers six actions when `plugins.rotation` is enabled:

| Actions | World rotation axes through the TCP |
| --- | --- |
| `ROTATE_CW` / `ROTATE_CCW` | −Z / +Z, viewed from above |
| `RT_PITCH_FWD` / `RT_PITCH_BACK` | −Y / +Y |
| `RT_ROLL_LEFT` / `RT_ROLL_RIGHT` | +X / −X |

For a downward-pointing hand, the tilt actions tip its fingertips toward the named
translation direction. Axes stay fixed in the world after any turn. Axis mappings
live in `configs/primitives_linker.yaml` and support per-arm overrides.
The pick/place config enables all six with `rotate_step_deg: 5.0` and
`rotate_max_accum_deg: 30.0`. The latter limits net **measured explicit yaw-action
travel**, including partial movement before rejection. It does not limit Euler yaw
after a tilt. Pitch and roll have no extra accumulated-angle cap. The model's
JSON schema, CoT parser and recovery parser honor each arm's enabled vocabulary.
Piper continues to disable rotation.

These actions hold the measured TCP position and compose rotations as quaternions
about the requested world axis. Smooth ramps follow that short rotation arc even
across Euler angle wraparound. Linker preserves the configured translation frame and does not
automatically undo the turn on `MV_UP`. For base-frame control the prompt tells the
model to use the fixed front view for directions after turns; rotated wrist images
still inform contact and clearance. The existing wrist compensation and automatic
realignment remain available on the other hardware paths.

All rotation targets pass the same shared preflight as translations, including
position/orientation error and joint limits. Before either arm starts, the hand's
lowest-point floor is checked along the rotation arc at intervals no larger than
0.5 degrees and at every commanded waypoint; it is rechecked during execution.
Insufficient clearance blocks the turn and suggests an explicit lift, without
silently moving the TCP upward. This checks the modeled hand, not the held object's
geometry; object clearance and grasp stability still require visual assessment.
Measured progress must be along the requested axis, with the final orientation and
TCP position within the existing IK tolerances. Step logs record the requested
axis and requested/measured angles. Exceeding the yaw bound or failing these checks
reports blocked motion and feeds the bounded recovery path. Turning the hand can change
reachability, but does not guarantee escape from a particular joint limit.

## Dexterous-hand feedback in Mode B

Linker's `gripper_width` is a pseudo width derived from finger flexion, not a measured
jaw separation. Mode B does not threshold it to decide whether a custom grasp is
open, empty or holding an object. `GRASP` still executes the configured
`hand.grasp_gesture` primitive, including a custom `named_pose:grasp_durian` binding.

Observations and step records include `hand_feedback`: the primitive name, action
status (`unknown`, `completed`, `unsettled`, `blocked` or `error`), and the last completed command's
open/closed meaning. `object_grasp_state` remains `unverified`: this command feedback
does not measure object retention. The model receives the hand-action status even
when proprioception and move-memory plugins are disabled, and uses the images to
judge whether the object is grasped, carried or supported after release. Missing or
failed hand feedback is UNKNOWN; it never falls back to pseudo width.
`unsettled` means the hand primitive ended without reaching its joint target. This
can reflect contact or an obstruction; it does not verify either one. Repeated
GRASP commands that do not execute a new hand action are marked `(noop)` in move
history and `hand_action_noop` in the log. A different configured hand primitive
still executes even if both primitives have a closing meaning.

An explicit RELEASE retries an unsettled open even if the cached last command
was already open. A completed open remains deduplicated, and an unsettled close
is not automatically replayed because it may be contact. With the adaptive skill
enabled, the runner retries an already requested, unsettled release before the
first close in GRASP, without a policy call when the peer is finished. These
retries use the normal hand/floor checks and blocked-step budget. Possible
retention, pending visual reopening, an unrelated motion failure or pending
operator input disables this automatic retry.

`rig_check.py gesture` reads the completed action's hand feedback before printing
`settled`. The legacy `execute_gesture()` return value can also be true after a
feasible settle timeout and is not proof of arrival. The check prints each joint's
primitive target, current measured position and absolute error in radians, and
exits nonzero on unconfirmed completion. These targets precede backend step/limit
clamping. Guided table calibration also stops before descent if the hand has not
settled, restoring the hand guard on exit.

The console displays `hand GRASP DONE` or `hand RELEASE DONE` for completed hand
actions. These labels do not mean that the task stage or physical grasp succeeded.
The step log retains `w` as telemetry with `w_kind: pseudo_before_action`, alongside
the hand feedback collected after an action. A completed grasp gesture does not
automatically advance the grasp stage. If that stage reaches its step limit without
an explicit `DONE`, the rollout fails with `grasp_unverified_stage_cap_exceeded`
instead of skipping into LIFT. Ordinary jaw grippers retain their width-based
feedback.

## Offline validation

Use the existing Python environment with NumPy and pytest. From the Show-Harness
root in a `linker_lerobot/third_party/Show-Harness` checkout, run the mock tests under
the parent project's CI and compute locks:

```bash
python ../../scripts/ci_run.py -- \
  python ../../src/linker_lerobot/runtime_resources.py compute -- \
  python -m pytest --confcutdir=tests -q \
    tests/test_linker_motion_guard.py \
    tests/test_linker_controller.py \
    tests/test_linker_dual_motion.py \
    tests/test_dual_motion_feedback.py \
    tests/test_dual_rotation.py \
    tests/test_dual_failed_cleanup.py \
    tests/test_linker_rig_guard.py \
    tests/test_frame_alignment.py \
    tests/test_hand_kinematics.py \
    tests/test_linker_hand_feedback.py \
    tests/test_gesture_plugin.py
```

These tests use mock joint feedback and do not connect to a robot or call a VLM.
They cover repeated unreachable moves, no new advancing targets after cancellation,
both-arm preflight, mid-ramp failure, subsequent reachable recovery, gesture state,
invalid hold feedback, existing floor protection, and execution feedback in prompts.

## Operator validation and timeout diagnosis

Physical motion and hardware start/stop remain the operator's responsibility.
After offline checks, first verify a normal reachable step, then rejection near the
previously observed reach boundary, and only then resume a full task. Compare the
requested direction with measured travel and inspect the blocked side and reason.
If rejection is unexpected, check the target's reachability, wrist orientation and
camera-to-motion direction before changing any calibration or tolerance.

This change does not increase or disable the driver's **100 ms joint-feasibility
validation deadline**. A `SafetyUnavailableError` from that deadline still requires
separate diagnosis using timestamped driver `target_validation`, `validation_chain`
and executor-gap records. The Mode B run's `summary.json` now includes
`motion_diagnostics`: the latched fault, last validation event, and up to 32 recent
validation events, copied before video finalization and session shutdown. Inspect
`scope`, `timeout_kind`, `wait_ms`, `restarts`, each request's `response_wait_ms`,
executor gaps and thread stacks when present. The original exception still propagates.

The reported message without the "single request" qualifier comes from the
untimed cumulative validation-chain guard. It does not prove that one IK solve or
one driver response took 100 ms. Removing repeated unreachable commands does not
establish the cause of that timeout or demonstrate that it has been fixed.
