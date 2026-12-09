---
name: linkergrasp-adaptive-grasp
description: Generate and execute an object-specific left or right O6 grasp using the sibling LinkerGrasp repository during a Show-Harness GRASP stage, after a clear local approach is available. Harness retains task planning, invocation timing, retention verification, transport and placement.
---

# LinkerGrasp Adaptive Grasp

Runtime entry: `plugins.adaptive_grasp.AdaptiveGraspPlugin`; action: `ADAPTIVE_GRASP`.
Enable with `plugins.adaptive_grasp: true` in unified Linker mode B.
Select the skill's sides with `adaptive_grasp.sides`; enable those hardware sides
with `linker.active_sides`. Use `configs/robot_linker_durian_left_adaptive.yaml`
for left adaptive grasping with the right hardware disabled.

Plan stages from the task. Keep the stage motion `GRASP` and specify the object,
graspable part and visible completion condition. Name this skill in the stage
description when generated hand shaping is appropriate. The controller decides
the invocation step from current observations; a stage label alone never starts it.

Call on an enabled O6 side, with confirmed open hand, an unambiguous supported target,
calibrated head RGB-D and a clear bounded approach. Keep the peer clear and still.
Move closer with ordinary harness actions when outside the local motion budget.
No contact is required before invocation because this skill approaches the target.

The skill freezes a calibrated capture, grounds the target, invokes LinkerGrasp's
headless planning modules, rechecks the target on a fresh capture, then follows
LinkerGrasp's joint-space endpoint approach to the pregrasp and grasp through the
existing rig's IK, floor and feedback guards. It does not open a second robot or
camera connection. Left planning uses mirrored
RGB-D generation followed by restoration to the real camera and left O6 retargeting;
never relabel right-hand joint angles or mirror a right-arm execution target.
The left pipeline uses plain object-conditioned HUG; right-specific world gradient
guidance remains exclusive to right planning. Side-specific schemas, palm frames
and joint names must match the connected hand and its measured mount.
All angles are radians and translations are metres.

`closed_unverified` means only that the generated closure completed. Remain in
GRASP for a small verification lift and fresh visual retention evidence; only then
accept DONE. Transport, placement, release and retreat remain separate harness work.
On failure, retain the stage, inspect execution feedback and use the bounded retry
budget. Never substitute a fixed gesture silently or skip verification after error.

Artifacts live in `run_dir/skills/step_<step>_<side>_<attempt>/`, including capture,
grounding, planner logs, portable hand plan, recheck and result. Do not replay an old
hand plan against a changed scene.

Read [integration and configuration](../../docs/linkergrasp_skill.md) for environment,
frame registration, offline invocation and supported limitations. Physical startup
and motion are performed through the operator's normal harness launch workflow.
