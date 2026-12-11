# LinkerGrasp As A Harness Skill

The `ADAPTIVE_GRASP` action calls the sibling `LinkerGrasp` repository during a
Show-Harness rollout. The harness retains the task plan, current stage, invocation
timing, verification and recovery. It does not run LinkerGrasp's interactive robot
demo or create another hardware connection.

```mermaid
flowchart LR
    A[Task] --> B[Harness stage planner]
    B --> C[GRASP stage and live observations]
    C --> D{Controller selects action}
    D -->|Approach or adjust| C
    D -->|ADAPTIVE_GRASP| E[RGB-D and target grounding]
    E --> F[LinkerGrasp adaptive HUG and O6 retargeting]
    F --> G[Fresh target recheck]
    G --> H[Harness guarded approach and closure]
    H --> I[Verification lift and fresh retention evidence]
    I -->|HELD| J[LIFT / MOVE / PLACE / RELEASE / RETREAT]
    I -->|EMPTY| C
```

## Invocation Contract

The planner keeps `motion: GRASP`, specifies the target and affordance, and may
name `ADAPTIVE_GRASP` in the stage description. A stage label does not automatically
invoke the skill. The controller selects the token when the target is visible,
the hand is confirmed open and the local approach is clear. Contact is not required
at invocation because the skill performs the final approach. The other arm holds
throughout the invocation and must already be clear of its workspace.

The adapter supports **left and right O6 in unified Linker mode B**. Select skill
availability with `adaptive_grasp.sides` (default `[right]`); every selected side
must also be enabled in `linker.active_sides`. The upstream portable
`hand-grasp-plan/v2` export remains right-hand only. Left planning uses the explicit
`show-harness/o6-left-grasp-plan/v1` contract. The six active O6 joint targets are mapped by name;
five passive DIP/IP joints follow the installed hand's mechanical coupling.

| Responsibility | Owner |
| --- | --- |
| Task stages, target choice, invocation step | Harness planner/controller |
| Frozen registered RGB-D and target point/box | Harness capture and VLM grounding |
| Object mask and point cloud | LinkerGrasp headless GrabCut utilities |
| Adaptive HUG guidance, retargeting, portable hand plan | LinkerGrasp |
| Bounded local wrist path, hand commands, IK/floor guards | Existing harness rig |
| Grasp retention, stage completion, transport and release | Harness |

The planner subprocess uses its own Python environment. No LinkerGrasp model or
SDK is imported into the robot control process. The right planning steps are mask,
point cloud, one HUG candidate with `gradient-strength=auto`, DexPilot retargeting,
and portable plan export. This headless integration uses the repository's GrabCut
tool, not its interactive SAM2 application.
The worker clears inherited Python and native-library search overrides so ROS's
Pinocchio/EigenPy libraries cannot replace the planning environment's versions.

For LEFT, the worker uses LinkerGrasp's existing `prepare_scene` and
`export_left_candidate`: mirror the registered RGB-D, intrinsics and selected point
cloud in a separate virtual scene; generate one HUG right-hand candidate there;
restore the geometry to the real capture camera; then retarget using the **left**
O6 URDF and recompute its palm pose. This uses the upstream left pipeline's plain
HUG sampling (`gradient-strength=0`); right-specific world gradient guidance is
not applied to a mirrored camera. The grasp remains object-conditioned and uses
no recorded closing pose. Model checkpoint, seed and sampling steps are forwarded.

The explicit left exporter preserves the offline geometry/retarget files and
applies the original `T_anchor_capture` once. It exports `lh_*` names and
`lh_hand_base_link` in the original physical camera frame. The executor checks
the schema/side pairing, installed hand side, palm frame and all joint names
before any approach or hand reshape, then composes the measured world-camera
transform with the **left** TCP-to-palm mount. Reflections are rejected as
rotation matrices. No right joint angles, right arm target, or original-planner
execution offsets are repurposed for the left hand.

## Configuration

Use [robot_linker_adaptive_grasp.yaml](../configs/robot_linker_adaptive_grasp.yaml).
It inherits the existing Linker station and calibrated depth profiles. Configure
the local `configs/site/linkergrasp.yaml` using
[linkergrasp.yaml.example](../configs/site/linkergrasp.yaml.example):

- `python_executable`: executable in the installed LinkerGrasp environment with
  its HUG, MANO, DINOv2 and retargeting resources. Models are not downloaded by the skill.
  Initialize LinkerGrasp's O6 URDF submodule and follow its `resources/README.md`
  before testing model inference; an installed harness alone is insufficient.
- `calibration_world_to_runtime_world`: measured 4x4 transform from the camera
  calibration world into LinkerRig's aligned z-up runtime world. Identity must be
  explicitly supplied only when these frames were established as identical.
- `adaptive_grasp.sides`: list of acting O6 sides (`[left]`, `[right]`, or both).
- `adaptive_grasp.device`: `auto`, `cpu` or `cuda` for HUG/retargeting. Prefer an
  explicit `cuda` on a GPU host: `auto` silently falls back to CPU, where the
  planner's torch/OpenBLAS pools compete with the 50 Hz control loop. An explicit
  `cuda` fails loudly if the device is unavailable.
- `adaptive_grasp.planning_threads`: 1..8 (default 4), passed as
  `OMP_NUM_THREADS`/`OPENBLAS_NUM_THREADS`/`MKL_NUM_THREADS`/`NUMEXPR_NUM_THREADS`
  to every planning subprocess so model loading and inference leave CPU for the
  control loop.
- `hand.floor.<acting_side>` in the existing station file: matching O6 URDF, calibrated
  TCP-to-palm mount and table height. The scalar TCP floor alone cannot guard
  generated wrist orientations and finger shapes.

The site file overlays the profile, so its paths, limits and plugin switch take
precedence. The template leaves `plugins.adaptive_grasp: false` for offline setup;
enable it after the planning resources and station hand geometry are validated.
With the skill enabled, the live CHEST / FRONT view outlines HUG's centered
square; the runtime planner shifts an equivalent square window to contain a
grounded target outside that outline (the camera frame is unchanged), so the
outline is a conservative aiming cue rather than a hard exclusion.
Camera-to-flange calibration alone does not establish the flange-to-palm mount.
Check which URDF link corresponds to the SDK's measured flange before composing
mount offsets or reusing a table height derived from hand forward kinematics.

The harness reads its mount from `hand.floor.<side>`; it does not consume
LinkerGrasp's `config/hardware/T_arm_flange_*.npy` or JSON files. Keep these
definitions consistent when using both execution paths. When the runtime TCP
matches the SDK flange, an 11 mm adapter plus 7 mm axial spacer means
`mount_xyz: [0, 0, 0.018]`. The arm's link7-to-flange offset is already in its FK.
Installation rotation still needs to match the actual hand on each side.

Use `table_calibration: null` after a mount change. The old table value can remain
as a historical record, but normal motion refuses before hardware connection.
`--no-z-floor` and scalar floor overrides do not bypass a pending binding.
For a known hand model and mount, a directly measured horizontal table height is
sufficient. Use `python scripts/linker/rig_check.py set-table --side <side>
--table-z <height-m>` to accept it and bind it to the current model and mount,
without connecting hardware. Height is in the aligned world frame, with Z up;
it is not generally the arm SDK's base-Z coordinate. If a base origin has world
height `b` and the tabletop is vertically `h` below it, enter `b - h`.
This sets the table plane; the guard still computes the hand's lowest point from
the wrist orientation and finger joints and adds `floor_clearance_m`.

Contact sampling is an optional alternative: `rig_check.py calibrate --side <side> --record`.
At least two contacts with wrist orientation or hand
joints differing by 5 degrees, and table estimates within 5 mm, are needed for
`--write` to bind the table to that mount and URDF. Old unbound contacts are not
mixed into the new set. Both methods establish a valid binding; manually editing
only the scalar of a bound configuration invalidates the binding.

Real `rig_check.py pose` and manual `--record` use a feedback-only rig connection:
they do not start the command thread, request recovery, go to BEGIN or send hand
targets. The installed ROS drivers must already publish both arms' and hands'
joint feedback. Driver startup is a separate operator action and may power or
activate hardware. The binding hashes the URDF XML, not external mesh files;
mesh replacement or changed physical installation requires rebinding the height
to the current model. A tilted table requires a plane model or a conservative
height at the highest part of the working area. The existing guard covers the
hand geometry, not the complete arm or an external camera and bracket.

The calibrated depth profile must already pass its offline projection audit, as
described in [calibrated depth](linker_calibrated_depth.md). The capture exports
physical-left rectified RGB, millimetre PNG depth and the matching intrinsic matrix,
regardless of the controller image's eye selection, padding or 180-degree rotation.
The generated calibration names that same rectified frame; its correction is
identity because rectification is already included in the exported transform.

The operator's launch command, from the Show-Harness root, is:

```bash
python scripts/run_real_dual.py --mode B \
  --robot-config configs/robot_linker_adaptive_grasp.yaml \
  --task "Pick up the cup with the right hand and put it in the tray"
```

Existing profiles do not enable this plugin. Disabling `plugins.adaptive_grasp`
removes its prompt fragments and action token without requiring model dependencies.

For the right-hand durian-to-tray task, use the explicit opt-in profile:

```bash
python scripts/run_real_dual.py --mode B \
  --robot-config configs/robot_linker_durian_adaptive.yaml
```

This profile enables the skill after resolving the local planning resources and
inherits the existing pick/place profile's separate BEGIN pose directory, depth
calibration, table guards and recovery settings. It leaves the original
`robot_linker_pick_place_depth.yaml` on its recorded-grip workflow. The new task
asks the stage controller to call `ADAPTIVE_GRASP` within the right GRASP stage,
then verify retention before carrying; the left task track is empty. The ordinary
GRASP command remains available in the runtime vocabulary. Startup still homes
both arms to their BEGIN poses and opens the hands before inference, and normal
successful cleanup can move both arms. No physical durian success is implied by
offline planner or configuration tests.

For the left-hand adaptive durian experiment while right hardware is unavailable:

```bash
python scripts/run_real_dual.py --mode B \
  --robot-config configs/robot_linker_durian_left_adaptive.yaml
```

This profile sets both `linker.active_sides` and `adaptive_grasp.sides` to `[left]`.
Only the left arm and hand are connected, opened, homed and commanded. The right
track is disabled. Existing camera streams remain available for scene observation.
The left mounting/table/camera calibration must still be valid. The recorded-grip
alternative `robot_linker_durian_left.yaml` remains separate and disables the skill.

## Results And Limits

The skill records each invocation under
`run_dir/skills/step_<step>_<side>_<attempt>/`: input RGB-D/calibration, grounding,
planner output and logs, `plan/hand_grasp_plan.json`, fresh recheck and `result.json`.
The episode action record also contains the skill result.

`closed_unverified` means that commanded closure settled, not that the object is
held. The stage remains GRASP until a measured verification lift and fresh visual
evidence establish retention. A failed or unsettled close remains a possible hold;
carry, release and DONE stay blocked until independent evidence allows recovery.
Driver faults terminate the rollout rather than being reclassified as planning errors.

Missing/uncertain depth, ambiguous targets, stale captures, target movement, invalid
frames, joint-limit violations, floor/IK rejection and timeout produce explicit
failure feedback. A bounded attempt budget prevents repeated expensive planning.
Capture, grounding, and preflight frame/crop failures do not consume a planning
attempt; the controller prompt reports the remaining planning attempts for the stage.
After target grounding, a final fresh RGB check rejects additional target changes
without another model call. DAGGER input abandons in-flight target grounding,
cancels planning and prevents subsequent execution steps. Cancellation during
execution is checked between bounded actions;
an in-progress hand or arm wait can delay it until that wait returns.
With `execution.approach_mode: joint` (the durian profile default), the executor
follows LinkerGrasp's arm adapter: it solves IK for the pregrasp (10 cm above and
10 cm to the side of the grasp; world +Z, +Y for left / -Y for right; grasp
orientation) and the grasp pose, then executes the two moves with the driver's
**SDK MoveAbsJ action** (`ExecuteArmSdk`). This is the same controller-side
execution path as the recording-station initial-pose restore and the original
LinkerGrasp: the 50 Hz one-point JTC stream is paused, the controller generates
the joint trajectory, and the harness target is re-synced to measured joints
before the stream resumes. Python scheduling can therefore no longer shape the
motion; the previous client-side streaming (Cartesian setpoints or pre-planned
joint targets) re-planned every 20 ms and looked abrupt even with a smooth
reference profile. `execution.sdk_velocity_scale` (default 0.2, at most 0.2) and
`execution.sdk_acceleration_scale` (default 0.5, 0.2..1.5) set the SDK move
rates. Because no per-tick hand guard runs during an SDK move, both joint-space
segments are sampled at 0.01 rad and checked against the full hand/table floor
before either move starts; the endpoint checks are unchanged. The move is
joint-space, so the TCP path is not a guaranteed straight line. The Cartesian
fallback (`approach_mode: cartesian`) keeps the previous gross/fine waypoint
path for compatibility; joint mode does not use a Cartesian waypoint loop.

The executor checks hand/table clearance along the sampled joint segments, backend
joint limits and measured arrival. It is not a scene-wide obstacle or dual-arm collision
planner; the controller must choose a clear gross route and local approach. HUG's partial-view
geometry and static finger targets do not provide tactile grasp verification.

For an offline planning-only invocation on an exported `input/` directory:

```bash
python scripts/linker/plan_adaptive_grasp.py \
  --input-dir /path/to/capture/input --output-dir /path/to/new-plan \
  --point 320 240 --rect 280 190 80 100 \
  --python /path/to/universal-retarget-py312/bin/python
```

This command never connects to hardware. Coordinates are integer pixels in the
exported RGB image, and the output directory must be new or empty. HUG uses a
square input window; the runtime planner shifts that window to contain the
grounded target. The standalone script expects the point inside the centered
square of the input it is given, so pre-crop the input if the target lies outside.

The behavioral skill description is
[SKILL.md](../skills/linkergrasp-adaptive-grasp/SKILL.md). Offline regression coverage
is in `test_adaptive_grasp_plugin.py`, `test_adaptive_grasp_wiring.py`,
`test_linkergrasp_backend.py` and `test_grasp_execution.py`. Physical grasp success
requires separate operator validation with the installed models and station calibration.
