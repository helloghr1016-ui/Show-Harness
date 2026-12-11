# Linker calibrated stereo observations

`configs/robot_linker_pick_place_depth.yaml` adds stereo surface measurements to
the pick/place controller in unified mode B. Copy
`configs/site/linker_depth.yaml.example` to `configs/site/linker_depth.yaml` and
provide a calibration export, a successful offline audit, and the station camera
profile. The local layer is ignored by Git.

## Calibration audit

The export must include `intrinsics/joint_session_manifest.json`, wrist stereo
YAML files, and `extrinsics/<session_id>/full_calibration_result.npz` plus the
per-arm results. The original session must retain `inputs/left.npz` and
`inputs/right.npz`, containing the measured poses and raw calibration corners.

Run the following offline operation through the checkout's CI wrapper and
compute lock, in the environment containing NumPy and OpenCV:

```bash
python scripts/linker/audit_camera_calibration.py \
  /path/to/calibration_export /path/to/original_session \
  --output /path/to/projection_audit.json
```

This compares raw-left and rectified-left interpretations of the exported
extrinsics against archived corners. Each camera needs at least 30 points, an
RMS below 2 pixels, and an RMS less than half that of the alternative
interpretation. Per-arm and joint results must agree. Set `extrinsic_frame` to
the successful report's value. An ambiguous or failed audit cannot enable depth.

The report is bound to the export's manifest and final matrices by a SHA-256
digest. Missing, failed or mismatched reports fail during session construction,
before hardware connection or homing. The audit checks calibration consistency;
it does not measure fruit localization accuracy or verify the physical mounting
has stayed unchanged since calibration.

## Runtime data flow

For each configured camera role, a separate receiver process subscribes to the original
`/<camera_name>/left_color/image_raw` and `right_color/image_raw` ROS images.
It starts no hardware drivers. Raw image reception and deserialization do not
share the robot process's ROS executor or Python interpreter. Each pair needs positive source timestamps,
at most 5 ms skew and at most 500 ms reception age at capture. Previously
consumed timestamps are rejected. All three camera pairs are independent;
they are not assumed to share an exposure time with each other or with robot
joint measurements. Source timestamps are not verified against a common clock.

The receiver publishes up to five synchronized pairs per second per camera into
fixed-size shared memory-mapped files. This limits copying and decoding work;
it does not change camera driver publication settings. Nonblocking locks protect
both images and their original timestamps from partial reads. The controller
and preview use independent consumed-timestamp checks. Missing/stale pairs,
a busy slot, or a receiver process exit produce unavailable depth. Copying a
pair never refreshes its receipt age. Receiver startup is bounded to 15 seconds;
normal shutdown reaps it and removes its temporary files. On Linux it also exits
when its parent dies. The depth model remains a separate, shared model worker.

Calibrated depth limits the robot process's OpenCV pool to one CPU thread before
hardware connection. This keeps image rectification, resizing and filtering
from starting a machine-sized thread pool alongside feedback and validation.
The run entry points (`scripts/run_real*.py`) also cap the BLAS/OpenMP pools
before importing numpy/scipy and cap OpenCV unconditionally. Hand forward
kinematics and the DLS IK are small-matrix operations at 50 Hz; an OpenBLAS
pool of one worker per logical CPU spreads them across every core and starves
the desktop compositor, while single-threaded is measurably faster at this
size. Operator-provided `OMP_NUM_THREADS`/`OPENBLAS_NUM_THREADS`/`MKL_NUM_THREADS`
values take precedence.
The existing arm feedback freshness limit is unchanged: delayed robot feedback
still stops execution, with its observed age included in the error message.

The policy sees the physical eye and 180-degree rotation specified by the
existing camera profile, with the existing resize and square padding. Its image
comes from the same stereo capture used for that camera's depth. The code maps
policy pixels back through padding, resizing and rotation before applying
distortion correction. A missing pair can fall back to the ordinary RGB view,
but that fallback has no usable depth evidence. In a headless mode-B run
(`--no-show`) with calibrated depth, the three preset camera backends are not
connected at all, so the stereo capture is the only image source. A view that
temporarily misses its pair reuses the last depth-derived frame for that view
and marks it `stale` with the capture error; before any such frame exists the
session fails closed and names the missing view.

The configured matcher computes rectified disparities at a default width of 640 pixels. Depth uses
`Z = focal_length * baseline / disparity`; baseline and final translations use
meters. Left/right disparity consistency, local texture, valid sample count,
surface spread and one-pixel disparity sensitivity filter out unreliable points.
Near surfaces outside the disparity search range also return unknown. These
checks do not guarantee correct depth on reflections, repetitive spikes or
occluded surfaces.

## Optional FoundationStereo backend

The runtime implementation of stereo capture, rectification, depth backends,
filtering, sampling and grasp RGB-D now lives in `linker_lerobot.perception`.
This repository keeps calibration loading/audit, camera-profile validation, the
live preview and the VLM grounding; its adapter passes the calibrated matrices
and per-view routing into that module.

Set `calibrated_depth.matcher: foundation_stereo` and the four `foundation_*`
paths shown in the site example to enable an operator-supplied FoundationStereo
model. The module calls the external model's `load_stereo_pytorch()` and
`run_stereo_pytorch()` in an isolated worker; it does not copy or redistribute
the model source, checkpoint or Python environment. The default dataclass and
example still use `sgbm`. The installed site layer can explicitly select either
backend; failures never silently select another.

The model runs in a persistent subprocess because FoundationStereo and
Show-Harness both use a top-level `core` package and may need different PyTorch
environments. All cameras share one model, with serialized inference. Files
are checked during construction, and model initialization completes before
robot connection. Startup/inference have bounded timeouts. A worker failure
is latched for the session and produces unavailable depth. Normal shutdown
closes the worker; on Linux, parent termination also terminates it.

The worker receives **rectified RGB uint8** images at `compute_width` with the
matching scaled intrinsic matrix. The external model's padding is undone
internally and returns disparity in these input pixel units. To measure the right eye and
check left/right consistency, a second inference uses exchanged, horizontally
mirrored images. Its output is mirrored back and negated. This supports a
policy using the physical right eye without sampling a left-eye depth map at
right-eye pixels. Policy rotation remains separate from stereo rectification.

Depth range, texture, consistency, surface spread and uncertainty filters are
shared with SGBM. The model does not bypass the grasp checks or change metric
conversion. It adds GPU work: actual latency and quality need measurement on
the installed hardware and scenes.

For an offline comparison against archived calibration-board PnP, use the
CI/compute wrapper with:

```bash
python scripts/linker/compare_stereo_backends.py \
  --robot-config configs/robot_linker_pick_place_depth.yaml \
  --session /path/to/original_session \
  --output /path/to/stereo_comparison.json --frames-per-camera 3
```

The config must contain the FoundationStereo paths even when its selected
matcher is SGBM. Archived pairs must satisfy the runtime timestamp tolerance;
the report includes per-eye valid point counts, error relative to PnP, timing
and comparisons on points accepted by both methods. PnP is a reference derived
from the same calibration/images, not independent ground truth or a measure
of grasp accuracy. This comparison never connects hardware or calls the VLM.

One additional model request locates visible surface points on the supplied
images: the intended fruit contact band and a finger pad, in the front image
and the acting arm's wrist image. The request estimates no metric distance.
Its stage context contains the motion, target and affordance; execution and
completion instructions remain in the policy request. Localization and action
selection still run serially so the policy sees current measured depth.

During GRASP it must identify the side near the fruit's grasp band; a point on
the fruit top cannot stand in for an occluded grasp band. Metal tray surfaces
may have no usable stereo matches.

The request names four flat point fields per acting arm: `front_target`,
`front_fingers`, `wrist_target`, and `wrist_fingers`, plus a `reason` string.
Each point contains a boolean `visible` and two finite normalized `uv` numbers
in `[0, 1]`. Hosted JSON-object APIs receive the complete output schema in the
prompt as well as the JSON-object request flag. That flag alone enforces JSON
syntax, not the application's field structure, so local validation is mandatory.

For responses using older nested layouts, the reader accepts only unambiguous
known names: `front`/`A`, `wrist`/the acting arm's `left_wrist` or `right_wrist`,
and `B` for left wrist or `C` for right wrist; each contains `target` and one of
`finger_pad`/`inner_finger_pad`. It records each alias conversion, preserves the
coordinates and visibility, and checks any explicit image/stage identifiers.
Missing points, mixed layouts, duplicate aliases, wrong-arm images, malformed
visibility and invalid coordinates are format failures. An absent explanatory
reason in a legacy reply may become an empty string; absent points never do.

All active arms' point structures must validate before any depth sampling.
A malformed JSON/point response gets one correction request using the **same
captured images**, with no intervening motion. A second failure leaves depth
unavailable and reports an explicit format error in the controller prompt,
terminal and log. Network failures use the client's existing retry budget;
invisible surfaces and unavailable stereo do not cause format retries. Logs
retain `grounding_schema`, `grounding_attempts`, raw replies, normalized
`grounding`, `grounding_normalizations`, and an `error_kind` on failure.

The front camera's final extrinsic maps measured surface points into the
calibration world. The resulting `target_minus_fingers_world_m` is a surface
offset, not an object-center pose or a motion command. Negative Z means the
sampled finger pad is above the sampled contact band. The separately reported
`height_uncertainty_estimate_m` is a one-pixel disparity sensitivity estimate,
not a total error bound; it excludes landmark and calibration errors.

Wrist measurements remain in the rectified optical frame. Their `depth_m` is
optical distance, **not a distance to move down**. Exported wrist extrinsics use
the SDK flange. The runtime TCP/flange relationship and time alignment must be
verified before wrist points can be used as world positions. This integration
does not alter the control system's kinematics, motion frames or table limits.

## Controller behavior and logs

Unified dual-arm step records and debug payloads include `timings` for `depth`,
`policy` and `grasp`. Each phase reports `elapsed_s`, `requests`, `retries`,
`http_s` and `backoff_s`; the console prints phase times and retry waits.
`vlm_ms` remains the full decision duration and `policy_latency_s` isolates action
selection. HTTP time includes network, server queue and generation time; these
cannot be separated from a non-streaming response. Phase time also includes
local processing such as stereo sampling. `preemption_wait_s`, when present,
records additional waiting for an abandoned decision outside `vlm_ms`.

After DAGGER operator input, a stale decision stops its remaining model calls
and retry backoff. An HTTP request already in flight must finish or reach its
configured timeout before a fresh decision starts; the runner keeps at most one
decision in flight. Stale responses never reach robot execution.

The controller receives measured offsets and explicit unavailable reasons.
During GRASP, closing is vetoed if front contact-band/finger-pad measurements
are missing, or if the estimated excess finger height is greater than 25 mm
after accounting for the one-pixel sensitivity estimate. A veto executes STILL.
The next observation may support a small open-hand approach; existing visual
clearance, XY alignment, step-size and cumulative-descent limits still apply.
Depth never creates a movement by itself, advances a stage, proves HELD or
authorizes RELEASE. Repeated ambiguity still reaches the existing bounded stop.

During MOVE and PLACE the policy also receives a calibrated carry offset when the
front target surface is valid: the carried-object point's world position, the
target surface's world position, their difference and the horizontal distance. A
carried fruit can leave the front camera's field of view while the target stays
visible, and without this offset the policy could only hold and request a fresh
observation that can never reveal the fruit. When the grasp skill grounded a fruit
point, it records that point's TCP-frame vector; the offset then tracks the fruit
instead of the bare TCP, because the hand mount offsets the fruit from the TCP by
several centimetres. Without that vector the offset falls back to the TCP and says
so; the images and the measured offset must agree before MOVE completes. The
offset is prompt context only: it adds no movement, does not prove retention,
never authorizes release, and its vertical component is not the fruit's lower
extent or a count of MV_DOWN steps.

The independent grasp verifier remains responsible for detecting EMPTY and
confirming that the fruit actually follows the hand. Existing bounded reopen,
reacquire and retry behavior remains in effect. Measurements cannot override
an EMPTY/UNKNOWN grasp result. Human takeover still cancels model control.

Per-step logs include `calibrated_depth` (capture timestamps, errors, image
mapping and calibration digest), `depth_evidence` (grounding response, measured
points and quality), and per-arm `depth_rejection` when closing is vetoed.
The terminal displays `blocked: depth evidence` for a veto. Ordinary policy
images are recorded; raw stereo pairs and full disparity maps are not archived
by this integration, so logs alone cannot reproduce the complete stereo match.

## Live depth preview

With calibrated depth enabled in mode B, the rollout window shows **three images
at a time**, ordered left wrist, chest, right wrist. Click the tabs above the
images to select **Live RGB** (the default), **Live depth**, or **Decision sample**.
All tabs use the same image area; the window no longer stacks nine images.
Numeric measurements and their capture age remain visible below the images in
every tab. Tabs use the mouse so manual-control keyboard bindings stay available.
Keep the display enabled (omit `--no-show`). The receiver and model processes are
managed automatically; no extra launch command is needed. The site settings are:

```yaml
calibrated_depth:
  # Keep the existing calibration and matcher settings.
  preview_enabled: true
  preview_fps: 1.0
```

`preview_fps` is the target number of complete three-camera sweeps per second,
not a promised frame rate. The maps keep updating while GPT waits or the arms
move. They share the selected stereo backend and its existing model instance.
Each view uses a fresh synchronized raw pair and the configured physical eye and
180-degree mounting rotation; the displayed depth pixels are **rectified**.
They have different capture times from the live RGB images and from each other.
Switching tabs only selects cached images; depth computation continues in the
background even when the RGB or captured-sample tab is selected.

The fixed color scale uses `min_depth_m` through `max_depth_m`: warm colors are
near, cool colors are far, and black means unavailable. Hover over a depth map
to read optical Z in millimeters. The valid percentage counts pixels passing
stereo matching filters; the controller applies additional surface-patch and
uncertainty checks to individual measurements. A colored pixel does not prove
that a grasp is valid.

Each map reports its age since local receipt of the older stereo eye, including
inference time. This is not a verified sensor exposure age. Errors dim the last
map and show their reason. Maps older than `max(2 seconds, 2 / preview_fps)`
also dim and display `STALE`; a cursor reading on an old map is prefixed `OLD`.
No missing value is displayed as zero distance.

The **Decision sample** tab updates when the current depth grounding request
finishes, before the controller's next policy request. Its full-size views are
copies of the exact images GPT used to select the target contact band (`T`)
and finger pad (`F`). `L` and `R` identify the acting arm; `?` indicates a point
with unavailable depth. These markers are never transferred to a newer live
image. The tab is explicitly labeled **CAPTURED IMAGES**. The sample number and
capture age distinguish saved measurements from the continuously refreshed maps;
the numeric summary in all three tabs also carries this capture age.

The chest measurement reports `H = finger height - target contact-band height`
in millimeters: positive means the selected finger pad is above that surface.
Its `1px estimate` is disparity sensitivity, not a full accuracy bound. Wrist
values are optical camera distances and must not be treated as descent commands.
The UI displays existing controller measurements without changing actions.

Preview reads do not consume controller timestamps. One background thread
serializes preview inference with control inference; queued control measurements
take priority. A control call can still wait for one preview inference already
in progress, subject to the backend timeout. Rendering reads cached results,
so it does not wait for the GPU. Closing the window stops preview work; session
shutdown joins the preview thread before closing the stereo receiver and model
processes. Set `preview_enabled: false` to keep only the RGB dashboard, or use
`--no-show` to disable the dashboard and preview computations entirely.

These maps and captured sample views are live UI elements; the saved rollout
video keeps its existing RGB layout. Numeric evidence remains in the step logs.

After offline checks pass, use the same operator-managed launch procedure and
task arguments, replacing the robot config with
`--robot-config configs/robot_linker_pick_place_depth.yaml --mode B`.
The original pick/place entry point leaves calibrated depth disabled.
First validate that current images match the calibration mounting, that
front/wrist measurements are available, and that the front height offset
changes consistently during a known small movement before evaluating a full
grasp. Hardware starts, stops and motions remain operator actions.
