# Depth preview implementation — 2026-12-04

Implemented continuous three-camera depth maps in the existing mode-B rollout
window. Enabled by default when calibrated depth and the display are enabled.
The saved rollout video retains the existing RGB layout.

- Shared existing SGBM/FoundationStereo matchers and single model worker; one
  background loop with control inference priority, no extra model instance.
- Independent preview reads preserve the controller's consumed timestamps.
- Physical eye, calibration rectification and mounting rotation are respected.
- Fixed metric color scale, black unknowns, cursor optical Z in millimeters,
  valid pixel percentage, receipt age, dimmed stale/error frames.
- Separate captured decision thumbnails show actual grounded points and the
  existing chest height difference/wrist optical distances. Old landmarks are
  never transferred to new live images.
- `preview_enabled` defaults to true; `preview_fps` defaults to one complete
  three-camera sweep per second. Actual cadence depends on inference and control
  demand. An in-flight preview inference may delay a control inference.

Validation performed on this change: Ruff syntax/name/import checks on new
files, syntax/name checks on modified legacy files, scoped formatting checks
and tracked-diff whitespace checks passed.

The first regression attempt was blocked by the control lease. After the
operator stopped the driver, resource status was confirmed idle and the full
focused regression ran through `ci_run.py` and the compute lock:
**239 passed in 1.53 s**, with no skips or failures. Results are in
[depth_preview_regression_20261204.xml](depth_preview_regression_20261204.xml).
The mock dashboard screenshot was inspected for layout, unavailable values,
stale display and captured measurement text:
[depth_dashboard_mock_20261204.png](depth_dashboard_mock_20261204.png).

Regression command, run from the Show-Harness directory:

```bash
python3 /home/evolabs/open_lerobot/opensource/linker_lerobot/scripts/ci_run.py --lock-timeout 20 -- \
  python3 /home/evolabs/open_lerobot/opensource/linker_lerobot/src/linker_lerobot/runtime_resources.py compute -- \
  /home/evolabs/miniconda3/envs/linker-lerobot/bin/python -m pytest -q \
  tests/test_depth_preview.py tests/test_foundation_depth.py tests/test_calibrated_depth.py \
  tests/test_visual_grasp_recovery.py tests/test_grasp_verifier.py tests/test_linker_hand_feedback.py \
  tests/test_view_guidance.py tests/test_frame_alignment.py tests/test_linker_dual_motion.py \
  tests/test_dual_motion_feedback.py tests/test_dual_failed_cleanup.py \
  --junitxml=ghr_docs/calibration_20261203_134025/depth_preview_regression_20261204.xml
```

The regression tests use synthetic stereo samples, mock matchers/model responses
and SDL's dummy video driver. They require no robot, ROS subscription or GPU model.

## Real model preview acceptance

The current merged depth entry point was also exercised with the installed
FoundationStereo model and archived calibration-board pairs, under the CI and
compute locks. This completes the previously blocked supplemental GPU startup
check for the final local configuration. The replay only uses the depth settings
from that configuration; no VLM request or hardware connection is made.

The reproducible local script is
[validate_depth_preview_offline.py](validate_depth_preview_offline.py), with results in
[depth_preview_offline_20261204.json](depth_preview_offline_20261204.json).
It selects an accepted archived pair per camera within the runtime 5 ms skew
limit, replays those images through the production background preview, and
performs a foreground control depth computation while the preview is running.
Transport receipt times and replay timestamps are synthetic and explicitly
identified as such in the report. This does not test live ROS capture freshness.

- Model startup: **8.46 s**; first pair **1.89 s**; warmed pairs **0.445–0.452 s**.
- All three views completed at least three preview updates with usable depth.
  Chest used physical left; both wrists used physical right and their configured
  180-degree rotations. Output shapes were 640×395 and 640×400 respectively.
- Steady preview update intervals were **1.40–1.41 s per view**; an earlier
  interval was about **2.41 s** while the foreground measurement was inserted.
  This is a small offline timing sample, not a guaranteed live cadence.
- The foreground call completed in **0.45 s**, including any gate wait; it
  reused the same model process as the preview. Rendering continued at about
  **12.13 Hz** on the dummy display.
- The screenshot was inspected: labels, camera orientation, color scale and
  capture ages rendered correctly. See
  [depth_dashboard_archive_20261204.png](depth_dashboard_archive_20261204.png).
  The bottom row correctly waits for GPT surface measurements: this replay
  does not invent fruit/finger points on a calibration board.
- Cleanup confirmed the preview thread stopped, the model process was reaped
  and the replay source closed. Resource status returned to idle.

No robot driver was started or stopped and no robot motion was commanded during
these checks. Live ROS pairing, the physical display and durian/finger grounding
remain for the next operator-run hardware trial. The offline preview validation
and regression are complete.

Subsequent receiver isolation and an actual ROS load check are documented in
[stereo_feedback_stall_20261204.md](stereo_feedback_stall_20261204.md). That later
validation passed 284 regression tests and exercised six full-resolution mock
ROS streams with real depth inference and synthetic 100 Hz feedback. It extends
the transport coverage beyond this archived-image-only preview replay.
