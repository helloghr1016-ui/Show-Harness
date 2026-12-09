# Surface-point response format repair — 2026-12-04

## Evidence and failure

Run `1204/task_0/17-18-37` stopped after steps 19–22 selected STILL four times,
reaching the configured view-hold limit. The stop reason was
`view_guidance_needs_intervention`, not stale joint feedback. The right hand
was open; commanded approach descent totaled 60 mm out of a 120 mm budget.

All 23 surface-grounding responses used nested point names such as
`right.front.target` / `right.front.finger_pad`, or `right.A` / `right.C`.
The measurement consumer expected flat `front_target`, `front_fingers`,
`wrist_target`, `wrist_fingers` fields. Consequently all four measurements were
marked invalid on every step, even where the response explicitly marked the
surface visible. The intended scene sampling was skipped.

The hosted client converted `guided_json` to `response_format: json_object`,
which preserved JSON syntax but omitted the field schema from the wire request.
The grounding prompt also omitted the actual output field names. The consumer
then treated a missing key the same as an explicit invisible surface. Previous
tests supplied already-canonical mock responses and missed this interaction.

Five captures additionally had an unavailable camera (steps 1, 8, 9, 10, 11).
The final four captures did not report that error. This repair does not turn
missing camera data or unreliable surface depth into valid measurements.

## Implementation

- Hosted `complete_json` calls include the full supplied schema in their actual
  model prompt while retaining the compatible JSON-object request format.
  Local vLLM guided JSON behavior is preserved. This is not a claim that the
  hosted server now performs strict schema validation.
- The depth prompt specifies all four flat point fields, the acting-arm keys,
  and A/front, B/left wrist, C/right wrist correspondence.
- A dedicated validator checks all active arms before any sampling. It accepts
  canonical fields and the unambiguous nested aliases observed in the run.
  Coordinates and explicit visibility are preserved. Wrong-arm images,
  conflicting aliases, mixed layouts, missing points, out-of-range/nonfinite
  coordinates and nonboolean visibility are rejected. Explicit stage/image
  identifiers must agree with the current request. A missing legacy explanation
  may become an empty string; a missing point never becomes an invisible point.
- A format/JSON parsing failure gets one correction request on the same three
  captured images. No motion or scene replacement happens between attempts.
  A second failure is explicitly classified as `grounding_schema`. API failures
  are `grounding_request` and retain only the client's existing network retry
  budget. Invisible surfaces or missing stereo do not trigger format retries.
- Logs retain the schema, attempts, raw responses, accepted canonical points,
  alias mappings and explicit errors. Errors also appear in the controller
  prompt and terminal. Valid canonical points reach the existing depth scene,
  height calculation and captured-point preview.
- The close veto, visual retention checks, descent budget, four-hold stop limit,
  image freshness constraints and motion guards are unchanged.

## Regression coverage and current status

`tests/fixtures/depth_grounding_responses_20261204.json` preserves the 23 actual
response dictionaries and explicit expected point mappings, without images,
credentials or workstation configuration. `tests/test_depth_grounding.py`
replays them through the production hosted request adapter and JSON parser,
normalizer, measurement consumer and prompt construction. Only HTTP replies and
the stereo sampler are mocked. Additional cases cover malformed replies,
left/right routing, two-arm atomic validation, bounded corrections on identical
images, API failures, unavailable stereo, and runner rejection of a premature
close or unavailable depth.

Ruff syntax/name/import checks, scoped formatting and tracked-diff whitespace
checks passed. After the operator stopped the driver, resource status was
confirmed idle and the CI/compute-wrapped regression completed at 18:33 local
time: **363 passed in 2.15 s, zero failures, errors or skips**. Results are in
[depth_grounding_regression_20261204.xml](depth_grounding_regression_20261204.xml).
The suite includes 58 grounding cases, of which 23 replay the actual responses.

All 23 recorded layouts were accepted without a correction request and routed
their visible points to the expected camera's sampler with the original pixel
coordinates. The explicitly invisible front finger in step 0 stayed unavailable.
Synthetic sampler heights reached the controller context correctly. Malformed
coordinates, ambiguous aliases, wrong-arm views, missing fields and two failed
format attempts could not authorize closing; premature-close vetoes also passed.
The correction tests confirmed both requests used identical captured images
and no sampling occurred before complete validation. API failures and missing
stereo retained their distinct behavior and did not trigger format retries.

The first attempt in the preceding turn was blocked by `ResourceBusy` while
the Rokae driver held the control lease. The successful run above supersedes
that pending status. No hardware driver was started, stopped or commanded by
these tests, and no live model/API request was made. Resource status returned
to idle afterward. The previous 284-test and ROS load results remain historical
records of the receiver-isolation change.

Reproduction command, from Show-Harness:

```bash
python3 /home/evolabs/open_lerobot/opensource/linker_lerobot/scripts/ci_run.py --lock-timeout 20 -- \
  python3 /home/evolabs/open_lerobot/opensource/linker_lerobot/src/linker_lerobot/runtime_resources.py compute -- \
  /home/evolabs/miniconda3/envs/linker-lerobot/bin/python -m pytest -q \
  tests/test_depth_grounding.py tests/test_calibrated_depth.py tests/test_depth_preview.py \
  tests/test_stereo_transport.py tests/test_foundation_depth.py tests/test_visual_grasp_recovery.py \
  tests/test_grasp_verifier.py tests/test_view_guidance.py tests/test_frame_alignment.py \
  tests/test_linker_hand_feedback.py tests/test_linker_dual_motion.py tests/test_dual_motion_feedback.py \
  tests/test_dual_failed_cleanup.py tests/test_linker_motion_guard.py tests/test_subgoal_planner_retry.py \
  tests/test_real_runner_planning.py tests/test_dual_rotation.py \
  --junitxml=ghr_docs/calibration_20261203_134025/depth_grounding_regression_20261204.xml
```

This passing replay establishes format and point routing; it cannot
establish correct visual localization, measured depth or grasp success. The
rollout did not preserve the full stereo pairs needed to recompute its metric
height differences. A later hardware trial must check actual surface validity
and height evidence, not just the existence of a colored depth map.
