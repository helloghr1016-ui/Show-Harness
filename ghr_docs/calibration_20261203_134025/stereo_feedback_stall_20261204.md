# 2026-12-04 16:34:49 — stale right-arm feedback during initial observation

## Evidence

The matching run is `rollouts/real/Relay-CoT-dual/1204/task_0/16-34-49`.
Its summary reports zero steps and
`right arm: missing or stale feedback (> 0.5s)`. The traceback reaches the initial
`get_observation()` before `planner.plan()`, so this failure is before GPT's
grasp decision. The retained rig fault was null at the diagnostic snapshot.

Five retained `client_stall` events report validation waits of approximately
165, 190, 131, 149 and 160 ms, and executor heartbeat gaps of 75–113 ms.
The 97 ms gap corresponds to about 2170 ms of aggregate process CPU time;
the 113 ms gap corresponds to about 2263 ms. These are process-wide sums,
consistent with substantial parallel CPU activity. They are not an individual
thread profile and do not prove that one particular operation caused every gap.
The terminal's additional 451 ms warning was not in the retained 32-event buffer.

Inspection found six full-resolution raw-image subscriptions on the same
process-wide `Ros2Context` used by feedback and target validation. The depth
preview also added continuous image work without limiting the main OpenCV pool.
Both are concrete sources of contention. Prior 239-test and archived-model
preview validation did not include live raw ROS image reception, so those
results cannot establish feedback freshness under this load. A driver-side
contribution has not been ruled out by these logs alone.

## Code changes

- Raw stereo subscriptions and decoding now run in a separate Python process
  and ROS context. The robot process imports no ROS subscriber for these images.
- One fixed-size memory-mapped slot per camera holds a coherent pair. Nonblocking
  file locks and local thread locks protect both images and timestamps; readers
  return unavailable if busy, stale, repeated, invalid or if the receiver died.
- The receiver publishes at most 5 pairs/s/camera. This bounds image copies
  without changing driver settings, source resolution, eye selection, or the
  5 ms stereo skew check. Original source and monotonic receipt times survive
  transport; copying never makes an old frame appear new.
- The depth provider limits OpenCV to one CPU thread before hardware connection.
  The receiver also limits its native CPU pools. The existing isolated model
  worker and foreground measurement priority remain in use.
- Startup is bounded to 15 s; shutdown terminates/reaps the receiver and removes
  temporary slots. Linux parent death signals the receiver. Its PID/transport
  type are included in depth capture metadata.
- Arm feedback still must be at most 0.5 s old with the installed configuration.
  The exception now includes the observed age. No stale data is accepted as a
  valid robot pose and the guard timeout has not been increased.

New tests cover actual receiver subprocess lifecycle with fake ROS packages,
parent-process subscription isolation, exact pixel/timestamp transport, partial
write rejection, stale/future/skewed pairs, repeated-capture rejection, process
death, partial startup cleanup, missing-pair timeouts and OpenCV thread limiting.

## Validation status

After the operator stopped the driver, the resource status was confirmed idle.
The new regression suite passed through the CI and compute wrappers:
**284 passed in 2.09 s**, with no skips or failures. See
[stereo_receiver_regression_20261204.xml](stereo_receiver_regression_20261204.xml).
Ruff syntax/name/import checks, scoped formatting checks and tracked-diff
whitespace checks also passed. The earlier 239-test result predates this fix.

Regression command, from Show-Harness:

```bash
python3 /home/evolabs/open_lerobot/opensource/linker_lerobot/scripts/ci_run.py --lock-timeout 20 -- \
  python3 /home/evolabs/open_lerobot/opensource/linker_lerobot/src/linker_lerobot/runtime_resources.py compute -- \
  /home/evolabs/miniconda3/envs/linker-lerobot/bin/python -m pytest -q \
  tests/test_stereo_transport.py tests/test_depth_preview.py tests/test_foundation_depth.py \
  tests/test_calibrated_depth.py tests/test_visual_grasp_recovery.py tests/test_grasp_verifier.py \
  tests/test_linker_hand_feedback.py tests/test_view_guidance.py tests/test_frame_alignment.py \
  tests/test_linker_dual_motion.py tests/test_dual_motion_feedback.py tests/test_dual_failed_cleanup.py \
  tests/test_linker_motion_guard.py \
  --junitxml=ghr_docs/calibration_20261203_134025/stereo_receiver_regression_20261204.xml
```

## Isolated real-ROS load acceptance

The complete pipeline passed a **30.02 s** measured load run in the operator's
`linker-accept-13d7344-capture` environment. The CI wrapper enforced localhost
ROS domain 89; every mock topic used a fresh UUID namespace. No hardware driver,
SDK or GPT request was used. The source pixels were synchronized accepted
calibration-board archive pairs, with explicitly synthetic publication clocks.

Three independent mock camera processes continuously published six RGB8 streams:
chest 2592×1600 and each wrist 1920×1200. A fourth process published combined
arm feedback and two hand feedback streams at 100 Hz each. In the consumer,
four filtered device caches shared the real `Ros2Context`; production stereo
reception ran in the new isolated child. The real FoundationStereo model,
three-camera background preview, dummy SDL rendering and one foreground depth
measurement ran concurrently. Capture was also exercised about once per second.

| Measurement | Observed result |
| --- | --- |
| Raw publication rate per eye | 29.95–30.00 Hz |
| Feedback publication / reception | approximately 100 Hz for every source / device |
| Maximum right-arm receipt age | 27.85 ms; p99 9.95 ms |
| Maximum feedback age across all four devices | 27.85 ms |
| Maximum age measured from mock publication timestamp | 28.24 ms |
| Maximum ROS executor heartbeat gap | 19.65 ms |
| Feedback monitor sampling gap | p99 3.14 ms; maximum 20.68 ms |
| Complete fresh three-camera captures | 29 / 29 |
| Chest / left wrist / right wrist depth updates | 17 / 18 / 16 |
| Dummy display rendering | 12.01 Hz |
| Foreground depth call, including shared-model wait | 0.644 s |

All acceptance checks passed, including receipt and source ages below 200 ms
(stricter than the unchanged 500 ms runtime feedback limit). Raw publication
rate is not a claim that the consumer processes every image: subscriptions and
the shared slots intentionally retain only the latest available pair.
The preview had valid depth pixels in all three views and no error in the final
snapshot. Model initialization took 6.39 s; per-pair computation ranged from
0.472 s to 2.063 s including cold inference. Preview cadence is still subject
to model load, and is not 30 FPS.

The script and complete measurements are retained in
[validate_stereo_ros_load.py](validate_stereo_ros_load.py) and
[stereo_ros_load_20261204.json](stereo_ros_load_20261204.json).
The first load run reached its checks but failed while serializing a NumPy
boolean in the new reporting script. After converting that result to a Python
boolean, the recorded run above completed successfully; production code did
not require another change. A first launch using the lightweight unit-test
environment lacked the installed Linker ROS package and stopped before ROS
startup; the acceptance run used the actual capture environment.

Reproduction command, from Show-Harness:

```bash
source /opt/ros/jazzy/setup.bash
python3 /home/evolabs/open_lerobot/opensource/linker_lerobot/scripts/ci_run.py --lock-timeout 20 -- \
  python3 /home/evolabs/open_lerobot/opensource/linker_lerobot/src/linker_lerobot/runtime_resources.py compute -- \
  /home/evolabs/miniconda3/envs/linker-accept-13d7344-capture/bin/python \
  ghr_docs/calibration_20261203_134025/validate_stereo_ros_load.py \
  --seconds 30 --image-hz 30 \
  --output ghr_docs/calibration_20261203_134025/stereo_ros_load_recheck.json
```

Cleanup checks confirmed all mock publishers, receiver and model processes
were reaped, preview and monitor threads stopped, shared slots removed and ROS
context released. A subsequent process scan found no receiver/model/load-test
workers, and resource status returned to idle.

These results establish feedback freshness under the measured isolated load.
They do not prove that every earlier stall had the same cause, or validate the
physical driver, target-validation service/SDK chain, real display, or durian
grasping. The next operator-run hardware trial should use the existing depth
entry point with the display enabled; subprocess startup is automatic. Check
the new rollout's `capture_transport` metadata and feedback diagnostics if a
problem recurs. The 0.5 s arm feedback guard remains in force.
