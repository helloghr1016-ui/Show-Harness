# Separate initial poses for pick/place

`configs/robot_linker_pick_place.yaml` requires the local layer
`configs/site/linker_pick_place.yaml`. Its `linker.station_dir` points to a
task-specific directory containing `left_initial_pose.json` and
`right_initial_pose.json`. The hardware preset, hand gestures and calibration
continue to come from `configs/site/linker.yaml`.

Initialize that directory with independent copies of the station's existing
left/right pose files. The required config layer and pose files prevent a missing
task directory from silently falling back to the folding station's initial poses.
The ordinary `robot_linker.yaml` folding config still reads the station files.

To replace the right task pose, finish the rollout, position the arm and hand,
end dragging and keep them stationary. In the configured capture environment and
ROS domain, use explicit input and output paths:

```bash
linker-lerobot-initial-pose save \
  --config /path/to/folding-station/preset.json \
  --file /path/to/task-poses/show-harness-pick-place/right_initial_pose.json \
  --overwrite
```

`--config` reads the existing hardware description; `--file` selects the independent
output. This command records measured joints and does not restore a pose. Without
`--station` or `--session-url`, it does not delegate saving to the web Session's
station file. The web UI's normal “update initial pose” operation still writes
the connected station's file, so it is not the task-specific save command.

The CLI above only saves the right side. The left task pose remains its independent
copy until separately recorded. Restart the pick/place rollout with
`configs/robot_linker_pick_place.yaml` to load the new task pose.

## Left-only durian trial

Use the dedicated profile when the right hand is unavailable or awaiting calibration:

```bash
python scripts/run_real_dual.py --mode B \
  --robot-config configs/robot_linker_durian_left.yaml
```

This profile uses the **left** hand's recorded `named_pose:grasp_durian`, with
calibrated depth, verification lifts and independent retention checks. It runs
GRASP, LIFT, MOVE, PLACE, RELEASE and RETREAT. It disables `ADAPTIVE_GRASP` to retain
the recorded-grasp workflow. For object-specific left-hand planning, use
`configs/robot_linker_durian_left_adaptive.yaml` instead; see the
[adaptive skill integration](linkergrasp_skill.md).

`linker.active_sides: [left]` selects only the left arm and hand backends before
the hardware client is constructed. Startup opening, BEGIN, stage execution and
successful cleanup affect only the selected side. The disabled right side is
not automatically parked; position it clear of the workspace beforehand. It has
no command publishers or recovery clients in this process, and no right joint
feedback, right BEGIN pose or right hand-floor calibration is required. Plans
that assign work to it are rejected and execution filters out its actions,
including operator overrides. Its observation is marked DISABLED with no measured
pose. This setting currently requires unified mode B.

The existing three-camera display and stereo capture remain in use; keep the
camera streams available. Grasp localization uses the acting left wrist and
front camera. Left hand geometry, mounting, table height and the relevant camera
calibration must remain valid. Replacing the right hand does not itself change
those left-side measurements. A replacement right hand must be checked and
calibrated before restoring a profile that enables right-side control.

The left profile reads `left_initial_pose.json` from the configured pick/place
task directory and `grasp_durian` from the left pose library. It does not overwrite
station poses, calibration, or the existing right adaptive profile.
