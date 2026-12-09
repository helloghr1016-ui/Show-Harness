#!/usr/bin/env python3
"""Operator checks for the linker rig before the first zero-shot rollout.

    # print both TCP poses -- no motion. Poses are in the station TORSO/WORLD frame
    # (z up; the arm base frames are NOT z-up and are aligned automatically).
    python scripts/linker/rig_check.py pose

    # move ONE arm by one atomic word (default 1 cm) and print the measured displacement,
    # to verify the MV_* axes in configs/primitives_linker.yaml
    python scripts/linker/rig_check.py jog --side left --token MV_UP

    # list the hand primitives and the configured gesture words / run one on one hand
    python scripts/linker/rig_check.py gesture --list
    python scripts/linker/rig_check.py gesture --side right --token HAND_PINCH

    # preview the FK hand-guard floors of every configured primitive (no motion)
    python scripts/linker/rig_check.py floors --side right

    # guided touch calibration of hand.floor.<side>.table_z_m (interactive, moves down)
    python scripts/linker/rig_check.py calibrate --side right --tokens HAND_OPEN,HAND_PINCH,HAND_FIST

    # ...or touch the table yourself (HMI / teleop), release the HMI, then record the
    # contact WITHOUT moving the robot. Repeat in another hand pose / wrist orientation
    # for a consistency check; ``--reset-contacts`` archives this installation's records.
    # ``--write`` stores the mean of the recorded contacts into the site config.
    python scripts/linker/rig_check.py calibrate --side right --record --label open_hmi --write

    # accept a directly measured horizontal tabletop height (no hardware connection)
    # in the aligned world frame; bind it to the configured hand model and mount
    python scripts/linker/rig_check.py set-table --side right --table-z -0.41547

Every command that moves hardware asks for confirmation first (``--yes`` skips it).
``--mock-robot`` runs against linker_lerobot's mock backends. The station's arm, hand and
camera nodes must already be running for a real run; this script never starts them.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import select
import sys
import tempfile
import termios
import time
import tty
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.config import load_yaml
from core.launch import linker_dual_session_config
from core.linker.dual_session import SIDES, DualLinkerSession
from core.linker.hand_kinematics import (
    HandKinematics,
    floor_clearance_m,
    hand_floor_entry,
    hand_table_calibration_error,
    hand_table_identity,
    primitive_joint_trajectory,
    quaternion_to_matrix,
)
from plugins.gesture import GesturePlugin
from core.linker.linker_interface import LinkerRig

# A jog moves at most this far per call; there is no z floor yet when this runs.
MAX_JOG_M = 0.03


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Linker rig checks: pose, jog, gesture.")
    p.add_argument("--robot-config", default=str(ROOT / "configs" / "robot_linker.yaml"))
    p.add_argument("--primitives-config", default=str(ROOT / "configs" / "primitives_linker.yaml"))
    p.add_argument("--mock-robot", action="store_true", help="Use linker_lerobot's mock arms and hands.")
    p.add_argument("--yes", action="store_true", help="Do not ask before moving.")
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("pose", help="Print both TCP poses (no motion).")
    jog = sub.add_parser("jog", help="Move one arm by one MV_* word.")
    jog.add_argument("--side", required=True, choices=list(SIDES))
    jog.add_argument("--token", required=True, help="MV_FWD / MV_BACK / MV_LEFT / MV_RIGHT / MV_UP / MV_DOWN")
    jog.add_argument("--step-m", type=float, default=0.01)
    jog.add_argument(
        "--free",
        action="store_true",
        help="Disable the FK hand guard for THIS jog (for a touch-down calibration descent; "
        "the guard would otherwise stop the hand above the table)",
    )
    gesture = sub.add_parser("gesture", help="List or run hand gestures.")
    gesture.add_argument("--list", action="store_true", help="Print primitives and gesture words, then exit.")
    gesture.add_argument("--side", choices=list(SIDES))
    what = gesture.add_mutually_exclusive_group()
    what.add_argument("--token", help="A configured HAND_* word.")
    what.add_argument("--primitive", help="A raw primitive name or named_pose:<name>.")
    floors = sub.add_parser(
        "floors", help="Preview the FK hand-guard floors per hand pose (no motion, no connection)."
    )
    floors.add_argument("--side", required=True, choices=list(SIDES))
    floors.add_argument(
        "--tokens", help="Comma-separated HAND_* words or primitive names (default: all configured)"
    )
    calibrate = sub.add_parser(
        "calibrate", help="Guided touch calibration of hand.floor.<side>.table_z_m."
    )
    calibrate.add_argument("--side", required=True, choices=list(SIDES))
    calibrate.add_argument(
        "--tokens",
        default="HAND_OPEN,HAND_PINCH,HAND_FIST",
        help="Comma-separated HAND_* words or primitive names to touch down in",
    )
    calibrate.add_argument("--step-m", type=float, default=0.002, help="Descent step (m)")
    calibrate.add_argument(
        "--max-descent-m", type=float, default=0.12, help="Give up after this much descent"
    )
    calibrate.add_argument("--retreat-m", type=float, default=0.03, help="Retreat after a contact")
    calibrate.add_argument(
        "--record",
        action="store_true",
        help="Record a MANUAL contact (you move the arm yourself, e.g. in the HMI) and "
        "compute the table height from the current pose; the robot does NOT move here.",
    )
    calibrate.add_argument("--label", default="manual", help="Label for a recorded contact")
    calibrate.add_argument(
        "--reset-contacts", action="store_true", help="Archive this installation's contacts and start fresh"
    )
    calibrate.add_argument(
        "--write",
        action="store_true",
        help="Write the mean of the stored contacts into the site config "
        "(archive stale contacts with --reset-contacts first)",
    )
    default_site = str(ROOT / "configs" / "site" / "linker.yaml")
    calibrate.add_argument("--site-config", default=default_site)
    set_table = sub.add_parser(
        "set-table", help="Accept a measured horizontal tabletop height and bind it to the current hand mount."
    )
    set_table.add_argument("--side", required=True, choices=list(SIDES))
    set_table.add_argument(
        "--table-z",
        type=float,
        required=True,
        help="Tabletop height in the aligned world frame (m; negative below the torso origin)",
    )
    set_table.add_argument("--site-config", default=default_site)
    set_table.add_argument("--dry-run", action="store_true", help="Print the change only")
    args = p.parse_args()
    args.mock_cameras = True  # the checks read no images
    return args


def confirm(args: argparse.Namespace, what: str) -> None:
    if args.yes or args.mock_robot:
        return
    answer = input(f"About to {what} on the REAL robot. Hand on the e-stop? Type 'yes' to continue: ")
    if answer.strip().lower() != "yes":
        sys.exit("aborted")


def fmt_pose(pose: np.ndarray) -> str:
    x, y, z = pose[:3]
    return f"xyz = [{x:+.4f}, {y:+.4f}, {z:+.4f}] m   quat(xyzw) = {np.round(pose[3:], 4).tolist()}"


def cmd_pose(session: DualLinkerSession) -> None:
    for side in SIDES:
        view = session.robots[side]
        width = float(view.get_gripper_position()[0])
        print(f"{side.upper():<5} {fmt_pose(view.get_ee_pose())}   hand pseudo-width {width * 1000:.0f} mm")
    for side in SIDES:
        view = session.robots[side]
        guard = view.hand_guard_description()
        if not guard:
            continue
        lowest = session.rig.lowest_hand_point_z(side)
        floor = view.z_floor_for(view.get_ee_pose())
        print(
            f"{side.upper():<5} lowest hand point z = {lowest:+.4f} m   "
            f"current floor = {floor:+.4f} m\n      {guard}"
        )
    print(
        "TCP poses are in the station TORSO/WORLD frame (z up), aligned from each arm's "
        "own base frame (left base z = +world-y, right base z = -world-y)."
    )
    print(
        "Without hand.floor.<side>, a hand resting on the tabletop gives its z for "
        "arms.<side>.z_floor_m; prefer the FK hand guard: "
        "scripts/linker/rig_check.py calibrate --side <side>"
    )


def cmd_jog(session: DualLinkerSession, args: argparse.Namespace) -> None:
    prims = load_yaml(args.primitives_config).get("atomic_primitives", {}) or {}
    token = args.token.upper()
    if token not in prims or not token.startswith("MV_"):
        sys.exit(f"{token!r} is not an MV_* word of {args.primitives_config}")
    if not 0.0 < args.step_m <= MAX_JOG_M:
        sys.exit(f"--step-m must be in (0, {MAX_JOG_M}]")
    direction = np.asarray(prims[token], dtype=float)
    direction /= max(float(np.linalg.norm(direction)), 1e-9)
    rig, view = session.rig, session.robots[args.side]
    before = view.get_ee_pose()
    target = before.copy()
    target[:3] += direction * args.step_m
    confirm(args, f"move the {args.side} arm {args.step_m * 100:.1f} cm along {direction.tolist()} ({token})")
    if not rig.set_ee_target(args.side, target):
        sys.exit("IK rejected the setpoint; the arm did not move")
    reached = rig.wait_arm_reached(args.side, 0.005, 5.0)
    after = view.get_ee_pose()
    delta = after[:3] - before[:3]
    print(f"{token} on {args.side}: commanded {np.round(direction * args.step_m, 4).tolist()} m, "
          f"measured {np.round(delta, 4).tolist()} m" + ("" if reached else "  [did not fully arrive]"))
    print("Compare the measured direction with what you saw. A mirrored axis is fixed in "
          "primitives_linker.yaml (or per arm under arms.<side>.atomic_primitives).")


def _run_checked_gesture(session: DualLinkerSession, side: str, primitive: str) -> bool:
    """Report measured completion; execute_gesture's bool also accepts settle timeouts."""
    view = session.robots[side]
    ok = view.execute_gesture(primitive)
    feedback = view.hand_feedback()
    status = feedback.get("hand_action_status", "unknown")
    matches = feedback.get("hand_primitive") == primitive
    settled = bool(ok and matches and status == "completed")
    label = "settled" if settled else f"did NOT settle (hand_action_status={status})"
    if not matches:
        label += f"; feedback is for {feedback.get('hand_primitive')!r}"
    print(f"{side} hand -> {primitive}: {label}")
    try:
        target = np.asarray(session.rig.hand_target(side), dtype=float)
        measured = np.asarray(session.rig.hand_q(side), dtype=float)
        names = session.rig.robot.hands[side].joint_names
        if (target.shape != (len(names),) or measured.shape != target.shape
                or not np.isfinite([target, measured]).all()):
            raise ValueError("invalid hand target/feedback dimensions or values")
        print(f"  {'joint':<24} {'target rad':>12} {'measured rad':>14} {'error rad':>12}")
        for name, goal, actual in zip(names, target, measured):
            print(f"  {name:<24} {goal:12.4f} {actual:14.4f} {abs(goal - actual):12.4f}")
        print("  target = primitive target before backend step/limit clamping")
    except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
        print(f"  joint diagnostics unavailable: {exc}")
    return settled


def cmd_gesture(session: DualLinkerSession, args: argparse.Namespace, plugin: GesturePlugin) -> None:
    if args.token:
        spec = plugin.spec(args.token.upper())
        name = spec.primitive
    else:
        name = args.primitive
    confirm(args, f"run hand primitive {name!r} on the {args.side} hand")
    if not _run_checked_gesture(session, args.side, name):
        raise SystemExit(1)


def _ensure_pose_dir(robot_cfg: dict) -> None:
    pose_dir = (robot_cfg.get("linker", {}) or {}).get("pose_dir")
    if not os.environ.get("HAND_GESTURE_POSE_DIR", "").strip() and pose_dir:
        os.environ["HAND_GESTURE_POSE_DIR"] = str(Path(pose_dir).expanduser().absolute())


def _tokens_to_primitives(plugin: GesturePlugin, tokens: str) -> list[str]:
    primitives = []
    for raw in (tokens or "").split(","):
        token = raw.strip()
        if not token:
            continue
        if token.upper().startswith("HAND_") and not plugin.is_gesture(token):
            raise ValueError(f"{token!r} is not a configured gesture; use a configured HAND_* word "
                             "or a primitive name such as open, pinch or fist")
        primitives.append(plugin.spec(token).primitive if plugin.is_gesture(token) else token)
    return list(dict.fromkeys(primitives))


def _resolve_primitives(plugin: GesturePlugin, robot_cfg: dict, tokens: str | None) -> list[str]:
    if tokens:
        return _tokens_to_primitives(plugin, tokens)
    hand = robot_cfg.get("hand", {}) or {}
    primitives = [str(hand.get("grasp_gesture", "pinch")), str(hand.get("release_gesture", "open"))]
    primitives += [plugin.spec(token).primitive for token in plugin.action_tokens()]
    return list(dict.fromkeys(primitives))


def _hand_kinematics_for(robot_cfg: dict, side: str) -> tuple[HandKinematics, dict]:
    entry = hand_floor_entry(robot_cfg, side)
    if entry is None:
        sys.exit(f"hand.floor.{side} is not configured (configs/site/linker.yaml)")
    urdf = entry.get("urdf")
    if not urdf:
        sys.exit(f"hand.floor.{side}.urdf is not set (configs/site/linker.yaml)")
    try:
        kinematics = HandKinematics(
            urdf,
            mount_xyz=entry.get("mount_xyz") or (0.0, 0.0, 0.0),
            mount_rpy=entry.get("mount_rpy") or (0.0, 0.0, 0.0),
        )
    except Exception as exc:  # noqa: BLE001
        sys.exit(f"cannot load the {side} hand model: {exc}")
    return kinematics, entry


def _section(title: str) -> None:
    print(f"\n─── {title} " + "─" * max(4, 66 - len(title)))


def _columns(names: list[str], ncols: int = 3, width: int = 30) -> None:
    for i in range(0, len(names), ncols):
        print("  " + "".join(f"{n:<{width}}" for n in names[i : i + ncols]).rstrip())


def list_gestures(robot_cfg: dict, plugin: GesturePlugin, config_path: str) -> None:
    from linker_lerobot.hands.primitive_runner import HandPrimitiveRunner

    model = (robot_cfg.get("hand", {}) or {}).get("model", "o6")
    supported = sorted(set(HandPrimitiveRunner(model, "right", 50.0).supported()) - {"named_pose"})
    sensing = [n for n in supported if n.endswith(("_by_vision", "_by_force"))]
    basic = [n for n in supported if n not in sensing]

    _section(f"{model} primitives   ->  primitive: <name>")
    _columns(basic)
    print("\n  needs extra vision / force input:")
    _columns(sensing)

    _ensure_pose_dir(robot_cfg)
    from linker_lerobot.hands import poses

    _section("recorded hand poses   ->  primitive: named_pose:<name>")
    recorded: dict[str, set[str]] = {}
    for side in SIDES:
        try:
            recorded[side] = set(poses.load_library(model, side)["entries"])
        except Exception as exc:  # a missing library should not hide the rest of the list
            print(f"  {side} hand: cannot read pose library: {exc}")
    readable = [side for side in SIDES if side in recorded]
    names = sorted(set().union(*recorded.values())) if recorded else []
    if names:
        print(f"  {'name':<28}" + "".join(f"{side:<8}" for side in readable))
        for name in names:
            marks = "".join(f"{'yes' if name in recorded[side] else '-':<8}" for side in readable)
            print(f"  {name:<28}{marks}")
        print("  (a gesture word runs on both hands, so use a pose recorded on both)")
    elif recorded:
        print("  (none recorded)")

    path = Path(config_path).expanduser().absolute()
    shown = path.relative_to(ROOT) if path.is_relative_to(ROOT) else path
    _section(f"configured gesture words   ->  gestures: in {shown}")
    tokens = plugin.action_tokens()
    if not tokens:
        print("  (none configured)")
        return
    print(f"  {'word':<14}{'primitive':<28}{'after':<8}hint")
    for token in tokens:
        spec = plugin.spec(token)
        print(f"  {token:<14}{spec.primitive:<28}{'holds' if spec.closes else 'frees':<8}{spec.hint}")
    print("  (holds = counts as grasping afterwards, like GRASP; frees = like RELEASE)")


def list_floors(robot_cfg: dict, plugin: GesturePlugin, args: argparse.Namespace) -> None:
    """Offline preview: how far each hand pose reaches below the TCP, per side."""
    side = args.side
    kinematics, entry = _hand_kinematics_for(robot_cfg, side)
    model = str((robot_cfg.get("hand", {}) or {}).get("model", "o6"))
    _ensure_pose_dir(robot_cfg)
    from linker_lerobot.hands.primitive_runner import HandPrimitiveRunner
    from linker_lerobot.robots.hand import joint_tables

    names = joint_tables.joint_names(joint_tables.canonical_model(model), side)
    runner = HandPrimitiveRunner(model, side, 50.0, joint_names=names)
    start_q = joint_tables.open_position(model, side)
    calibration_error = hand_table_calibration_error(entry)
    table = entry.get("table_z_m") if calibration_error is None else None
    clearance = floor_clearance_m(robot_cfg)
    primitives = _resolve_primitives(plugin, robot_cfg, args.tokens)
    supported = set(runner.supported())
    for primitive in primitives:
        if not primitive.startswith("named_pose:") and primitive not in supported:
            raise ValueError(f"hand primitive {primitive!r} is not supported by the {side} hand; "
                             f"supported: {sorted(supported)} or named_pose:<recorded pose>")
    entries = None

    _section(f"{side} hand floor preview (hand +Z assumed straight down, mount applied)")
    mount_xyz = [float(v) for v in (entry.get("mount_xyz") or (0.0, 0.0, 0.0))]
    mount_rpy = [float(v) for v in (entry.get("mount_rpy") or (0.0, 0.0, 0.0))]
    print(f"  urdf {entry.get('urdf')}")
    print(f"  mount_xyz {mount_xyz}  mount_rpy {mount_rpy}")
    print(
        f"  {'primitive':<24}{'settled drop':<16}{'max along gesture':<22}TCP floor (settled)"
    )
    for primitive in primitives:
        pose_entry = None
        if primitive.startswith("named_pose:"):
            if entries is None:
                from linker_lerobot.hands import poses

                entries = poses.load_library(model, side)["entries"]
            name = primitive.split(":", 1)[1]
            if name not in entries:
                print(f"  {primitive:<24}  (not recorded for the {side} hand)")
                continue
            pose_entry = entries[name]
        try:
            positions = primitive_joint_trajectory(
                model, side, primitive, start_q, runner=runner, pose_entry=pose_entry
            )
        except Exception as exc:  # noqa: BLE001
            print(f"  {primitive:<24}  cannot preview: {exc}")
            continue
        drops = [kinematics.drop_hand_down(q) for q in positions]
        settled, worst = drops[-1], max(drops)
        floor_txt = (
            f"{float(table) + clearance + settled:.4f} m" if table is not None else "-"
        )
        print(
            f"  {primitive:<24}{settled:.4f} m{'':<6}{worst:.4f} m{'':<10}{floor_txt}"
        )

    if calibration_error:
        print(f"\n  {calibration_error}; normal robot connections are blocked.")
        print(f"  measured height: python scripts/linker/rig_check.py set-table --side {side} "
              "--table-z <world-height-m>")
        print(f"  manual calibration: python scripts/linker/rig_check.py calibrate --side {side} --record")
    elif table is None:
        print(f"\n  table_z_m is not calibrated -> the guard is OFF for the {side} hand.")
        print(f"  calibrate: python scripts/linker/rig_check.py calibrate --side {side}")
    else:
        print(
            f"\n  table {float(table):.4f} m + {clearance * 1000:.1f} mm clearance "
            f"(hand.floor.{side}.table_z_m)"
        )
    print("  settled drop = the pose the primitive ends in (the runtime floor at that hand pose).")
    print("  max along gesture = the lift the arm needs BEFORE the reshape when the hand starts")
    print("  from the open pose (what the runtime pre-lift check uses; opening a fist is the")
    print("  deep case). This preview assumes the hand's +Z points straight down; the runtime")
    print("  floor uses the ACTUAL wrist orientation and stays correct when the wrist rolls/tilts.")


class _KeyPoller:
    """Non-blocking single-key reader (cbreak) for the calibration descent."""

    def __enter__(self) -> "_KeyPoller":
        if not sys.stdin.isatty():
            raise RuntimeError(
                "calibrate needs an interactive terminal: press ENTER/SPACE at the first "
                "fingertip contact, q to stop"
            )
        self._fd = sys.stdin.fileno()
        self._saved = termios.tcgetattr(self._fd)
        tty.setcbreak(self._fd)
        return self

    def poll(self) -> str | None:
        ready, _, _ = select.select([sys.stdin], [], [], 0)
        if not ready:
            return None
        return sys.stdin.read(1)

    def __exit__(self, exc_type, exc, tb) -> None:
        termios.tcsetattr(self._fd, termios.TCSADRAIN, self._saved)


def _descend_until_contact(
    rig: Any, side: str, step_m: float, max_m: float, poller: _KeyPoller
) -> float | None:
    """Step the TCP down until the operator presses ENTER/SPACE; return TCP z at contact."""
    descended = 0.0
    while descended < max_m:
        target = rig.ee_pose(side)
        target[2] -= step_m
        if not rig.set_ee_target(side, target):
            print("\n  IK rejected the downward setpoint; stopping")
            return None
        rig.wait_arm_reached(side, 0.01, 2.0)
        descended += step_m
        z = float(rig.ee_pose(side)[2])
        print(
            f"\r  TCP z = {z:+.4f} m   (descended {descended * 1000:5.1f} mm)   ",
            end="",
            flush=True,
        )
        key = poller.poll()
        if key in ("\r", "\n", " "):
            print("\n  contact recorded")
            return z
        if key is not None and key.lower() in ("q", "\x03", "\x1b"):
            print("\n  aborted by the operator")
            return None
        time.sleep(0.05)
    print(f"\n  reached {max_m * 1000:.0f} mm without a contact marker; stopping")
    return None


def _retreat(rig: Any, side: str, distance: float) -> None:
    target = rig.ee_pose(side)
    target[2] += float(distance)
    if rig.set_ee_target(side, target):
        rig.wait_arm_reached(side, 0.01, 3.0)


def _report_calibration(
    side: str,
    entry: dict,
    kinematics: HandKinematics,
    contacts: list[tuple[str, np.ndarray, np.ndarray]],
    clearance: float,
) -> Optional[float]:
    if not contacts:
        print("\nNo contact was recorded; hand.floor.%s.table_z_m unchanged." % side)
        return None
    _section(f"{side} hand: {len(contacts)} contact(s)")
    print(f"  {'primitive':<24}{'TCP z at contact':>18}{'table estimate':>18}")
    estimates, rows, rhs = [], [], []
    for primitive, pose, q in contacts:
        lowest = kinematics.lowest_z(pose, q)
        estimates.append(lowest)
        point = kinematics.support_point_hand(pose, q)
        r3 = quaternion_to_matrix(pose[3:])[2, :]
        rotated = kinematics.mount_rotation @ point
        rows.append(np.concatenate([r3, [-1.0]]))
        rhs.append(-(float(pose[2]) + float(r3 @ rotated)))
        print(f"  {primitive:<24}{float(pose[2]):>18.4f}{lowest:>18.4f}")

    values = np.asarray(estimates, dtype=float)
    table = float(values.mean())
    spread = float(values.max() - values.min())
    print(f"  table_z_m = {table:.4f} m   (spread {spread * 1000:.1f} mm across contacts)")
    if spread > 0.005:
        print("  WARNING: contacts disagree by more than 5 mm. Check mount_xyz/mount_rpy, that the")
        print("           URDF is the model for THIS side, and that every touch was on bare table.")
        print("  Table calibration will not be written from inconsistent contacts.")
        return None

    rows_arr, rhs_arr = np.asarray(rows, dtype=float), np.asarray(rhs, dtype=float)
    rank = int(np.linalg.matrix_rank(rows_arr, tol=1e-3))
    if rank >= 4:
        solution, *_ = np.linalg.lstsq(rows_arr, rhs_arr, rcond=None)
        print(
            "  contacts span several wrist orientations -> fitted mount_xyz = "
            f"{np.round(solution[:3], 4).tolist()}, table_z_m = {solution[3]:.4f}"
        )
        print("  (only use the fitted mount when the touches really did vary the wrist orientation)")
    else:
        print("  mount_xyz is NOT identifiable from touches at one wrist orientation: measure the")
        print("  TCP -> hand-base adapter mechanically and keep mount_xyz/mount_rpy below.")

    mount_xyz = [float(v) for v in (entry.get("mount_xyz") or (0.0, 0.0, 0.0))]
    mount_rpy = [float(v) for v in (entry.get("mount_rpy") or (0.0, 0.0, 0.0))]
    urdf = entry.get("urdf")
    print("\nMerge under the EXISTING top-level `hand:` block of configs/site/linker.yaml")
    print("(do NOT add a second `hand:` key: YAML keeps only the last one and would drop")
    print("the other side and floor_clearance_m):")
    print("  floor:")
    print(f"    {side}:")
    print(f"      urdf: {urdf}")
    print(f"      mount_xyz: {mount_xyz}")
    print(f"      mount_rpy: {mount_rpy}")
    print(f"      table_z_m: {table:.5f}")
    print(f"  # floor_clearance_m stays as configured (currently {clearance * 1000:.1f} mm)")
    print("  (or write it automatically: --write / `set-table --side ... --table-z ...`)")
    return table


def _contacts_path(side: str) -> Path:
    return Path(tempfile.gettempdir()) / f"show_harness_rig_contacts_{os.getuid()}_{side}.json"


def update_table_z(
    site_config: str | Path, side: str, value: float, *, dry_run: bool = False,
    calibration_entry: Optional[dict] = None,
    calibration_method: str = "manual_contact",
) -> tuple[Optional[float], float]:
    """Replace ``hand.floor.<side>.table_z_m`` in a site YAML file, keeping comments.

    Line-based on purpose: a PyYAML round trip would drop the operator's comments.
    Locates the top-level ``hand:`` block, its ``floor:`` mapping, the ``<side>:`` entry
    and the ``table_z_m:`` key by indentation. If explicit calibration tracking is
    configured, binds the accepted measurement to the URDF/mount in the same atomic write.
    A scalar-only update leaves that installation pending. Returns
    ``(old_value_or_None, new_value)``.
    """
    path = Path(site_config).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"site config not found: {path}")
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    if not np.isfinite(value):
        raise ValueError("table height must be finite")
    entry = hand_floor_entry(yaml.safe_load("".join(lines)), side)
    tracked = entry is not None and "table_calibration" in entry
    binding = None
    if tracked and calibration_entry is not None:
        identity = hand_table_identity(entry)
        if identity != hand_table_identity(calibration_entry):
            raise ValueError("site hand mount changed since the measurement was prepared")
        binding = {**identity, "table_z_m": round(float(value), 5),
                   "method": calibration_method, "frame": "world-z-up"}

    def indent_of(line: str) -> int:
        return len(line) - len(line.lstrip(" "))

    def find_line(start: int, stop: int, predicate, indent: int) -> Optional[int]:
        for index in range(start, stop):
            text = lines[index].strip()
            if not text or text.startswith("#"):
                continue
            if indent_of(lines[index]) < indent:
                return None
            if indent_of(lines[index]) == indent and predicate(text):
                return index
        return None

    hand = find_line(0, len(lines), lambda s: s == "hand:", 0)
    if hand is None:
        raise ValueError(f"{path}: no top-level 'hand:' block")
    hand_end = len(lines)
    for index in range(hand + 1, len(lines)):
        text = lines[index].strip()
        if text and not text.startswith("#") and indent_of(lines[index]) == 0:
            hand_end = index
            break
    hand_indent = indent_of(lines[hand])
    floor = find_line(hand + 1, hand_end, lambda s: s == "floor:", hand_indent + 2)
    if floor is None:
        raise ValueError(f"{path}: hand.floor: block not found")
    floor_indent = indent_of(lines[floor])
    side_line = find_line(
        floor + 1, hand_end, lambda s: s == f"{side}:", floor_indent + 2
    )
    if side_line is None:
        raise ValueError(f"{path}: hand.floor.{side}: block not found (add it from the example)")
    side_indent = indent_of(lines[side_line])
    table_line = None
    for index in range(side_line + 1, hand_end):
        text = lines[index].strip()
        if not text or text.startswith("#"):
            continue
        if indent_of(lines[index]) <= side_indent:
            break
        if indent_of(lines[index]) == side_indent + 2 and text.startswith("table_z_m:"):
            table_line = index
            break
    if table_line is None:
        raise ValueError(f"{path}: hand.floor.{side}.table_z_m not found")
    match = re.match(r"^(\s*table_z_m:\s*)([^#\n]*?)(\s*#.*)?$", lines[table_line].rstrip("\n"))
    if match is None:
        raise ValueError(f"{path}: cannot parse the table_z_m line")
    try:
        old: Optional[float] = float(match.group(2).strip())
    except ValueError:
        old = None
    if not dry_run:
        lines[table_line] = f"{match.group(1)}{float(value):.5f}{match.group(3) or ''}\n"
        if tracked:
            binding_line = None
            side_end = hand_end
            for index in range(side_line + 1, hand_end):
                text = lines[index].strip()
                if not text or text.startswith("#"):
                    continue
                if indent_of(lines[index]) <= side_indent:
                    side_end = index
                    break
                if indent_of(lines[index]) == side_indent + 2 and text.startswith("table_calibration:"):
                    binding_line = index
            replacement = " " * (side_indent + 2) + "table_calibration: " + json.dumps(binding) + "\n"
            if binding_line is None:
                lines.insert(side_end, replacement)
            else:
                end = binding_line + 1
                while end < side_end and (not lines[end].strip()
                                         or indent_of(lines[end]) > side_indent + 2):
                    end += 1
                lines[binding_line:end] = [replacement]
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text("".join(lines), encoding="utf-8")
        temporary.replace(path)
    return old, float(value)


def cmd_set_table(args: argparse.Namespace) -> None:
    try:
        site = yaml.safe_load(Path(args.site_config).expanduser().read_text(encoding="utf-8"))
        if not isinstance(site, dict):
            raise ValueError("site config must be a YAML mapping")
        entry = hand_floor_entry(site, args.side)
        if entry is None:
            raise ValueError(f"hand.floor.{args.side} is not configured")
        old, new = update_table_z(
            args.site_config, args.side, args.table_z, dry_run=args.dry_run,
            calibration_entry=entry, calibration_method="measured_height",
        )
    except (OSError, ValueError, yaml.YAMLError) as exc:
        sys.exit(f"cannot update {args.site_config}: {exc}")
    old_text = "null" if old is None else f"{old:.5f}"
    verb = "would set" if args.dry_run else "set"
    print(f"{verb} hand.floor.{args.side}.table_z_m: {old_text} -> {new:.5f}  ({args.site_config})")
    print("measurement: horizontal tabletop in the aligned world frame (z up)")
    if not args.dry_run:
        print("the next Show-Harness connection reloads the site config")
        print("tracked installations are bound to the configured hand model and mount; contact sampling is optional")


def _write_table(args: argparse.Namespace, side: str, value: float, entry: dict) -> None:
    try:
        old, new = update_table_z(args.site_config, side, value, calibration_entry=entry)
    except (OSError, ValueError) as exc:
        print(f"[rig_check] could not write {args.site_config}: {exc}")
        return
    old_text = "null" if old is None else f"{old:.5f}"
    print(
        f"[rig_check] updated hand.floor.{side}.table_z_m: {old_text} -> {new:.5f} "
        f"in {args.site_config}"
    )


_CONTACTS_FRAME = "world-z-up"


def _bound_contacts_path(side: str, identity: dict) -> Path:
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:16]
    return _contacts_path(side).with_name(f"show_harness_rig_contacts_{os.getuid()}_{side}_{digest}.json")


def _load_contacts(side: str, identity: dict) -> list[dict]:
    path = _bound_contacts_path(side, identity)
    if not path.is_file():
        return []
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        sys.exit(f"cannot read {path}: {exc}")
    if (isinstance(raw, dict) and raw.get("frame") == _CONTACTS_FRAME
            and raw.get("identity") == identity):
        contacts = raw.get("contacts")
        if isinstance(contacts, list):
            return list(contacts)
    raise ValueError(f"{path}: contact provenance does not match the current installation")


def _save_contacts(side: str, contacts: list[dict], identity: dict) -> Path:
    path = _bound_contacts_path(side, identity)
    path.write_text(
        json.dumps({"frame": _CONTACTS_FRAME, "identity": identity, "contacts": contacts}, indent=1),
        encoding="utf-8",
    )
    return path


def _distinct_contact_postures(contacts: list[tuple[str, np.ndarray, np.ndarray]]) -> bool:
    """Require a wrist/hand change above feedback noise; XY translation adds no geometry check."""
    minimum_angle = np.deg2rad(5.0)
    for index, (_, pose, q) in enumerate(contacts):
        rotation = quaternion_to_matrix(pose[3:7])
        for _, other_pose, other_q in contacts[:index]:
            relative = rotation.T @ quaternion_to_matrix(other_pose[3:7])
            angle = np.arccos(np.clip((np.trace(relative) - 1.0) / 2.0, -1.0, 1.0))
            if angle >= minimum_angle or np.any(np.abs(q - other_q) >= minimum_angle):
                return True
    return False


def _record_contact(
    session: DualLinkerSession,
    args: argparse.Namespace,
    side: str,
    kinematics: HandKinematics,
    entry: dict,
    clearance: float,
) -> Optional[float]:
    """Record the CURRENT pose as a table contact made by hand (HMI / teleop).

    The operator touched the bare table in any hand pose; the table plane is the model's
    lowest hand point at the measured TCP pose and hand joints. No motion is commanded.
    """
    rig = session.rig
    identity = {**hand_table_identity(entry),
                "world_T_base": np.asarray(rig._t_world_base[side]).tolist()}
    path = _bound_contacts_path(side, identity)
    if args.reset_contacts:
        if path.exists():
            archive = path.with_name(f"{path.stem}.archived-{time.time_ns()}.json")
            path.rename(archive)
            print(f"archived previous contacts: {archive}")
    pose = np.asarray(rig.ee_pose(side), dtype=float)
    q = np.asarray(rig.hand_q(side), dtype=float)
    estimate = float(kinematics.lowest_z(pose, q))
    data = _load_contacts(side, identity)
    data.append({"label": str(args.label), "pose": pose.tolist(), "q": q.tolist(),
                 "captured_at_unix_s": time.time()})
    path = _save_contacts(side, data, identity)
    print(
        f"\nrecorded {args.label!r} on the {side} hand: TCP z {pose[2]:+.4f} m, "
        f"hand q (rad) {np.round(q, 3).tolist()}"
    )
    print(f"   -> table estimate {estimate:.4f} m (model lowest point at this contact pose)")
    print(f"   ({len(data)} contact(s) saved in {path}; --reset-contacts to start over)")
    contacts = [
        (str(item.get("label", "manual")), np.asarray(item["pose"], float), np.asarray(item["q"], float))
        for item in data
    ]
    result = _report_calibration(side, entry, kinematics, contacts, clearance)
    if not _distinct_contact_postures(contacts):
        print("At least two contacts differing by 5 degrees in wrist orientation or hand joints "
              "are required before --write.")
        return None
    return result


def cmd_calibrate(
    session: DualLinkerSession, args: argparse.Namespace, robot_cfg: dict, plugin: GesturePlugin
) -> None:
    if args.mock_robot:
        sys.exit(
            "calibrate needs the real table; run it without --mock-robot "
            "(use `floors` for an offline preview)"
        )
    side = args.side
    kinematics, entry = _hand_kinematics_for(robot_cfg, side)
    clearance = floor_clearance_m(robot_cfg)
    if args.record:
        mean = _record_contact(session, args, side, kinematics, entry, clearance)
        if args.write and mean is not None:
            _write_table(args, side, mean, entry)
        return
    primitives = _tokens_to_primitives(plugin, args.tokens)
    if not primitives:
        sys.exit("no primitives to calibrate")

    print(f"Calibrating the FK hand guard for the {side.upper()} hand: {', '.join(primitives)}")
    print("  - put the hand over a CLEAR patch of bare tabletop first (no cloth) and keep a")
    print("    hand on the e-stop; the tool starts from the current pose and steps down")
    print(f"    {args.step_m * 1000:.1f} mm at a time (max {args.max_descent_m * 1000:.0f} mm per pose).")
    print("  - press ENTER or SPACE the moment a fingertip touches; q aborts.")
    confirm(args, f"step the {side.upper()} hand down onto the table")

    rig = session.rig
    rig.set_hand_guard_suspended(True)
    contacts: list[tuple[str, np.ndarray, np.ndarray]] = []
    try:
        with _KeyPoller() as poller:
            for primitive in primitives:
                if not _run_checked_gesture(session, side, primitive):
                    sys.exit("Hand did not settle; calibration stopped before descent")
                touch_z = _descend_until_contact(rig, side, args.step_m, args.max_descent_m, poller)
                if touch_z is not None:
                    pose = np.asarray(rig.ee_pose(side), dtype=float)
                    contacts.append((primitive, pose, np.asarray(rig.hand_q(side), dtype=float)))
                _retreat(rig, side, args.retreat_m)
    finally:
        rig.set_hand_guard_suspended(False)

    mean = _report_calibration(side, entry, kinematics, contacts, clearance)
    if args.write and mean is not None:
        _write_table(args, side, mean, entry)


def main() -> None:
    args = parse_args()
    if args.command == "set-table":
        cmd_set_table(args)
        return
    robot_cfg = load_yaml(args.robot_config)
    plugin = GesturePlugin.from_config(robot_cfg, enabled=True)
    if args.command == "gesture":
        if args.list:
            list_gestures(robot_cfg, plugin, args.robot_config)
            return
        if not args.side or not (args.token or args.primitive):
            sys.exit("gesture needs --side and --token or --primitive (or --list)")
    if args.command == "floors":
        list_floors(robot_cfg, plugin, args)
        return
    recording = args.command == "calibrate" and args.record
    if recording or (args.command == "pose" and not args.mock_robot):
        if args.mock_robot:
            sys.exit("manual table recording requires measured hardware feedback")
        args.read_only_feedback = True
        config = linker_dual_session_config(robot_cfg, args)
        rig = LinkerRig(config.rig)
        try:
            rig.connect(read_only=True)
            session = SimpleNamespace(rig=rig, robots=rig.views)
            if recording:
                cmd_calibrate(session, args, robot_cfg, plugin)
            else:
                cmd_pose(session)
        finally:
            rig.close()
        return
    if args.command == "calibrate":
        # Calibration must be able to REACH the table: a previously calibrated guard
        # would lift the arm as soon as the hand went below its (possibly stale) floor.
        args.no_z_floor = True
    if args.command == "jog" and getattr(args, "free", False):
        # Same for a touch-down jog; lifting (MV_UP) does not need it.
        args.no_z_floor = True
    session = DualLinkerSession(linker_dual_session_config(robot_cfg, args))
    session.rig.gesture_primitives = tuple(plugin.spec(t).primitive for t in plugin.action_tokens())
    session.connect()
    try:
        if args.mock_robot:
            session.go_begin()  # the mock arms start at all-zero joints (a singular pose)

        if args.command == "pose":
            cmd_pose(session)
        elif args.command == "jog":
            cmd_jog(session, args)
        elif args.command == "calibrate":
            cmd_calibrate(session, args, robot_cfg, plugin)
        else:
            cmd_gesture(session, args, plugin)
    finally:
        session.close()


if __name__ == "__main__":
    main()
