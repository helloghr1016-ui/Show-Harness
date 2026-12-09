"""Lowest-point forward kinematics of the LinkerHand, for the linker rig's Z guard.

A dexterous hand hangs below the arm TCP by an amount that depends on the HAND POSE
and on the WRIST ORIENTATION: an open hand reaches several centimetres lower than a
fist, and rolling/tilting the wrist swings whichever finger is lowest. A single scalar
``z_floor_m`` cannot express that (it is either unsafe for an extended hand or blocks a
curled one from reaching the table).

This module computes, from the O6 URDF and the measured hand joint angles, the lowest
point of the hand for any TCP pose, in the frame the pose is expressed in (the linker
rig passes its aligned torso/world frame, z up)::

    p_base = T_base_tcp(pose7) . T_tcp_hand(mount) . FK_hand(q) . p_mesh

``HandKinematics.lowest_z`` / :meth:`drop` are the only calls the rig needs per command
(and per 50 Hz tick for the measured-state backstop). Everything is plain NumPy: the
URDF XML is parsed directly, ``<mimic>`` couplings are expanded (passive DIP/IP joints
are not reported by the hand backend), and each link's mesh is reduced to its convex
hull once at load. The hull is conservative -- it can extend a hair beyond the real
surface, never inside it -- so the resulting floor errs on the safe side.

The transform from the hand-base link into the arm TCP frame is NOT derivable from the
repos or the station: the arm chain ends at ``l_tcp``/``r_tcp`` (the flange face,
link7 + 0.097 m, not another 0.097 m beyond the flange) and
the hand URDF starts at ``lh_hand_base_link``/``rh_hand_base_link``. It is a rigid
physical adapter: configure its translation and clocking (``mount_xyz`` / ``mount_rpy``,
meters/radians in the TCP frame). The table plane (``table_z_m`` in the aligned
torso/world frame, z up) can be measured directly and accepted with
``scripts/linker/rig_check.py set-table`` or estimated from hand contacts with
``scripts/linker/rig_check.py calibrate``.

Config layout (site file, merged into the robot config)::

    hand:
      floor_clearance_m: 0.005
      floor:
        right:
          urdf: /path/to/linkerhand_o6_right.urdf
          mount_xyz: [0.0, 0.0, 0.0]
          mount_rpy: [0.0, 0.0, 0.0]
          table_z_m: null
          table_calibration: null  # blocked until a tabletop measurement is accepted

Omitting ``table_calibration`` preserves legacy behavior (a null table disables the
guard). New installations should explicitly use ``null`` until measured. The binding
hash covers the hand URDF file, not external mesh files; mesh changes require a new
measurement binding even if the URDF text is unchanged. A directly measured table
height can be rebound with ``set-table``; contact sampling is optional.
"""
from __future__ import annotations

import math
import hashlib
import re
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence
from xml.etree import ElementTree

import numpy as np

# Active joints in the order the station's hand backend reports them (joint_tables
# O6_JOINTS). Matched against the URDF by name suffix, so the side prefix (rh_/lh_) and
# URDF joint order do not matter.
DEFAULT_ACTIVE_JOINTS = (
    "thumb_cmc_pitch",
    "thumb_cmc_yaw",
    "index_mcp_pitch",
    "middle_mcp_pitch",
    "ring_mcp_pitch",
    "pinky_mcp_pitch",
)

DEFAULT_CLEARANCE_M = 0.005


# --------------------------------------------------------------------------- config
def hand_floor_entry(robot_cfg: dict[str, Any], side: str) -> Optional[dict[str, Any]]:
    """The ``hand.floor.<side>`` block of a robot config, or None when absent."""
    hand = robot_cfg.get("hand") or {}
    floor = hand.get("floor") or {}
    entry = floor.get(side) if isinstance(floor, dict) else None
    return dict(entry) if isinstance(entry, dict) else None


def hand_floor_ready(robot_cfg: dict[str, Any], side: str) -> bool:
    """True when this side has a URDF and a calibrated table height (guard active)."""
    entry = hand_floor_entry(robot_cfg, side)
    return bool(entry and entry.get("urdf") and entry.get("table_z_m") is not None
                and hand_table_calibration_error(entry) is None)


def hand_table_identity(entry: dict[str, Any]) -> dict[str, Any]:
    """Bind to hand URDF bytes and TCP mount; external mesh content is not hashed."""
    identity: dict[str, Any] = {}
    for key in ("mount_xyz", "mount_rpy"):
        values = np.asarray(entry.get(key, [0.0, 0.0, 0.0]), dtype=float)
        if values.shape != (3,) or not np.isfinite(values).all():
            raise ValueError(f"{key} must contain three finite values")
        identity[key] = values.tolist()
    identity["urdf_sha256"] = hashlib.sha256(Path(entry["urdf"]).expanduser().read_bytes()).hexdigest()
    return identity


def hand_table_calibration_error(entry: dict[str, Any]) -> Optional[str]:
    """Legacy entries remain compatible; an explicit binding must match completely."""
    if "table_calibration" not in entry:
        return None
    binding = entry["table_calibration"]
    if not isinstance(binding, dict):
        return "table calibration is pending for the configured hand mount"
    try:
        expected = hand_table_identity(entry)
        value = float(entry["table_z_m"])
        if not math.isfinite(value):
            raise ValueError("table_z_m must be finite")
        expected["table_z_m"] = value
        if any(binding.get(key) != value for key, value in expected.items()):
            return "table calibration does not match the current mount, URDF or table height"
    except (OSError, KeyError, TypeError, ValueError) as exc:
        return f"invalid table calibration: {exc}"
    return None


def validate_hand_table_calibrations(entries: dict[str, Any]) -> None:
    for side, entry in entries.items():
        if isinstance(entry, dict):
            error = hand_table_calibration_error(entry)
            if error:
                raise ValueError(f"hand.floor.{side}: {error}; use rig_check.py set-table "
                                 f"--side {side} --table-z <measured-world-height-m>, or "
                                 f"calibrate --side {side} --record for manual contacts")


def floor_clearance_m(robot_cfg: dict[str, Any]) -> float:
    hand = robot_cfg.get("hand") or {}
    value = hand.get("floor_clearance_m", DEFAULT_CLEARANCE_M)
    return DEFAULT_CLEARANCE_M if value is None else float(value)


def primitive_joint_trajectory(
    model: str,
    side: str,
    primitive: str,
    start_q: Sequence[float],
    *,
    runner: Any = None,
    pose_entry: Any = None,
    samples_per_segment: int = 16,
) -> list[np.ndarray]:
    """Nominal controller-order joint trajectory of ``primitive`` starting at ``start_q``.

    Built-in primitives run the upstream static planner without publishing anything
    (``runner.plan_static``; a ``HandPrimitiveRunner`` is built when none is passed).
    ``named_pose:<name>`` uses the recorded pose's keyframes (``pose_entry`` from
    ``linker_lerobot.hands.poses``) and interpolates linearly between them -- the real
    keyframe playback is min-jerk, which stays inside the same joint-space segments.
    Used to preview, before reshaping the hand, whether any pose along the way would
    put a finger below the table.
    """
    q_now = np.asarray(start_q, dtype=float)
    samples: list[np.ndarray] = [q_now]
    if primitive.startswith("named_pose:"):
        if pose_entry is None:
            raise ValueError(f"{primitive}: no recorded pose entry supplied")
        from linker_lerobot.hands import poses

        draft = poses.service(model, side).entry_draft(pose_entry)
        frames = [q_now] + [np.asarray(frame["positions"], dtype=float) for frame in draft["keyframes"]]
        for start, target in zip(frames, frames[1:]):
            if start.shape != target.shape:
                raise ValueError(
                    f"{primitive}: recorded pose has {target.size} joints, the hand reports {start.size}"
                )
            for fraction in np.linspace(0.0, 1.0, samples_per_segment + 1)[1:]:
                samples.append(start + (target - start) * float(fraction))
        return samples
    if runner is None:
        from linker_lerobot.hands.primitive_runner import HandPrimitiveRunner
        from linker_lerobot.robots.hand import joint_tables

        names = joint_tables.joint_names(joint_tables.canonical_model(model), side)
        runner = HandPrimitiveRunner(model, side, 50.0, joint_names=names)
    trajectory = runner.plan_static(primitive, q_now)
    return [np.asarray(p, dtype=float)[: q_now.size] for p in trajectory["positions"]]


# ----------------------------------------------------------------------- transforms
def rpy_to_matrix(rpy: Sequence[float]) -> np.ndarray:
    """URDF fixed-axis roll/pitch/yaw -> rotation matrix (Rz @ Ry @ Rx)."""
    roll, pitch, yaw = (float(v) for v in rpy)
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ],
        dtype=float,
    )


def matrix_to_quaternion(matrix: np.ndarray) -> np.ndarray:
    """Rotation matrix -> [qx, qy, qz, qw] (normalized; Shepperd's method)."""
    m = np.asarray(matrix, dtype=float)
    trace = float(m[0, 0] + m[1, 1] + m[2, 2])
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        w = 0.25 * s
        x = (m[2, 1] - m[1, 2]) / s
        y = (m[0, 2] - m[2, 0]) / s
        z = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        w = (m[2, 1] - m[1, 2]) / s
        x = 0.25 * s
        y = (m[0, 1] + m[1, 0]) / s
        z = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        w = (m[0, 2] - m[2, 0]) / s
        x = (m[0, 1] + m[1, 0]) / s
        y = 0.25 * s
        z = (m[1, 2] + m[2, 1]) / s
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        w = (m[1, 0] - m[0, 1]) / s
        x = (m[0, 2] + m[2, 0]) / s
        y = (m[1, 2] + m[2, 1]) / s
        z = 0.25 * s
    quat = np.array([x, y, z, w], dtype=float)
    norm = float(np.linalg.norm(quat))
    return quat if norm < 1e-12 else quat / norm


def quaternion_to_matrix(quat: Sequence[float]) -> np.ndarray:
    """[qx, qy, qz, qw] -> rotation matrix (normalized; identity for a zero quat)."""
    x, y, z, w = (float(v) for v in quat)
    norm = math.sqrt(x * x + y * y + z * z + w * w)
    if norm < 1e-12:
        return np.eye(3)
    x, y, z, w = x / norm, y / norm, z / norm, w / norm
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=float,
    )


def _axis_rotation(axis: np.ndarray, angle: float) -> np.ndarray:
    axis = np.asarray(axis, dtype=float)
    norm = float(np.linalg.norm(axis))
    if norm < 1e-12:
        return np.eye(4)
    x, y, z = axis / norm
    c, s = math.cos(angle), math.sin(angle)
    C = 1.0 - c
    return np.array(
        [
            [x * x * C + c, x * y * C - z * s, x * z * C + y * s, 0.0],
            [y * x * C + z * s, y * y * C + c, y * z * C - x * s, 0.0],
            [z * x * C - y * s, z * y * C + x * s, z * z * C + c, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=float,
    )


def _origin_matrix(xyz: Sequence[float], rpy: Sequence[float]) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = rpy_to_matrix(rpy)
    T[:3, 3] = np.asarray(xyz, dtype=float)
    return T


def _rpy_attr(element: Optional[ElementTree.Element]) -> tuple[list[float], list[float]]:
    if element is None:
        return [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]
    xyz = [float(v) for v in (element.get("xyz") or "0 0 0").split()]
    rpy = [float(v) for v in (element.get("rpy") or "0 0 0").split()]
    if len(xyz) != 3 or len(rpy) != 3:
        raise ValueError("URDF origin needs three xyz and three rpy values")
    return xyz, rpy


# --------------------------------------------------------------------------- meshes
_STL_DTYPE = np.dtype([("normal", "<f4", (3,)), ("vertices", "<f4", (3, 3)), ("attr", "<u2")])
_ASCII_VERTEX = re.compile(
    r"vertex\s+([-+0-9.eE]+)\s+([-+0-9.eE]+)\s+([-+0-9.eE]+)"
)


def _load_stl_vertices(path: Path) -> np.ndarray:
    data = path.read_bytes()
    if len(data) >= 84:
        count = struct.unpack_from("<I", data, 80)[0]
        if count > 0 and 84 + 50 * count == len(data):
            records = np.frombuffer(data, dtype=_STL_DTYPE, count=count, offset=84)
            return records["vertices"].reshape(-1, 3).astype(np.float64)
    text = data.decode("ascii", errors="ignore")
    vertices = _ASCII_VERTEX.findall(text)
    if not vertices:
        raise ValueError(f"{path}: not a recognizable binary or ASCII STL")
    return np.asarray(vertices, dtype=np.float64)


def _convex_hull_points(points: np.ndarray) -> np.ndarray:
    """Unique points on the convex hull (all points when qhull cannot run)."""
    if points.size == 0:
        return points
    unique = np.unique(np.round(points, 7), axis=0)
    if len(unique) <= 4:
        return unique
    try:
        from scipy.spatial import ConvexHull

        return unique[ConvexHull(unique).vertices]
    except Exception:  # noqa: BLE001 - degenerate/coplanar cloud: keep every vertex
        return unique


def _resolve_mesh(urdf_dir: Path, filename: str) -> Path:
    if filename.startswith("file://"):
        return Path(filename[len("file://") :])
    if filename.startswith("package://"):
        rest = filename[len("package://") :]
        tail = rest.split("/", 1)[1] if "/" in rest else rest
        for base in (urdf_dir, urdf_dir.parent, urdf_dir.parent.parent):
            candidate = base / tail
            if candidate.is_file():
                return candidate
        return urdf_dir / tail
    return (urdf_dir / filename).resolve()


# ---------------------------------------------------------------------------- URDF
@dataclass(frozen=True)
class _Joint:
    name: str
    type: str
    parent: str
    child: str
    origin: np.ndarray
    axis: np.ndarray
    lower: Optional[float]
    upper: Optional[float]
    mimic: Optional[tuple[str, float, float]]


@dataclass(frozen=True)
class _Mesh:
    link: str
    path: Path
    origin: np.ndarray


class HandKinematics:
    """Lower-point FK of one hand from its URDF + a fixed TCP->hand-base mount."""

    def __init__(
        self,
        urdf_path: str | Path,
        *,
        mount_xyz: Sequence[float] = (0.0, 0.0, 0.0),
        mount_rpy: Sequence[float] = (0.0, 0.0, 0.0),
        active_joint_names: Sequence[str] = DEFAULT_ACTIVE_JOINTS,
        base_link: Optional[str] = None,
    ) -> None:
        self.urdf_path = Path(urdf_path).expanduser()
        if not self.urdf_path.is_file():
            raise FileNotFoundError(
                f"hand URDF not found: {self.urdf_path}. Set hand.floor.<side>.urdf in "
                "configs/site/linker.yaml (right: linker_lerobot ships one under "
                "third_party/primitive/data/urdf/o6/right/; left: from the LinkerHand SDK)."
            )
        self._mount_xyz = np.asarray(mount_xyz, dtype=float)
        self._mount_rpy = np.asarray(mount_rpy, dtype=float)
        if self._mount_xyz.shape != (3,) or self._mount_rpy.shape != (3,):
            raise ValueError("mount_xyz and mount_rpy must each have three values")
        self._mount_rotation = rpy_to_matrix(self._mount_rpy)

        self._joints: dict[str, _Joint] = {}
        self._children_of: dict[str, list[_Joint]] = {}
        self._meshes: list[_Mesh] = []
        self._parse_xml()

        roots = self._roots()
        if base_link is not None:
            if base_link not in {j.parent for j in self._joints.values()} | {j.child for j in self._joints.values()}:
                raise ValueError(f"base_link {base_link!r} is not a link of {self.urdf_path}")
            self.base_link = str(base_link)
        else:
            if len(roots) != 1:
                raise ValueError(
                    f"{self.urdf_path}: expected one root link, found {roots}; pass base_link explicitly"
                )
            self.base_link = roots[0]

        self._bind_active_joints(active_joint_names)
        self._geometry: list[tuple[str, np.ndarray]] = self._load_geometry()
        if not self._geometry:
            raise ValueError(f"{self.urdf_path}: no mesh geometry found (need <visual>/<collision> meshes)")

    # -- parsing --------------------------------------------------------------
    def _parse_xml(self) -> None:
        root = ElementTree.parse(self.urdf_path).getroot()
        for link in root.findall("link"):
            link_name = link.get("name")
            if not link_name:
                continue
            visual = link.find("visual")
            node = visual if visual is not None else link.find("collision")
            if node is None:
                continue
            mesh = node.find("geometry/mesh")
            if mesh is None or not mesh.get("filename"):
                continue
            xyz, rpy = _rpy_attr(node.find("origin"))
            self._meshes.append(
                _Mesh(link_name, _resolve_mesh(self.urdf_path.parent, mesh.get("filename")), _origin_matrix(xyz, rpy))
            )
        for joint in root.findall("joint"):
            name = joint.get("name")
            jtype = joint.get("type")
            parent = joint.find("parent")
            child = joint.find("child")
            if not name or not jtype or parent is None or child is None:
                continue
            parent_link, child_link = parent.get("link"), child.get("link")
            if not parent_link or not child_link:
                continue
            xyz, rpy = _rpy_attr(joint.find("origin"))
            axis_node = joint.find("axis")
            axis = [0.0, 0.0, 1.0]
            if axis_node is not None and axis_node.get("xyz"):
                axis = [float(v) for v in axis_node.get("xyz").split()]
            limit = joint.find("limit")
            lower = float(limit.get("lower")) if limit is not None and limit.get("lower") is not None else None
            upper = float(limit.get("upper")) if limit is not None and limit.get("upper") is not None else None
            mimic_node = joint.find("mimic")
            mimic = None
            if mimic_node is not None and mimic_node.get("joint"):
                mimic = (
                    mimic_node.get("joint"),
                    float(mimic_node.get("multiplier") or 1.0),
                    float(mimic_node.get("offset") or 0.0),
                )
            definition = _Joint(
                name=name,
                type=jtype,
                parent=parent_link,
                child=child_link,
                origin=_origin_matrix(xyz, rpy),
                axis=np.asarray(axis, dtype=float),
                lower=lower,
                upper=upper,
                mimic=mimic,
            )
            self._joints[name] = definition
            self._children_of.setdefault(parent_link, []).append(definition)

    def _roots(self) -> list[str]:
        parents = {j.parent for j in self._joints.values()}
        children = {j.child for j in self._joints.values()}
        links = parents | children | {m.link for m in self._meshes}
        return sorted(links - children)

    def _bind_active_joints(self, names: Sequence[str]) -> None:
        self._active_joint_names = tuple(str(n) for n in names)
        bound: list[str] = []
        for active in self._active_joint_names:
            matches = [
                j.name
                for j in self._joints.values()
                if j.name == active or j.name.endswith("_" + active)
            ]
            if len(matches) != 1:
                raise ValueError(
                    f"{self.urdf_path}: cannot map hand joint {active!r} to exactly one URDF "
                    f"joint (matches: {matches or 'none'})"
                )
            bound.append(matches[0])
        self._active_joints = tuple(bound)

    def _load_geometry(self) -> list[tuple[str, np.ndarray]]:
        geometry: list[tuple[str, np.ndarray]] = []
        for mesh in self._meshes:
            if not mesh.path.is_file():
                raise FileNotFoundError(
                    f"{self.urdf_path}: mesh {mesh.path} referenced by link {mesh.link!r} is missing"
                )
            vertices = _load_stl_vertices(mesh.path)
            local = vertices @ mesh.origin[:3, :3].T + mesh.origin[:3, 3]
            geometry.append((mesh.link, _convex_hull_points(local)))
        return geometry

    # -- FK -------------------------------------------------------------------
    @property
    def active_joint_names(self) -> tuple[str, ...]:
        return self._active_joint_names

    @property
    def geometry_links(self) -> list[str]:
        return sorted({link for link, _ in self._geometry})

    @property
    def mount_rotation(self) -> np.ndarray:
        return self._mount_rotation.copy()

    @property
    def mount_xyz(self) -> np.ndarray:
        return self._mount_xyz.copy()

    def joint_angles(self, q: Sequence[float]) -> dict[str, float]:
        """All URDF revolute angles for a controller-order q, with mimic expanded."""
        values = np.asarray(q, dtype=float).reshape(-1)
        if values.size != len(self._active_joints):
            raise ValueError(
                f"expected {len(self._active_joints)} hand joints, got {values.size}"
            )
        if not np.isfinite(values).all():
            raise ValueError("hand joint values must be finite")
        raw = {name: float(values[i]) for i, name in enumerate(self._active_joints)}
        resolved: dict[str, float] = {}

        def resolve(name: str, seen: frozenset[str]) -> float:
            if name in resolved:
                return resolved[name]
            joint = self._joints[name]
            if joint.mimic is not None:
                if name in seen:
                    raise ValueError(f"{self.urdf_path}: mimic cycle at joint {name!r}")
                source, multiplier, offset = joint.mimic
                if source not in self._joints:
                    raise ValueError(f"{self.urdf_path}: mimic source {source!r} does not exist")
                value = multiplier * resolve(source, seen | {name}) + offset
            else:
                value = raw.get(name, 0.0)
            if joint.type == "revolute":
                if joint.lower is not None:
                    value = max(value, joint.lower)
                if joint.upper is not None:
                    value = min(value, joint.upper)
            elif joint.type == "continuous":
                value = math.atan2(math.sin(value), math.cos(value))
            resolved[name] = value
            return value

        for name in self._joints:
            resolve(name, frozenset())
        return resolved

    def _link_transforms(self, angles: dict[str, float]) -> dict[str, np.ndarray]:
        transforms: dict[str, np.ndarray] = {self.base_link: np.eye(4)}
        pending = [self.base_link]
        while pending:
            parent = pending.pop()
            for joint in self._children_of.get(parent, ()):
                transform = joint.origin
                angle = angles.get(joint.name, 0.0)
                if joint.type in ("revolute", "continuous"):
                    transform = transform @ _axis_rotation(joint.axis, angle)
                elif joint.type == "prismatic":
                    shift = np.eye(4)
                    shift[:3, 3] = joint.axis * angle
                    transform = transform @ shift
                transforms[joint.child] = transforms[parent] @ transform
                pending.append(joint.child)
        return transforms

    def points_in_hand(self, q: Sequence[float]) -> np.ndarray:
        """All sampled hand surface points (base link frame), shape (N, 3)."""
        transforms = self._link_transforms(self.joint_angles(q))
        chunks: list[np.ndarray] = []
        for link, local in self._geometry:
            transform = transforms.get(link)
            if transform is None:
                continue
            chunks.append(local @ transform[:3, :3].T + transform[:3, 3])
        if not chunks:
            raise ValueError(f"{self.urdf_path}: no geometry link is connected to {self.base_link}")
        return np.concatenate(chunks, axis=0)

    def points_in_tcp(self, q: Sequence[float]) -> np.ndarray:
        """Hand points expressed in the TCP frame (mount applied)."""
        return self.points_in_hand(q) @ self._mount_rotation.T + self._mount_xyz

    @staticmethod
    def _rotation(pose7: Sequence[float]) -> np.ndarray:
        pose = np.asarray(pose7, dtype=float).reshape(-1)
        if pose.size != 7:
            raise ValueError("pose must be [x, y, z, qx, qy, qz, qw]")
        return quaternion_to_matrix(pose[3:7])

    def support_point_hand(self, pose7: Sequence[float], q: Sequence[float]) -> np.ndarray:
        """Hand-frame point that is lowest along the frame of ``pose7`` at this q."""
        points = self.points_in_hand(q)
        rotation = self._rotation(pose7) @ self._mount_rotation
        # Base +Z expressed in the hand frame: the row of the hand->base rotation.
        direction = rotation[2, :]
        return points[int(np.argmin(points @ direction))].copy()

    def lowest_z(self, pose7: Sequence[float], q: Sequence[float]) -> float:
        """Z (in the frame of ``pose7``) of the lowest hand point at that pose and joints ``q``."""
        pose = np.asarray(pose7, dtype=float).reshape(-1)
        point = self.support_point_hand(pose, q)
        rotation = self._rotation(pose) @ self._mount_rotation
        base_point = rotation @ point + self._rotation(pose) @ self._mount_xyz + pose[:3]
        return float(base_point[2])

    def drop(self, pose7: Sequence[float], q: Sequence[float]) -> float:
        """How far the lowest hand point hangs below the TCP (meters, >= 0)."""
        return float(np.asarray(pose7, dtype=float).reshape(-1)[2]) - self.lowest_z(pose7, q)

    def extent_along_hand_z(self, q: Sequence[float]) -> float:
        """Max hand-frame +Z extent of the surface (mount NOT applied; geometry preview)."""
        return float(np.max(self.points_in_hand(q)[:, 2]))

    def drop_hand_down(self, q: Sequence[float]) -> float:
        """Drop below the TCP when the hand's +Z points straight down, mount included.

        Orientation preview for the offline ``floors`` tool: any wrist yaw about the
        vertical gives the same number, and rolling the wrist further can only be
        checked at runtime (where the real setpoint orientation is used). Unlike
        :meth:`extent_along_hand_z` this applies mount_rpy and the base-z contribution
        of mount_xyz, so it matches the runtime floor for a straight-down wrist.
        """
        rotation = np.diag([1.0, -1.0, -1.0])  # hand +Z -> base -Z (180 deg about x)
        points = self.points_in_hand(q)
        point = points[int(np.argmin(points @ rotation[2, :]))]
        tcp_rotation = rotation @ self._mount_rotation.T
        lowest = float((rotation @ point)[2] + (tcp_rotation @ self._mount_xyz)[2])
        return -lowest
