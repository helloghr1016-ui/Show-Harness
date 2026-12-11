"""Dual linker session: both arms + hands + three cameras, the dual observation contract.

Same contract as :class:`core.piper.dual_session.DualPiperSession`, so the dual runner,
``ArmSessionView`` (mode A) and the live view work unchanged:

    ``agentview`` / ``wrist_left`` / ``wrist_right``   RGB frames (HxWx3 uint8),
    ``left`` / ``right``   ``{"ee_pose": [x,y,z,qx,qy,qz,qw], "gripper_width": m}``.

Frames normally come from the preset's cameras (default ``head_left`` -> agentview,
``left_left`` -> left wrist, ``right_left`` -> right wrist). Optional calibrated depth
subscribes to raw stereo pairs and derives the policy images from those same pairs.
``robots[side]`` is the per-arm
:class:`core.linker.linker_interface.LinkerArmView`.
"""
from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np

import core.franka.camera_utils as camera_utils
from core.linker.linker_interface import SIDES, LinkerRig, LinkerRigConfig
from core.linker.poses import load_begin_joints
from core.linker.stereo_depth import CalibratedDepth, DepthConfig

__all__ = [
    "SIDES",
    "DualLinkerSessionConfig",
    "DualLinkerSession",
    "RestoreHandoverError",
]


class RestoreHandoverError(RuntimeError):
    """The SDK restore handed the arm over and failed; the JTC fallback cannot apply.

    Once ``SessionPoseDevice``/``restore_pose`` starts, the driver deactivates the
    JTC controller and power-cycles the arm. A failure there leaves the hardware
    in a contained fault that needs explicit operator recovery; falling back to
    JTC homing only produces a second fault on a deactivated arm.
    """


@dataclass
class DualLinkerSessionConfig:
    """Rig + camera settings for a dual linker session."""

    rig: LinkerRigConfig
    # Station directory holding {side}_initial_pose.json (default: the preset's folder).
    station_dir: Optional[str] = None
    # Explicit BEGIN joints per side; overrides the station files when given.
    begin_joints: dict[str, list[float]] = field(default_factory=dict)
    use_mock_cameras: bool = False
    front_camera: str = "head_left"
    wrist_cameras: dict[str, str] = field(
        default_factory=lambda: {"left": "left_left", "right": "right_left"}
    )
    observation_resolution: Optional[int] = 256
    calibrated_depth: DepthConfig | None = None
    # Headless calibrated-depth runs take their policy images from the stereo
    # source; connecting the preset compressed cameras would only run three
    # full-resolution decode threads nobody reads. The live view needs them.
    connect_preset_cameras: bool = True
    verbose: bool = True


class DualLinkerSession:
    """Owns the :class:`LinkerRig` and serves the dual observation contract."""

    def __init__(self, config: DualLinkerSessionConfig) -> None:
        self.config = config
        self.rig = LinkerRig(config.rig)
        self.robots: dict[str, Any] = {"left": None, "right": None}
        self._mock_cams: dict[str, Any] = {}
        self._connected = False
        self._obs_lock = threading.Lock()
        self._preset_camera_cache: Optional[dict[str, Any]] = None
        # Last successfully captured depth-derived policy frame per view. It is
        # the only fallback when the preset cameras are disconnected.
        self._last_depth_view: dict[str, tuple[np.ndarray, dict]] = {}
        # Validate files and pixel conventions before connecting/homing any hardware.
        self.depth_provider = CalibratedDepth(config.calibrated_depth) if config.calibrated_depth else None

    @property
    def active_sides(self) -> tuple[str, ...]:
        return self.config.rig.active_sides

    def _log(self, msg: str) -> None:
        if self.config.verbose:
            print(msg)

    # -- lifecycle -----------------------------------------------------------
    def connect(self) -> "DualLinkerSession":
        cfg = self.config
        cfg.rig.begin_joints = self._resolve_begin_joints()
        if self.depth_provider is not None and not cfg.use_mock_cameras:
            self.depth_provider.prepare()
        # Starting the arm, reading the initial hand feedback and spawning the
        # stereo receiver processes can hold this process's GIL long enough for
        # the driver's 100 ms target-validation budget to expire and latch a
        # fault before the restore even begins (observed at startup). Keep the
        # command stream paused until all of that startup work is done.
        with self.rig.command_pause():
            self.rig.connect(connect_cameras=cfg.connect_preset_cameras)
            self.robots = {}
            for side in self.active_sides:
                self.robots[side] = self.rig.views[side]
                width = float(self.robots[side].get_gripper_position()[0])
                self._log(
                    f"  {side.upper():<5} connected  ·  hand pseudo-width {width * 1000:.0f} mm"
                )
            if cfg.use_mock_cameras:
                self._log("[dual-session] MOCK cameras (front + both wrists)")
                for key in ("agentview", "wrist_left", "wrist_right"):
                    self._mock_cams[key] = camera_utils.MockCamera(width=640, height=480)
            elif cfg.connect_preset_cameras:
                names = [cfg.front_camera, *cfg.wrist_cameras.values()]
                missing = [n for n in names if n not in self.rig.robot.cameras]
                if missing:
                    raise ValueError(
                        f"cameras {missing} are not in the preset; it has "
                        f"{sorted(self.rig.robot.cameras)}"
                    )
            else:
                # The preset file still defines each camera's display geometry.
                # Without it the depth policy image would silently use a
                # different aspect/padding than the calibrated policy expects.
                sizes = self._view_sizes()
                missing = [
                    key for key in ("agentview", "wrist_left", "wrist_right")
                    if key not in sizes
                ]
                if missing:
                    raise ValueError(
                        f"preset cameras are disabled but the preset has no width/height for "
                        f"{missing}; calibrated depth needs them to reproduce the policy "
                        "image geometry"
                    )
            if self.depth_provider is not None and not cfg.use_mock_cameras:
                self.depth_provider.connect()
        self._connected = True
        return self

    def _resolve_begin_joints(self) -> dict[str, list[float]]:
        cfg = self.config
        preset = json.loads(Path(cfg.rig.preset_path).read_text(encoding="utf-8"))
        station = Path(cfg.station_dir) if cfg.station_dir else Path(cfg.rig.preset_path).parent
        joints: dict[str, list[float]] = {}
        for side in cfg.rig.active_sides:
            if cfg.begin_joints.get(side) is not None:
                joints[side] = [float(v) for v in cfg.begin_joints[side]]
                continue
            names = (preset.get("robot", {}).get(f"{side}_arm") or {}).get("joint_names")
            joints[side] = load_begin_joints(station, side, names)
        return joints

    def close(self) -> None:
        try:
            if getattr(self, "depth_provider", None) is not None:
                self.depth_provider.close()
        finally:
            self.rig.close()
            self._connected = False

    def __enter__(self) -> "DualLinkerSession":
        return self.connect()

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def go_begin(self, sides: Optional[tuple[str, ...]] = None, open_hand: bool = False) -> None:
        """Both (or the given) arms to BEGIN together; optionally open the hands after."""
        self.rig.go_begin(self.active_sides if sides is None else tuple(sides), open_hand=open_hand)

    def restore_initial_pose(
        self,
        sides: Optional[tuple[str, ...]] = None,
        *,
        velocity_scale: float = 0.2,
        acceleration_scale: float = 0.5,
        **options: Any,
    ) -> None:
        """Restore the station initial pose through the recording-station SDK path.

        This is the same ``SessionPoseDevice``/``restore_pose`` handover used by
        the data collection station: recovery readiness, exclusive control, one
        ``ExecuteArmSdk move_abs_j`` per arm, and a post-action recovery reset.
        The harness pauses its one-point JTC stream first.
        """
        # Pause before importing the SDK modules: those imports can hold the GIL
        # long enough for the driver's 100 ms target-validation chain to expire
        # and latch a safety fault while the command stream is still running.
        self.rig._command_pause.set()
        restored: dict[str, dict[str, np.ndarray]] = {}
        try:
            import json
            import threading
            from types import SimpleNamespace

            from core.linker.poses import side_pose_path
            from linker_lerobot.recording.initial_pose import SessionPoseDevice
            from linker_lerobot.scripts.right_initial_pose import restore_pose, validate_pose

            sides = self.active_sides if sides is None else tuple(sides)
            station = self.config.station_dir or Path(self.config.rig.preset_path).parent
            robot = self.rig.robot
            # Let the last one-point JTC write drain before the SDK handover.
            time.sleep(max(0.05, 2.0 / float(self.rig.config.control_hz)))
            for side in sides:
                path = side_pose_path(station, side)
                pose = validate_pose(
                    json.loads(path.read_text(encoding="utf-8")), side=side
                )
                owner = SimpleNamespace(
                    session=SimpleNamespace(
                        config=SimpleNamespace(robot=robot.config),
                        robot=robot,
                        arm_recovery=getattr(robot, "arm_recovery", None),
                        _stop=self.rig._stop,
                    ),
                    side=side,
                    cancelled=threading.Event(),
                    paused=True,
                )
                try:
                    with SessionPoseDevice(owner, side=side) as device:
                        restored[side] = restore_pose(
                            device,
                            pose,
                            velocity_scale=velocity_scale,
                            acceleration_scale=acceleration_scale,
                            **options,
                        )
                except Exception as exc:
                    # The handover may already have deactivated the controller and
                    # power-cycled the arm; a fault here is not a pose-file problem.
                    raise RestoreHandoverError(
                        f"{side} arm restore handover failed; the arm hardware may be "
                        f"deactivated and needs explicit recovery: {exc}"
                    ) from exc
        except BaseException:
            # Do not leave the loop commanding the pre-restore targets for any
            # side that already reached its initial pose.
            for side, values in restored.items():
                try:
                    self.rig.set_arm_joints(side, values["arm"])
                    self.rig.set_hand_target(side, values["hand"])
                except Exception:  # noqa: BLE001 - the fault path keeps its own reason
                    pass
            self.rig._command_pause.clear()
            raise
        # Sync the harness targets with where restore_pose actually ended
        # BEFORE resuming the JTC stream: its first tick would otherwise send
        # the pre-restore arm/hand targets and yank both back.
        for side in sides:
            values = restored[side]
            self.rig.set_arm_joints(side, values["arm"])
            self.rig.set_hand_target(side, values["hand"])
        # The SDK action can leave cached arm/hand feedback and the recovery
        # safety profile/state stale for a moment. Wait for both BEFORE resuming
        # the command stream; the runner reads hand_q/arm_q immediately in its
        # first RELEASE and the first target validation needs a ready profile.
        self.rig.wait_feedback_ready(sides)
        self.rig.wait_recovery_ready(sides)
        self.rig._command_pause.clear()

    # -- observations ------------------------------------------------------------
    def _camera_specs(self) -> dict[str, Any]:
        """Preset camera entries, readable even when their backends are disabled."""
        cache = getattr(self, "_preset_camera_cache", None)
        if cache is None:
            path = getattr(getattr(self.config, "rig", None), "preset_path", None)
            if not path:
                return {}
            preset = json.loads(Path(path).read_text(encoding="utf-8"))
            cameras = (preset.get("robot") or {}).get("cameras") or {}
            cache = cameras if isinstance(cameras, dict) else {}
            self._preset_camera_cache = cache
        return cache

    def _view_sizes(
        self, views: tuple[str, ...] = ("agentview", "wrist_left", "wrist_right")
    ) -> dict[str, tuple[int, int]]:
        """Policy display size per view, from the live camera or the preset file.

        The depth capture uses these sizes to reproduce the preset camera's
        display geometry. They are still available when the preset camera
        backends are deliberately not connected.
        """
        cfg = self.config
        names = {
            "agentview": cfg.front_camera,
            **{"wrist_" + side: name for side, name in cfg.wrist_cameras.items()},
        }
        rig = getattr(self, "rig", None)
        connected = getattr(getattr(rig, "robot", None), "cameras", {}) or {}
        specs = self._camera_specs()
        sizes: dict[str, tuple[int, int]] = {}
        for view in views:
            name = names[view]
            camera = connected.get(name)
            if camera is not None:
                width, height = getattr(camera, "width", None), getattr(camera, "height", None)
            else:
                spec = specs.get(name) or {}
                width, height = spec.get("width"), spec.get("height")
            try:
                width, height = int(width), int(height)
            except (TypeError, ValueError):
                continue
            if width > 0 and height > 0:
                sizes[view] = (width, height)
        return sizes

    def _frame(self, key: str, metadata: dict | None = None) -> np.ndarray:
        cfg = self.config
        read_started = time.monotonic()
        name = cfg.front_camera if key == "agentview" else cfg.wrist_cameras[key.split("_", 1)[1]]
        if cfg.use_mock_cameras:
            _, frame, _ = self._mock_cams[key].read()
        else:
            rig = getattr(self, "rig", None)
            cameras = getattr(getattr(rig, "robot", None), "cameras", None)
            preset_cameras = getattr(
                getattr(self, "config", None), "connect_preset_cameras", True
            )
            if not preset_cameras or (cameras is not None and name not in cameras):
                raise RuntimeError(
                    f"preset camera {name!r} is not connected; this session runs "
                    "without preset cameras (calibrated depth supplies policy images)"
                )
            frame = rig.read_camera(name)
        read_finished = time.monotonic()
        frame = np.asarray(frame)
        height, width = frame.shape[:2]
        res = cfg.observation_resolution
        if res:
            frame = camera_utils.resize_with_pad(frame, res, res)
        if metadata is not None:
            scale = min(res / width, res / height) if res else 1.0
            new_width, new_height = int(width * scale), int(height * scale)
            metadata[key] = {
                "camera": name, "mock": cfg.use_mock_cameras,
                "capture_timestamp": None, "capture_time_known": False,
                "read_started_monotonic_s": read_started, "read_finished_monotonic_s": read_finished,
                "original_shape": [height, width], "output_shape": list(frame.shape[:2]),
                "resized_shape": [new_height, new_width],
                "scale_xy": [new_width / width, new_height / height],
                "padding_xy": [(res - new_width) // 2, (res - new_height) // 2] if res else [0, 0],
                "rotation_degrees": 0, "flip": None,
            }
        return np.ascontiguousarray(frame)

    def _arm_state(self, side: str) -> dict[str, Any]:
        if side not in self.robots:
            return {
                "enabled": False, "ee_pose": [], "gripper_width": 0.0,
                "hand_feedback": {"gripper_state_source": "hand_gesture", "gripper_command_name": "UNKNOWN",
                                  "hand_action_status": "disabled", "object_grasp_state": "unverified"},
            }
        robot = self.robots[side]
        started = time.monotonic()
        pose = np.asarray(robot.get_ee_pose(), dtype=float)
        finished = time.monotonic()
        return {
            "ee_pose": pose,
            "pose_sample": {"read_started_monotonic_s": started, "read_finished_monotonic_s": finished,
                            "measurement_timestamp": None},
            "gripper_width": float(robot.get_gripper_position()[0]),
            "hand_feedback": robot.hand_feedback(),
        }

    def get_observation(self) -> dict[str, Any]:
        self._require_connected("get_observation")
        with self._obs_lock:
            metadata = {}
            depth_images, depth_scene = {}, None
            if getattr(self, "depth_provider", None) is not None:
                names = {
                    "agentview": self.config.front_camera,
                    **{"wrist_" + side: name for side, name in self.config.wrist_cameras.items()},
                }
                sizes = {} if self.config.use_mock_cameras else self._view_sizes()
                depth_images, depth_scene = self.depth_provider.capture(
                    self.config.observation_resolution, sizes
                )
                for key, mapping in depth_scene.mapping.items():
                    eye = self.depth_provider.routing[key]["eye"]
                    metadata[key] = {
                        **mapping, "camera": names[key], "mock": self.config.use_mock_cameras,
                        "capture_time_known": True,
                        "capture_timestamp_ns": depth_scene.pairs[key]["metadata"]["source_stamp_ns"][eye],
                        "physical_eye": "left" if eye == 0 else "right",
                        "clock_domain": "ros_header_unverified",
                    }
            obs: dict[str, Any] = {}
            preset_cameras = getattr(
                getattr(self, "config", None), "connect_preset_cameras", True
            )
            last_depth_view = getattr(self, "_last_depth_view", None)
            for key in ("agentview", "wrist_left", "wrist_right"):
                if key in depth_images:
                    obs[key] = depth_images[key]
                    if last_depth_view is not None and key in metadata:
                        last_depth_view[key] = (
                            np.array(depth_images[key], copy=True), dict(metadata[key])
                        )
                elif preset_cameras or self.config.use_mock_cameras:
                    obs[key] = self._frame(key, metadata)
                else:
                    # No preset camera fallback in this headless depth session:
                    # reuse the last depth-derived frame, marked stale, so the
                    # model still sees the same physical view; the depth scene
                    # carries the capture error for the runner's intervention
                    # logic. Never substitute a different camera's pixels.
                    cached = last_depth_view.get(key) if last_depth_view is not None else None
                    if cached is None:
                        reason = ""
                        if depth_scene is not None:
                            reason = depth_scene.errors.get(key, "")
                        raise RuntimeError(
                            "calibrated depth is missing for "
                            f"{key}{(': ' + reason) if reason else ''}; preset cameras "
                            "are disabled in this headless depth session"
                        )
                    image, cached_metadata = cached
                    stale = dict(cached_metadata)
                    stale["stale"] = True
                    if depth_scene is not None:
                        stale["missing_depth_error"] = depth_scene.errors.get(
                            key, "missing pair"
                        )
                    metadata[key] = stale
                    obs[key] = image
            for side in SIDES:
                obs[side] = self._arm_state(side)
            obs["image_metadata"] = metadata
            if depth_scene is not None:
                obs["depth_scene"] = depth_scene
        return obs

    def get_grasp_observation(self) -> dict[str, Any]:
        """Front stereo only: the grasp skill never consumes the wrist views.

        Waiting for all three cameras lets a slow wrist stream age out the head
        pair. Grasp capture only needs ``agentview``, so it requests just that
        pair and keeps the scene's own freshness window.
        """
        self._require_connected("get_grasp_observation")
        with self._obs_lock:
            if getattr(self, "depth_provider", None) is None:
                raise RuntimeError("Grasp capture requires calibrated depth")
            sizes = (
                {} if self.config.use_mock_cameras else self._view_sizes(("agentview",))
            )
            images, scene = self.depth_provider.capture(
                self.config.observation_resolution, sizes, views=("agentview",)
            )
            metadata = {}
            if "agentview" in scene.mapping:
                metadata["agentview"] = {
                    **scene.mapping["agentview"],
                    "camera": self.config.front_camera,
                    "mock": self.config.use_mock_cameras,
                }
            return {
                "agentview": images.get("agentview"),
                "depth_scene": scene,
                "image_metadata": metadata,
            }

    def get_camera_frames(self) -> Optional[dict[str, np.ndarray]]:
        """Latest three frames for the live display; ``None`` on any problem."""
        if not self._connected:
            return None
        try:
            with self._obs_lock:
                return {key: self._frame(key) for key in ("agentview", "wrist_left", "wrist_right")}
        except Exception:  # noqa: BLE001 - display is best-effort by contract
            return None

    def get_arm_observation(self, side: str) -> dict[str, Any]:
        if side not in SIDES:
            raise ValueError(f"side must be one of {SIDES}, got {side!r}")
        self._require_connected("get_arm_observation")
        with self._obs_lock:
            metadata = {}
            obs = {
                "agentview": self._frame("agentview", metadata),
                "wrist": self._frame(f"wrist_{side}", metadata),
                **self._arm_state(side),
            }
            obs["image_metadata"] = {"agentview": metadata.get("agentview", {}), "wrist": metadata.get(f"wrist_{side}", {})}
            return obs

    def _require_connected(self, caller: str) -> None:
        if not self._connected:
            raise RuntimeError(f"DualLinkerSession.{caller} called before connect()")

    @staticmethod
    def arm_observation(obs: dict[str, Any], side: str) -> dict[str, Any]:
        arm_obs = {
            "agentview": obs["agentview"],
            "wrist": obs[f"wrist_{side}"],
            "ee_pose": obs[side]["ee_pose"],
            "gripper_width": obs[side]["gripper_width"],
        }
        if "hand_feedback" in obs[side]:
            arm_obs["hand_feedback"] = dict(obs[side]["hand_feedback"])
        if "pose_sample" in obs[side]:
            arm_obs["pose_sample"] = obs[side]["pose_sample"]
        if "image_metadata" in obs:
            arm_obs["image_metadata"] = {
                "agentview": obs["image_metadata"].get("agentview", {}),
                "wrist": obs["image_metadata"].get(f"wrist_{side}", {}),
            }
        return arm_obs
