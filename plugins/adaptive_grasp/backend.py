"""Run LinkerGrasp's offline pipeline against a frozen Harness observation."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import threading
import time
from typing import Any

from core.linker.hug_crop import hug_crop_rect


class PlanningCancelled(RuntimeError):
    """The host cancelled planning; no worker process is left running."""


class PlanningPreflightError(ValueError):
    """A cheap input/frame/crop check failed before any planner worker started."""


class LinkerGraspPlanner:
    """Plan one side-specific grasp without opening cameras or controlling devices.

    ``input_dir`` contains registered ``rgb.png``, uint16 millimetre ``depth.png``,
    ``intrinsics.txt`` and ``capture_metadata.json``. The latter names the exact
    ``anchor_frame`` and, for rectified inputs, supplies ``T_anchor_capture``.
    Guidance uses an explicit measured ``T_world_{anchor_camera}cam`` from
    ``calib_dir/full_calibration_result.npz``. All returned poses are expressed
    in the metadata's anchor frame; arm calibration and execution belong to the
    caller. ``rect`` is (x, y, width, height), in the original image's pixels.
    """

    def __init__(
        self,
        repo_path: Path,
        python_executable: str,
        timeout_s: float = 180.0,
        calib_dir: Path | None = None,
        *,
        anchor_camera: str | None = None,
        model: str = "o6",
        hand_side: str = "right",
        checkpoint: Path | None = None,
        device: str = "auto",
        threads: int = 4,
        guidance_strength: str | float | None = None,
        gradient_yaw_fraction: float = 0.75,
        sampling_steps: int = 50,
        seed: int = 0,
        max_points: int = 20000,
        max_depth_m: float = 3.0,
        max_evaluations: int = 160,
    ) -> None:
        self.repo_path = Path(repo_path).expanduser().resolve()
        launcher = shutil.which(str(python_executable))
        if launcher is None:
            raise ValueError(f"LinkerGrasp Python executable is unavailable: {python_executable}")
        # Resolving a virtualenv symlink would silently switch its environment.
        self.python_executable = os.path.abspath(launcher)
        self.timeout_s = self._positive(timeout_s, "timeout_s")
        self.calib_dir = Path(calib_dir).expanduser().resolve() if calib_dir is not None else None
        self.anchor_camera = anchor_camera
        if not isinstance(model, str) or not model or not model.replace("_", "").isalnum():
            raise ValueError("model must be a LinkerGrasp hand profile name")
        self.model = model
        if hand_side not in {"left", "right"} or (hand_side == "left" and model != "o6"):
            raise ValueError("hand_side must be left or right; left planning currently requires O6")
        self.hand_side = hand_side
        self.checkpoint = Path(checkpoint).expanduser().resolve() if checkpoint is not None else None
        if device not in {"auto", "cpu", "cuda"}:
            raise ValueError("device must be auto, cpu or cuda")
        self.device = device
        if isinstance(threads, bool) or not isinstance(threads, int) or not 1 <= threads <= 8:
            raise ValueError("threads must be an integer from 1 to 8")
        # Planning inherits an uncapped torch/OpenBLAS pool otherwise and competes
        # with the 50 Hz control loop while it loads and runs the model.
        self.threads = threads
        if guidance_strength is None:
            guidance_strength = 0.0 if hand_side == "left" else "auto"
        if guidance_strength != "auto":
            if isinstance(guidance_strength, bool):
                raise ValueError("guidance_strength must be auto or a number in 0..20")
            guidance_strength = float(guidance_strength)
            if not math.isfinite(guidance_strength) or not 0 <= guidance_strength <= 20:
                raise ValueError("guidance_strength must be auto or a number in 0..20")
        self.guidance_strength = guidance_strength
        if hand_side == "left" and guidance_strength != 0:
            raise ValueError("left mirrored planning does not support right-hand world gradient guidance")
        if isinstance(gradient_yaw_fraction, bool) or not math.isfinite(gradient_yaw_fraction):
            raise ValueError("gradient_yaw_fraction must be finite and in 0..1")
        if not 0 <= gradient_yaw_fraction <= 1:
            raise ValueError("gradient_yaw_fraction must be finite and in 0..1")
        self.gradient_yaw_fraction = float(gradient_yaw_fraction)
        for name, value in (("sampling_steps", sampling_steps), ("max_points", max_points),
                            ("max_evaluations", max_evaluations)):
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
            setattr(self, name, value)
        if type(seed) is not int or not 0 <= seed < 2**32:
            raise ValueError("seed must be an integer in 0..2**32-1")
        self.seed = seed
        self.max_depth_m = self._positive(max_depth_m, "max_depth_m")

    @staticmethod
    def _positive(value: float, name: str) -> float:
        if isinstance(value, bool) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive")
        return float(value)

    @staticmethod
    def _transform(value: Any, name: str):
        import numpy as np

        matrix = np.asarray(value, dtype=float)
        if (matrix.shape != (4, 4) or not np.isfinite(matrix).all()
                or not np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-6)
                or not np.allclose(matrix[:3, :3].T @ matrix[:3, :3], np.eye(3), atol=1e-5)
                or not np.isclose(np.linalg.det(matrix[:3, :3]), 1.0, atol=1e-5)):
            raise ValueError(f"{name} must be a finite rigid 4x4 transform")
        return matrix

    def _validate_inputs(self, source: Path, point, rect) -> dict:
        import cv2
        import numpy as np

        for filename in ("rgb.png", "depth.png", "intrinsics.txt", "capture_metadata.json"):
            if not (source / filename).is_file():
                raise FileNotFoundError(source / filename)
        rgb = cv2.imread(str(source / "rgb.png"), cv2.IMREAD_COLOR)
        depth = cv2.imread(str(source / "depth.png"), cv2.IMREAD_UNCHANGED)
        if rgb is None or depth is None or depth.dtype != np.uint16:
            raise ValueError("Expected an RGB image and uint16 millimetre depth image")
        if depth.shape != rgb.shape[:2]:
            raise ValueError("RGB and depth must have the same registered resolution")
        height, width = depth.shape
        if len(point) != 2 or len(rect) != 4 or any(type(v) is not int for v in (*point, *rect)):
            raise ValueError("point and rect must contain integer image coordinates")
        u, v = point
        x, y, box_width, box_height = rect
        if (box_width <= 1 or box_height <= 1 or x < 0 or y < 0
                or x + box_width > width or y + box_height > height
                or not x <= u < x + box_width or not y <= v < y + box_height):
            raise ValueError("Target box must fit the image and contain the foreground point")
        # HUG crops the full image to a central square before encoding it.
        left, top, edge, _ = hug_crop_rect(width, height)
        right, bottom = left + edge, top + edge
        if not (left <= u < right and top <= v < bottom):
            raise ValueError(
                f"Target point ({u},{v}) lies outside HUG's central square crop "
                f"x={left}..{right - 1}, y={top}..{bottom - 1} of the {width}x{height} "
                "rectified front image; move the object or adjust the head-camera framing. "
                "Moving the arm cannot change the target's position in this fixed front image"
            )
        intrinsic = np.asarray(np.loadtxt(source / "intrinsics.txt"), dtype=float).reshape(-1)
        if intrinsic.size == 4:
            fx, fy, cx, cy = intrinsic
            intrinsic = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
        elif intrinsic.size == 9:
            intrinsic = intrinsic.reshape(3, 3)
        else:
            raise ValueError("intrinsics.txt must contain fx fy cx cy or a 3x3 matrix")
        if (not np.isfinite(intrinsic).all() or intrinsic[0, 0] <= 0 or intrinsic[1, 1] <= 0
                or not np.allclose(intrinsic[2], [0, 0, 1])):
            raise ValueError("Invalid camera intrinsics")
        metadata = json.loads((source / "capture_metadata.json").read_text(encoding="utf-8"))
        if not isinstance(metadata, dict):
            raise ValueError("capture_metadata.json must be an object")
        frame = metadata.get("anchor_frame")
        if not isinstance(frame, str) or not frame.strip():
            raise ValueError("capture_metadata.json must name the exact anchor_frame")
        if metadata.get("rectified") and "T_anchor_capture" not in metadata:
            raise ValueError("Rectified captures require measured T_anchor_capture")
        if "T_anchor_capture" in metadata:
            self._transform(metadata["T_anchor_capture"], "T_anchor_capture")
        if self.guidance_strength != 0:
            if self.anchor_camera not in {"head", "waist"} or self.calib_dir is None:
                raise ValueError("Adaptive guidance requires explicit anchor_camera and calib_dir")
            if self.anchor_camera not in frame.lower():
                raise ValueError("Capture anchor_frame does not identify the configured anchor_camera")
            other = "waist" if self.anchor_camera == "head" else "head"
            if other in frame.lower():
                raise ValueError("Capture anchor_frame conflicts with the configured anchor_camera")
            key = f"T_world_{self.anchor_camera}cam"
            with np.load(self.calib_dir / "full_calibration_result.npz", allow_pickle=False) as data:
                if key not in data:
                    raise ValueError(f"Camera calibration is missing {key}")
                self._transform(data[key], key)
        return metadata

    def _environment(self) -> dict[str, str]:
        environment = dict(os.environ)
        # ROS native libraries can shadow the planner's cmeel Pinocchio/EigenPy ABI.
        for key in ("PYTHONHOME", "LD_LIBRARY_PATH", "LD_PRELOAD", "SCENE",
                    "DEXHAND_PERSISTENT", "DEXHAND_PERSISTENT_WORKER", "http_proxy", "https_proxy",
                    "all_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
            environment.pop(key, None)
        threads = str(int(self.threads))
        environment.update(
            PYTHONPATH=str(self.repo_path), PYTHONNOUSERSITE="1",
            HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONUNBUFFERED="1",
            OMP_NUM_THREADS=threads, OPENBLAS_NUM_THREADS=threads,
            MKL_NUM_THREADS=threads, NUMEXPR_NUM_THREADS=threads,
        )
        return environment

    @staticmethod
    def _terminate(process: subprocess.Popen) -> None:
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            process.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            pass
        # A child may remain after its immediate parent acknowledges SIGTERM.
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait()

    def _run(self, name: str, script: str, arguments: list[str], output: Path,
             deadline: float, cancel_event: threading.Event | None) -> None:
        if cancel_event is not None and cancel_event.is_set():
            raise PlanningCancelled("LinkerGrasp planning was cancelled")
        if time.monotonic() >= deadline:
            raise TimeoutError(f"LinkerGrasp planning exceeded {self.timeout_s:g}s")
        script_path = self.repo_path / script
        if not script_path.is_file():
            raise FileNotFoundError(script_path)
        # The point-cloud CLI imports hug directly; pin it to this repository too.
        entry = ("runpy.run_module(" + repr(script[:-3].replace("/", "."))
                 + ", run_name='__main__')" if script.startswith("dexHandRetarget/")
                 else "runpy.run_path(sys.argv[0], run_name='__main__')")
        bootstrap = (
            "import runpy,sys; "
            "from dexHandRetarget.pipelines.hug.runtime import use_local_hug; "
            "use_local_hug(); sys.argv=sys.argv[1:]; "
            + entry
        )
        command = [self.python_executable, "-c", bootstrap, str(script_path), *arguments]
        log_path = output / f"{name}.log"
        with log_path.open("wb") as log:
            process = subprocess.Popen(command, cwd=self.repo_path, env=self._environment(),
                                       stdin=subprocess.DEVNULL, stdout=log,
                                       stderr=subprocess.STDOUT, start_new_session=True)
            try:
                while True:
                    if cancel_event is not None and cancel_event.is_set():
                        raise PlanningCancelled("LinkerGrasp planning was cancelled")
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError(f"LinkerGrasp {name} exceeded the {self.timeout_s:g}s planning deadline")
                    try:
                        code = process.wait(timeout=min(0.2, remaining))
                        break
                    except subprocess.TimeoutExpired:
                        continue
            except BaseException:
                self._terminate(process)
                raise
        if code:
            self._terminate(process)
            with log_path.open("rb") as stream:
                stream.seek(max(0, log_path.stat().st_size - 4000))
                detail = stream.read().decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"LinkerGrasp {name} failed (exit {code}); log: {log_path}\n{detail}")

    def plan(self, input_dir: Path, output_dir: Path, point: tuple[int, int],
             rect: tuple[int, int, int, int], *,
             cancel_event: threading.Event | None = None) -> dict[str, Any]:
        """Return the portable plan and retain artifacts in a new output directory."""
        deadline = time.monotonic() + self.timeout_s
        source, output = Path(input_dir).resolve(), Path(output_dir).resolve()
        if cancel_event is not None and cancel_event.is_set():
            raise PlanningCancelled("LinkerGrasp planning was cancelled")
        try:
            metadata = self._validate_inputs(source, point, rect)
        except (ValueError, OSError) as exc:
            raise PlanningPreflightError(str(exc)) from exc
        if output.exists() and (not output.is_dir() or any(output.iterdir())):
            raise FileExistsError(f"Planning output must be empty: {output}")
        output.mkdir(parents=True, exist_ok=True)
        rgb, depth, intrinsic = (str(source / name) for name in ("rgb.png", "depth.png", "intrinsics.txt"))
        mask, cloud = output / "object_mask.png", output / "object_pointcloud.npz"
        candidates, retarget = output / "hug_candidates", output / "dexpilot"

        def run(name, script, args):
            self._run(name, script, [str(value) for value in args], output, deadline, cancel_event)

        run("01_mask", "tools/data/create_object_mask.py", [
            "--rgb", rgb, "--point", *point, "--rect", *rect, "--no-refine", "--output", mask,
        ])
        run("02_pointcloud", "tools/data/object_mask_to_pointcloud.py", [
            "--rgb", rgb, "--depth", depth, "--intrinsics", intrinsic, "--mask", mask,
            "--output", cloud, "--max-depth-m", self.max_depth_m, "--max-points", self.max_points,
            "--seed", self.seed,
        ])
        if self.hand_side == "left":
            arguments = [
                "--input", source, "--pointcloud", cloud, "--output", output / "left",
                "--point", *point, "--sampling-steps", self.sampling_steps,
                "--seed", self.seed, "--device", self.device,
                "--plan-output", output / "hand_grasp_plan.json",
            ]
            if self.checkpoint is not None:
                arguments.extend(["--checkpoint", self.checkpoint])
            run("03_left_plan", str(Path(__file__).with_name("left_plan.py")), arguments)
            result = json.loads((output / "hand_grasp_plan.json").read_text())
            if (not isinstance(result, dict) or result.get("schema") != "show-harness/o6-left-grasp-plan/v1"
                    or result.get("robot") != "o6" or result.get("hand_side") != "left"
                    or result.get("planning_method") != "mirrored_rgbd_hug_left_dexpilot"
                    or result.get("camera_frame") != metadata["anchor_frame"]
                    or result.get("palm_frame") != "lh_hand_base_link"
                    or result.get("candidate_count") != 1 or result.get("arm_motion_planned") is not False
                    or result.get("hardware_commands_generated") is not False):
                raise ValueError("LinkerGrasp returned an unexpected left planning contract")
            return result
        generation = [
            "--rgb", rgb, "--depth", depth, "--intrinsics", intrinsic, "--pointcloud", cloud,
            "--point", *point, "--candidates", 1, "--sampling-steps", self.sampling_steps,
            "--seed-start", self.seed, "--device", self.device, "--output", candidates,
            "--gradient-strength", self.guidance_strength,
        ]
        if self.guidance_strength != 0:
            generation.extend([
                "--calib-dir", self.calib_dir, "--anchor-camera", self.anchor_camera,
                "--capture-metadata", source / "capture_metadata.json",
                "--gradient-yaw-fraction", self.gradient_yaw_fraction,
            ])
        if self.checkpoint is not None:
            generation.extend(["--checkpoint", self.checkpoint])
        run("03_hug", "dexHandRetarget/pipelines/hug/generate_candidates.py", generation)
        run("04_retarget", "dexHandRetarget/planning/plan_dexpilot_grasp.py", [
            "--robot", self.model, "--candidates-dir", candidates, "--object-pointcloud", cloud,
            "--output-dir", retarget, "--max-evaluations", self.max_evaluations,
        ])
        # The exporter uses relative imports, so run its public module entry point.
        exporter = [
            "--robot", self.model, "--dexpilot-plan", retarget / "dexpilot_plan.json",
            "--capture-metadata", source / "capture_metadata.json",
            "--output", output / "hand_grasp_plan.json",
        ]
        run("05_export", "dexHandRetarget/planning/export_generic_grasp_plan.py", exporter)
        result = json.loads((output / "hand_grasp_plan.json").read_text(encoding="utf-8"))
        if (not isinstance(result, dict) or result.get("schema") != "universal-retarget/hand-grasp-plan/v2"
                or result.get("robot") != self.model or result.get("hand_side") != "right"
                or result.get("camera_frame") != metadata["anchor_frame"]
                or result.get("candidate_count") != 1 or result.get("arm_motion_planned") is not False
                or result.get("hardware_commands_generated") is not False):
            raise ValueError("LinkerGrasp returned an unexpected planning contract")
        return result
