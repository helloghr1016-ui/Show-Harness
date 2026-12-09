"""Isolate Luban's FoundationStereo imports and CUDA runtime from the robot process."""

from __future__ import annotations

import json
import os
import selectors
import subprocess
import tempfile
import threading
from pathlib import Path

import numpy as np


class FoundationDisparity:
    def __init__(self, config):
        self.config = config
        required = {
            "foundation_python": "",
            "foundation_module": "",
            "foundation_source": "core/foundation_stereo.py",
            "foundation_checkpoint": "model_best_bp2.pth",
        }
        for name, suffix in required.items():
            value = getattr(config, name)
            if not value or not (Path(value).expanduser() / suffix).is_file():
                raise ValueError(f"{name}: required FoundationStereo file is missing")
        if not os.access(Path(config.foundation_python).expanduser(), os.X_OK):
            raise ValueError("foundation_python must be executable")
        checkpoint = Path(config.foundation_checkpoint).expanduser()
        if not (checkpoint / "cfg.yaml").is_file():
            raise ValueError("FoundationStereo checkpoint requires cfg.yaml")
        if not any((p / "model.safetensors").is_file() for p in (checkpoint, checkpoint.parent)):
            raise ValueError("FoundationStereo requires local EdgeNeXt model.safetensors")
        self.process = self.workspace = self.log = None
        self.failure = None
        self.info = {}
        self._sequence = 0
        self._lock = threading.Lock()

    def _response(self, timeout):
        with selectors.DefaultSelector() as selector:
            selector.register(self.process.stdout, selectors.EVENT_READ)
            if not selector.select(timeout):
                raise RuntimeError(f"FoundationStereo worker timed out after {timeout:g} s")
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError("FoundationStereo worker exited without a response")
        try:
            message = json.loads(line)
        except (ValueError, UnicodeDecodeError) as exc:
            raise RuntimeError("Invalid FoundationStereo worker response") from exc
        if not isinstance(message, dict) or message.get("error"):
            raise RuntimeError(f"FoundationStereo worker: {message}")
        return message

    def _start(self):
        if self.failure:
            raise RuntimeError(self.failure)
        if self.process is not None:
            return
        self.workspace = tempfile.TemporaryDirectory(prefix="showharness-stereo-")
        self.log = open(Path(self.workspace.name) / "worker.log", "w+b")
        script = Path(__file__).resolve().parents[2] / "scripts/linker/foundation_depth_worker.py"
        cfg = self.config
        environment = dict(os.environ)
        # All weights must already exist locally; never download during a rollout.
        environment.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", OMP_NUM_THREADS="2")
        self.process = subprocess.Popen(
            [
                str(Path(cfg.foundation_python).expanduser()),
                "-I",
                str(script),
                "--module",
                str(Path(cfg.foundation_module).expanduser().resolve()),
                "--source",
                str(Path(cfg.foundation_source).expanduser().resolve()),
                "--checkpoint",
                str(Path(cfg.foundation_checkpoint).expanduser().resolve()),
                "--iters",
                str(cfg.foundation_valid_iters),
                "--workspace",
                self.workspace.name,
                "--parent-pid",
                str(os.getpid()),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self.log,
            cwd=self.workspace.name,
            env=environment,
            bufsize=0,
        )
        message = self._response(cfg.foundation_startup_timeout_s)
        if message.get("ready") is not True or message.get("protocol") != 1:
            raise RuntimeError("FoundationStereo worker handshake failed")
        self.info = message.get("info", {})

    def _fail(self, exc):
        detail = ""
        if self.log is not None:
            self.log.flush()
            self.log.seek(0, os.SEEK_END)
            self.log.seek(max(0, self.log.tell() - 3000))
            detail = self.log.read().decode("utf-8", errors="replace")
        self.failure = f"{exc}\n{detail}".strip()
        self._close()
        raise RuntimeError(self.failure) from exc

    def start(self):
        with self._lock:
            try:
                self._start()
            except (OSError, RuntimeError) as exc:
                self._fail(exc)

    def compute(self, images):
        with self._lock:
            try:
                self._start()
                self._sequence += 1
                root = Path(self.workspace.name)
                np.savez(root / "input.npz", left=images[0], right=images[1])
                self.process.stdin.write((json.dumps({"sequence": self._sequence}) + "\n").encode())
                self.process.stdin.flush()
                response = self._response(self.config.foundation_timeout_s)
                if response.get("sequence") != self._sequence:
                    raise RuntimeError("FoundationStereo response does not belong to this capture")
                with np.load(root / "output.npz", allow_pickle=False) as data:
                    disparities = [data["left"].copy(), data["right"].copy()]
                if any(d.shape != images[0].shape[:2] or d.dtype != np.float32 for d in disparities):
                    raise RuntimeError("FoundationStereo disparity size or dtype differs from input")
                return disparities
            except (OSError, ValueError, RuntimeError, KeyError) as exc:
                self._fail(exc)

    def _close(self):
        if self.process is not None:
            process, self.process = self.process, None
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)
            for stream in (process.stdin, process.stdout):
                if stream is not None:
                    stream.close()
        if self.log is not None:
            self.log.close()
            self.log = None
        if self.workspace is not None:
            self.workspace.cleanup()
            self.workspace = None

    def close(self):
        with self._lock:
            self._close()
