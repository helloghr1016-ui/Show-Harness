"""The control entry points cap BLAS/OpenMP and OpenCV pools before importing them."""

from __future__ import annotations

import os
import sys
from types import SimpleNamespace
from unittest.mock import Mock

from core.runtime_limits import THREAD_ENV, limit_thread_pools


def test_thread_caps_are_set_and_opencv_is_single_threaded(monkeypatch):
    environment = {}
    monkeypatch.setattr(os, "environ", environment)
    cv2 = SimpleNamespace(setNumThreads=Mock())
    monkeypatch.setitem(sys.modules, "cv2", cv2)
    limit_thread_pools()
    for name in THREAD_ENV:
        assert environment[name] == "1"
    cv2.setNumThreads.assert_called_once_with(1)


def test_an_explicit_operator_value_wins(monkeypatch):
    environment = {"OPENBLAS_NUM_THREADS": "4"}
    monkeypatch.setattr(os, "environ", environment)
    monkeypatch.setitem(sys.modules, "cv2", SimpleNamespace(setNumThreads=Mock()))
    limit_thread_pools()
    assert environment["OPENBLAS_NUM_THREADS"] == "4"
    assert environment["OMP_NUM_THREADS"] == "1"


def test_without_opencv_only_the_blas_environment_is_capped(monkeypatch):
    environment = {}
    monkeypatch.setattr(os, "environ", environment)
    monkeypatch.setitem(sys.modules, "cv2", None)
    limit_thread_pools(threads=3)
    assert environment["OMP_NUM_THREADS"] == "3"
