"""Process-wide CPU thread-pool limits for a harness control process.

Hand forward kinematics and the DLS IK evaluate small matrices at 50 Hz. numpy's
OpenBLAS pool creates one worker per logical CPU and spreads those tiny products
across all of them, which saturates the machine (and starves the desktop
compositor); at these sizes single-threaded is also measurably faster. OpenCV's
pool is independent of ``OMP_NUM_THREADS``, so it is capped separately.

Call :func:`limit_thread_pools` once at the top of a run entry point, **before**
numpy/scipy/cv2 are imported: the BLAS thread count is fixed at import time.
The values are only defaults; an operator-provided environment value wins.
"""

from __future__ import annotations

import os

THREAD_ENV = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)


def limit_thread_pools(threads: int = 1) -> None:
    """Cap BLAS/OpenMP and OpenCV pools in the current process (idempotent)."""
    value = str(max(1, int(threads)))
    for name in THREAD_ENV:
        os.environ.setdefault(name, value)
    try:
        import cv2
    except ImportError:
        return
    cv2.setNumThreads(1)
