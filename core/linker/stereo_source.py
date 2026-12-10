"""Compatibility exports for the Linker perception capture module.

The implementation lives in ``linker_lerobot.perception.capture``. This shim
keeps existing scripts and tests importing the historical module path.
"""

from __future__ import annotations

from linker_lerobot.perception import capture as _capture
from linker_lerobot.perception.capture import (
    RosStereoSource,
    StereoEyeCache,
    StereoSource,
    decode_rgb,
    frame_message,
    image_stamp_ns,
    image_transport_profile,
    pair_rejection,
    receiver_environment,
    synchronized_pair,
)

# Tests patch this attribute to steer the shared clock; keep it the same module
# object used by the implementation.
time = _capture.time

__all__ = [
    "RosStereoSource",
    "StereoEyeCache",
    "StereoSource",
    "decode_rgb",
    "frame_message",
    "image_stamp_ns",
    "image_transport_profile",
    "pair_rejection",
    "receiver_environment",
    "synchronized_pair",
    "time",
]
