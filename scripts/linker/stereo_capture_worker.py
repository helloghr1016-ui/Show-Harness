#!/usr/bin/env python3
"""Compatibility shim for the Linker perception stereo receiver worker."""

from __future__ import annotations

from linker_lerobot.perception._stereo_receiver import main

__all__ = ["main"]


if __name__ == "__main__":
    raise SystemExit(main())
