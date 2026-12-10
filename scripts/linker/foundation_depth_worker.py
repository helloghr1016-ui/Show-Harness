#!/usr/bin/env python3
"""Compatibility shim for the Linker perception FoundationStereo worker."""

from __future__ import annotations

from linker_lerobot.perception._foundation_worker import infer_pair, main, send

__all__ = ["infer_pair", "main", "send"]


if __name__ == "__main__":
    raise SystemExit(main())
