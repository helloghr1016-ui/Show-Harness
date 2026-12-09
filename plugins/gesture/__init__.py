"""Gesture capability: configurable HAND_* controller words for dexterous hands.

Public API:
  * ``GesturePlugin`` -- parses the ``gestures:`` config block, offers one HAND_* word per
    configured gesture to the controller VLM and maps each word to a hand primitive.
  * ``GestureSpec`` -- one configured gesture (primitive, closes, hint, timeout).

Disabled -> no HAND_* word is offered and the prompt blocks are empty. See
:mod:`plugins.gesture.plugin`.
"""
from .plugin import GesturePlugin, GestureSpec

__all__ = ["GesturePlugin", "GestureSpec"]
