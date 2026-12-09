"""Preemptible VLM decisions for the DAGGER human-override plugin.

All runners share the same contract: one controller ``decide`` runs in a worker
thread and is abandoned the moment human keys arrive; the runner then executes
the human's intent instead. An in-flight HTTP request must finish or time out;
its follow-up requests and backoff retries are cancelled. Its result is DROPPED
when collected -- it was decided on a pre-intervention observation, so executing
it would fight the operator.
Dropping is double-guarded: the abandon mark, plus a generation check (the
plugin counts every captured key), so input that arrived and was consumed while
the call was in flight still invalidates it. At most one call is ever in
flight; a fresh one starts only after the stale one is collected.
"""
from __future__ import annotations

import threading
import time
from typing import Any, Callable, Optional

from core.ui import console
from core.vlm.request_control import cancel_requests_on


class InterruptibleDecider:
    """Runs ``decide(**kwargs)`` in a worker thread, preempted by human keys.

    ``plugin`` is the DAGGER plugin (``has_intent()`` / ``generation``);
    ``decide`` is the VLM decision callable. Callers construct one per runner
    and invoke :meth:`decide` only while the plugin is enabled.
    """

    def __init__(self, plugin: Any, decide: Callable[..., Any]) -> None:
        self._plugin = plugin
        self._decide = decide
        self._inflight: Optional[dict[str, Any]] = None

    def decide(self, decide_kwargs: dict[str, Any]) -> Optional[Any]:
        """The response, or ``None`` the moment the plugin holds human input."""
        plugin = self._plugin
        stale_wait_s = 0.0
        while True:
            if plugin.has_intent():
                if self._inflight is not None:
                    self._inflight["stale"] = True
                    self._inflight["cancel"].set()
                return None
            entry = self._inflight
            if entry is None:
                box: dict[str, Any] = {}
                cancel = threading.Event()

                def _work(
                    kwargs: dict[str, Any] = decide_kwargs, out: dict[str, Any] = box,
                    cancel_event=cancel,
                ) -> None:
                    try:
                        with cancel_requests_on(cancel_event):
                            out["result"] = self._decide(**kwargs)
                    except BaseException as exc:  # noqa: BLE001 - re-raised on collect
                        out["error"] = exc

                entry = self._inflight = {
                    "thread": threading.Thread(
                        target=_work, name="vlm-decide", daemon=True
                    ),
                    "box": box,
                    "gen": plugin.generation,
                    "stale": False,
                    "cancel": cancel,
                }
                entry["thread"].start()
            wait_started = time.monotonic()
            while entry["thread"].is_alive():
                if plugin.has_intent():
                    entry["stale"] = True
                    entry["cancel"].set()
                    return None
                if entry["gen"] != plugin.generation:
                    entry["stale"] = True
                    entry["cancel"].set()
                entry["thread"].join(timeout=0.05)
            self._inflight = None
            if entry["stale"] or entry["gen"] != plugin.generation:
                stale_wait_s += time.monotonic() - wait_started
                print(
                    console.c(
                        console.DIM,
                        "  [dagger] dropped a stale VLM decision "
                        "(human input superseded it)",
                    )
                )
                continue  # start a fresh call for the current observation
            if "error" in entry["box"]:
                raise entry["box"]["error"]
            result = entry["box"]["result"]
            if stale_wait_s and isinstance(getattr(result, "payload", None), dict):
                result.payload["preemption_wait_s"] = round(stale_wait_s, 3)
            return result
