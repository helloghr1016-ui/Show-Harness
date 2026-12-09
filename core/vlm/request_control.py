"""Thread-local cancellation and timings for a multi-request model decision."""

import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar


_cancel_event: ContextVar[threading.Event | None] = ContextVar("vlm_cancel_event", default=None)
_metrics: ContextVar[dict[str, int | float] | None] = ContextVar("vlm_request_metrics", default=None)


class DecisionCancelled(Exception):
    """Operator input superseded the entire decision, including its retries."""


@contextmanager
def cancel_requests_on(event: threading.Event) -> Iterator[None]:
    token = _cancel_event.set(event)
    try:
        yield
    finally:
        _cancel_event.reset(token)


def check_cancelled() -> None:
    event = _cancel_event.get()
    if event is not None and event.is_set():
        raise DecisionCancelled("VLM decision superseded by operator input")


@contextmanager
def measure_requests() -> Iterator[dict[str, int | float]]:
    """Collect a phase's elapsed time, HTTP attempts and retry delays, without payloads."""
    result = {"requests": 0, "retries": 0, "http_s": 0.0, "backoff_s": 0.0}
    token = _metrics.set(result)
    started = time.monotonic()
    try:
        check_cancelled()
        yield result
    finally:
        result["elapsed_s"] = time.monotonic() - started
        for key in ("elapsed_s", "http_s", "backoff_s"):
            result[key] = round(result[key], 3)
        _metrics.reset(token)


@contextmanager
def http_attempt(attempt: int) -> Iterator[None]:
    check_cancelled()
    metrics = _metrics.get()
    started = time.monotonic()
    if metrics is not None:
        metrics["requests"] += 1
        metrics["retries"] += int(attempt > 0)
    try:
        yield
    finally:
        if metrics is not None:
            metrics["http_s"] += time.monotonic() - started


def retry_wait(seconds: float) -> None:
    check_cancelled()
    metrics = _metrics.get()
    started = time.monotonic()
    try:
        event = _cancel_event.get()
        if event is None:
            time.sleep(seconds)
        else:
            event.wait(seconds)
        check_cancelled()
    finally:
        if metrics is not None:
            metrics["backoff_s"] += time.monotonic() - started
