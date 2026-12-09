"""HTTP retries and stale multi-call decisions use mock transport only."""

import threading
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from core.runners.preemption import InterruptibleDecider
from core.vlm import request_control
from core.vlm.request_control import DecisionCancelled, cancel_requests_on, measure_requests
from core.vlm.vlm_client import VLMClient


def response(status=200):
    return SimpleNamespace(
        status_code=status, headers={}, text="concurrency limit",
        json=lambda: {"choices": [{"message": {"content": '{"ok": true}'}}]},
    )


def client():
    return VLMClient("https://unit.invalid", "mock", "unit-only", 1, 256, 0, max_retries=2)


def test_phase_metrics_include_http_attempts_and_backoff(monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(request_control.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(request_control.time, "sleep", lambda seconds: clock.__setitem__(0, clock[0] + seconds))
    monkeypatch.setattr("core.vlm.vlm_client.random.uniform", lambda *_: 1.0)
    vlm = client()
    replies = iter([response(429), response()])

    def post(*args, **kwargs):
        clock[0] += 2
        return next(replies)

    vlm.session.post = Mock(side_effect=post)
    with measure_requests() as metrics:
        vlm.complete_json("mock", None)
    assert metrics == {"requests": 2, "retries": 1, "http_s": 4.0, "backoff_s": 2.0, "elapsed_s": 6.0}


def test_cancelled_response_cannot_start_a_followup_or_retry():
    for status in (200, 429, 503):
        vlm, cancel = client(), threading.Event()

        def post(*args, **kwargs):
            cancel.set()
            return response(status)

        vlm.session.post = Mock(side_effect=post)
        with cancel_requests_on(cancel):
            with pytest.raises(DecisionCancelled):
                vlm.complete_json("mock", None)
            with pytest.raises(DecisionCancelled):
                vlm.complete_json("followup", None)
        assert vlm.session.post.call_count == 1
        # Cancellation is local to the decision, not sticky on the shared client.
        vlm.session.post.return_value = response()
        vlm.session.post.side_effect = None
        vlm.complete_json("fresh", None)
        assert vlm.session.post.call_count == 2


def test_operator_cancellation_interrupts_retry_backoff(monkeypatch):
    vlm, cancel, waiting = client(), threading.Event(), threading.Event()
    vlm.retry_base_delay_s = 30
    vlm.session.post = Mock(return_value=response(429))
    wait = request_control.retry_wait
    errors = []

    def retry_wait(seconds):
        waiting.set()
        wait(seconds)

    monkeypatch.setattr("core.vlm.vlm_client.retry_wait", retry_wait)

    def work():
        try:
            with cancel_requests_on(cancel):
                vlm.complete_json("mock", None)
        except DecisionCancelled as exc:
            errors.append(exc)

    worker = threading.Thread(target=work, daemon=True)
    worker.start()
    try:
        assert waiting.wait(2)
        cancel.set()
        worker.join(2)
        assert not worker.is_alive() and len(errors) == 1
        assert vlm.session.post.call_count == 1
    finally:
        cancel.set()
        worker.join(2)


def test_dagger_discards_inflight_grounding_without_starting_stale_policy():
    vlm, entered, release = client(), threading.Event(), threading.Event()
    intent = threading.Event()
    plugin = SimpleNamespace(generation=0, has_intent=intent.is_set)
    phases = []

    def post(*args, **kwargs):
        if vlm.session.post.call_count == 1:
            entered.set()
            assert release.wait(2)
        return response()

    vlm.session.post = Mock(side_effect=post)

    def decide():
        vlm.complete_json("depth", None)
        phases.append("depth")
        vlm.complete_json("policy", None)
        phases.append("policy")
        return SimpleNamespace(payload={})

    decider = InterruptibleDecider(plugin, decide)
    answers = []
    caller = threading.Thread(target=lambda: answers.append(decider.decide({})), daemon=True)
    caller.start()
    try:
        assert entered.wait(2)
        worker = decider._inflight["thread"]
        plugin.generation += 1
        intent.set()
        caller.join(2)
        assert not caller.is_alive() and answers == [None]
        release.set()
        worker.join(2)
        assert not worker.is_alive()
        assert vlm.session.post.call_count == 1 and not phases
        intent.clear()
        assert decider.decide({}) is not None
        assert vlm.session.post.call_count == 3 and phases == ["depth", "policy"]
    finally:
        release.set()
        intent.set()
        caller.join(2)
