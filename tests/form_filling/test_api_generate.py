"""The API assistant's retry loop (eval/generate.py) against a fake transport: which errors it retries and how long
it waits."""

import io
import json
import urllib.error
from email.message import Message

import pytest

from eval.generate import ATTEMPTS, BACKOFF_SECONDS, MAX_JITTER_SECONDS, ApiAssistant, is_retryable

pytestmark = pytest.mark.cpu

REPLY = {"choices": [{"message": {"content": "Hallo"}, "finish_reason": "stop"}]}


def _error(status, retry_after=None):
    headers = Message()
    if retry_after is not None:
        headers["Retry-After"] = retry_after
    return urllib.error.HTTPError("https://api.test/chat/completions", status, "error", headers, io.BytesIO(b"{}"))


def _assistant(outcomes):
    """An assistant whose requests get `outcomes` in turn (an HTTPError is raised, anything else is the reply),
    and the list of waits it sleeps."""
    waits, outcomes = [], list(outcomes)

    def urlopen(req, timeout):
        outcome = outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return io.BytesIO(json.dumps(outcome).encode())

    return ApiAssistant("https://api.test", "key", "model", 10, urlopen=urlopen, sleep=waits.append), waits


@pytest.mark.parametrize(
    ("status", "retried"),
    [(408, True), (429, True), (500, True), (502, True), (520, True), (529, True)]
    + [(400, False), (401, False), (404, False), (501, False), (505, False)],
)
def test_server_errors_and_rate_limits_are_retried(status, retried):
    assert is_retryable(status) == retried


def test_a_server_error_is_retried_with_backoff_and_jitter():
    assistant, waits = _assistant([_error(503), _error(520), REPLY])
    assert assistant.chat([], 0.0, 1.0, 1) == "Hallo"
    for attempt, wait in enumerate(waits):
        base = 2**attempt * BACKOFF_SECONDS
        assert base <= wait <= base + MAX_JITTER_SECONDS
    assert len(waits) == 2


def test_a_rate_limit_waits_as_long_as_retry_after_asks():
    assistant, waits = _assistant([_error(429, "17"), REPLY])
    assert assistant.chat([], 0.0, 1.0, 1) == "Hallo"
    (wait,) = waits
    assert 17 <= wait <= 17 + MAX_JITTER_SECONDS


@pytest.mark.parametrize("status", [400, 501, 505])
def test_a_permanent_error_raises_without_a_retry(status):
    assistant, waits = _assistant([_error(status), REPLY])
    with pytest.raises(RuntimeError, match=f"API error {status}"):
        assistant.chat([], 0.0, 1.0, 1)
    assert waits == []


def test_the_last_attempt_raises():
    assistant, waits = _assistant([_error(503)] * ATTEMPTS)
    with pytest.raises(RuntimeError, match="API error 503"):
        assistant.chat([], 0.0, 1.0, 1)
    assert len(waits) == ATTEMPTS - 1
