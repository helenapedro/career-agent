"""Provider HTTP errors, reasoning settings, and answer selection.

All offline: ``urlopen`` is faked, so nothing here is billable.
"""

from __future__ import annotations

import io
import json
import logging
import urllib.error

import pytest

from career_agent.interview import ExtractionError, InterviewFlow
from career_agent.llm_extractor import (
    LlmConfig,
    LlmFactExtractor,
    OpenAiClient,
    RetryPolicy,
    TransientExtractionError,
)
from career_agent.models import ResponseType
from career_agent.state import InterviewState, InterviewStatus

FACTS = json.dumps({"employer": "Example Bank", "language": "en"})
SECRET = "I worked at Secret Corp"


class _Response(io.BytesIO):
    """A urlopen response: BytesIO already reads and closes."""


class _Urlopen:
    """Fails with ``status`` for ``failures`` calls, then answers."""

    def __init__(self, *, status=None, error=None, failures=99, output=None):
        self.status, self.error, self.failures = status, error, failures
        self.output = output or [_message(FACTS)]
        self.payloads: list[dict] = []

    def __call__(self, request, timeout=None):
        self.payloads.append(json.loads(request.data))
        if self.status and len(self.payloads) <= self.failures:
            body = self.error if isinstance(self.error, bytes) else json.dumps(
                {"error": self.error or {}}
            ).encode()
            raise urllib.error.HTTPError(
                request.full_url, self.status, "error", {}, io.BytesIO(body)
            )
        return _Response(json.dumps({"output": self.output}).encode())


def _message(text: str, phase: str | None = None) -> dict:
    item: dict = {"type": "message", "content": [{"type": "output_text", "text": text}]}
    if phase:
        item["phase"] = phase
    return item


def _extractor(monkeypatch, urlopen: _Urlopen, **config) -> LlmFactExtractor:
    monkeypatch.setattr("urllib.request.urlopen", urlopen)
    return LlmFactExtractor(
        OpenAiClient(LlmConfig(api_key="test-key", **config)),
        retry_policy=RetryPolicy(max_attempts=3),
        sleeper=lambda _: None,
    )


# --- Retry classification ------------------------------------------------------


@pytest.mark.parametrize("status", [400, 401, 403, 404, 422])
def test_permanent_rejections_are_not_retried(monkeypatch, status):
    urlopen = _Urlopen(status=status)
    with pytest.raises(ExtractionError) as caught:
        _extractor(monkeypatch, urlopen).extract("msg")
    assert len(urlopen.payloads) == 1
    # The API marks an error retryable for Java from the type or its cause.
    assert not isinstance(caught.value, TransientExtractionError)
    assert not isinstance(caught.value.__cause__, TransientExtractionError)


@pytest.mark.parametrize("status", [408, 429, 500, 503])
def test_transient_statuses_are_retried_until_success(monkeypatch, status):
    urlopen = _Urlopen(status=status, failures=2)
    facts = _extractor(monkeypatch, urlopen).extract("msg")
    assert facts["employer"] == "Example Bank"
    assert len(urlopen.payloads) == 3


def test_exhausted_transient_failure_stays_retryable_for_java(monkeypatch):
    urlopen = _Urlopen(status=503)
    with pytest.raises(ExtractionError) as caught:
        _extractor(monkeypatch, urlopen).extract("msg")
    assert len(urlopen.payloads) == 3
    assert isinstance(caught.value.__cause__, TransientExtractionError)


def test_exhausted_quota_is_not_retried(monkeypatch):
    urlopen = _Urlopen(status=429, error={"code": "insufficient_quota"})
    with pytest.raises(ExtractionError):
        _extractor(monkeypatch, urlopen).extract("msg")
    assert len(urlopen.payloads) == 1


def test_network_failure_is_still_retried(monkeypatch):
    calls = []

    def refuse(request, timeout=None):
        calls.append(1)
        raise urllib.error.URLError("connection refused")

    extractor = _extractor(monkeypatch, _Urlopen())
    monkeypatch.setattr("urllib.request.urlopen", refuse)
    with pytest.raises(ExtractionError):
        extractor.extract("msg")
    assert len(calls) == 3


def test_interview_turn_stays_recoverable_on_a_permanent_rejection(monkeypatch):
    extractor = _extractor(monkeypatch, _Urlopen(status=404))
    state = InterviewState(status=InterviewStatus.IN_PROGRESS)
    response = InterviewFlow(extractor).handle_turn(state, "msg")
    assert response.type is ResponseType.MESSAGE
    assert state.facts == {}


# --- Logging: status and identifiers, never content ----------------------------


def test_rejection_logs_status_and_identifiers(monkeypatch, caplog):
    error = {"code": "model_not_found", "param": "model", "message": SECRET}
    with caplog.at_level(logging.WARNING, logger="career_agent.extraction"):
        with pytest.raises(ExtractionError) as caught:
            _extractor(monkeypatch, _Urlopen(status=404, error=error)).extract(SECRET)
    assert "status=404 code=model_not_found param=model" in caplog.text
    assert "Secret Corp" not in caplog.text
    assert "Secret Corp" not in str(caught.value)


@pytest.mark.parametrize(
    "error", [{"code": SECRET, "param": SECRET}, {"code": 7}, b"<html>", b"[]", b"\xff"]
)
def test_unsafe_or_unreadable_error_bodies_are_not_logged(monkeypatch, caplog, error):
    with caplog.at_level(logging.WARNING, logger="career_agent.extraction"):
        with pytest.raises(ExtractionError):
            _extractor(monkeypatch, _Urlopen(status=400, error=error)).extract("msg")
    assert "status=400 code=none param=none" in caplog.text
    assert "Secret Corp" not in caplog.text


# --- Reasoning effort and temperature ------------------------------------------


@pytest.mark.parametrize("effort", ["low", "medium", "high", "xhigh", "max"])
def test_reasoning_effort_replaces_temperature(monkeypatch, effort):
    urlopen = _Urlopen()
    _extractor(monkeypatch, urlopen, model="gpt-6-luna", reasoning_effort=effort).extract("m")
    assert urlopen.payloads[0]["reasoning"] == {"effort": effort}
    assert "temperature" not in urlopen.payloads[0]


def test_effort_none_keeps_temperature(monkeypatch):
    urlopen = _Urlopen()
    _extractor(monkeypatch, urlopen, reasoning_effort="none").extract("msg")
    assert urlopen.payloads[0]["reasoning"] == {"effort": "none"}
    assert urlopen.payloads[0]["temperature"] == 0


def test_default_request_has_no_reasoning_setting(monkeypatch):
    urlopen = _Urlopen()
    _extractor(monkeypatch, urlopen).extract("msg")
    assert "reasoning" not in urlopen.payloads[0]
    assert urlopen.payloads[0]["temperature"] == 0


def test_reasoning_effort_is_env_driven(monkeypatch):
    monkeypatch.setenv("CAREER_AGENT_LLM_REASONING_EFFORT", " Low ")
    assert LlmConfig.from_env().reasoning_effort == "low"


# --- Answer selection ----------------------------------------------------------


@pytest.mark.parametrize("notes", ["", "We need output JSON.", FACTS + "</assistant>"])
def test_commentary_before_the_answer_is_ignored(monkeypatch, notes):
    output = [_message(notes, "commentary"), _message(FACTS, "final_answer")]
    facts = _extractor(monkeypatch, _Urlopen(output=output)).extract("msg")
    assert facts["employer"] == "Example Bank"


def test_final_answer_wins_over_an_unmarked_message(monkeypatch):
    output = [_message("notes"), _message(FACTS, "final_answer")]
    facts = _extractor(monkeypatch, _Urlopen(output=output)).extract("msg")
    assert facts["employer"] == "Example Bank"


def test_reasoning_item_before_the_answer_is_ignored(monkeypatch):
    output = [{"type": "reasoning", "summary": []}, _message(FACTS)]
    facts = _extractor(monkeypatch, _Urlopen(output=output)).extract("msg")
    assert facts["employer"] == "Example Bank"


def test_commentary_alone_is_a_failed_extraction(monkeypatch):
    urlopen = _Urlopen(output=[_message(FACTS, "commentary")])
    with pytest.raises(ExtractionError):
        _extractor(monkeypatch, urlopen).extract("msg")
    assert len(urlopen.payloads) == 1
