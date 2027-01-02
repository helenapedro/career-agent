"""Endpoint-level tests for malformed LLM configuration.

A typo in a runtime setting (e.g. ``CAREER_AGENT_LLM_TIMEOUT_SECONDS=abc``)
is a permanent configuration error, not a transient provider failure:
both endpoints must answer 500 ``CONFIGURATION_ERROR`` with
``retryable`` false, never the retryable ``INTERNAL_ERROR`` a generic
uncaught exception gets. The settings are read lazily when the
extractor is first built, so the app still starts and serves; only
the extraction requests fail.

The tests build the production app (``composition.create_production_app``)
so they prove what a deployment actually answers, including that the
``ConfigurationError`` handler wins over the generic ``Exception``
handler in ``api.create_app``.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from career_agent.composition import create_production_app

CREDENTIAL = "test-secret"
HEADERS = {"X-Internal-Credential": CREDENTIAL}
TURN_URL = "/internal/v1/interview/turn"
RESUME_URL = "/internal/v1/resume/extract"
CONFIGURATION_ERROR_BODY = {"error": {"code": "CONFIGURATION_ERROR", "retryable": False}}


@pytest.fixture(autouse=True)
def _credential_configured(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CAREER_AGENT_INTERNAL_CREDENTIAL", CREDENTIAL)
    # No provider key: the missing-key case is covered separately, and
    # a key must never be needed for the configuration error to surface.
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)


def _production_client() -> TestClient:
    return TestClient(create_production_app(), raise_server_exceptions=False)


def _turn_payload() -> dict:
    return {
        "contractVersion": "1",
        "sessionId": "44444444-4444-4444-4444-444444444444",
        "sessionVersion": 3,
        "status": "IN_PROGRESS",
        "facts": {},
        "pendingProposal": None,
        "userMessage": "I worked at Example Bank",
        "correlationId": "corr-123",
    }


def _resume_payload() -> dict:
    return {
        "contractVersion": "1",
        "resumeText": "Software Engineer at Example Bank, Jan 2021 to present.",
        "correlationId": "44444444-4444-4444-4444-444444444444",
    }


@pytest.mark.parametrize(
    "name, value",
    [
        ("CAREER_AGENT_LLM_TIMEOUT_SECONDS", "abc"),
        ("CAREER_AGENT_LLM_TEMPERATURE", "3"),
    ],
)
def test_malformed_llm_setting_is_a_non_retryable_configuration_error(
    monkeypatch: pytest.MonkeyPatch, name: str, value: str
) -> None:
    monkeypatch.setenv(name, value)
    client = _production_client()

    turn = client.post(TURN_URL, json=_turn_payload(), headers=HEADERS)
    assert turn.status_code == 500
    assert turn.json() == CONFIGURATION_ERROR_BODY

    resume = client.post(RESUME_URL, json=_resume_payload(), headers=HEADERS)
    assert resume.status_code == 500
    assert resume.json() == CONFIGURATION_ERROR_BODY


def test_missing_openai_key_is_not_a_configuration_error() -> None:
    client = _production_client()

    turn = client.post(TURN_URL, json=_turn_payload(), headers=HEADERS)
    assert turn.status_code == 200
    body = turn.json()
    assert body["type"] == "message"
    assert "error" not in body

    resume = client.post(RESUME_URL, json=_resume_payload(), headers=HEADERS)
    assert resume.status_code == 500
    assert resume.json() == {
        "error": {"code": "EXTRACTION_FAILED", "retryable": False}
    }
