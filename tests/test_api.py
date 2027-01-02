"""Tests for the internal turn endpoint (career-profile-persistence.md §8).

The FastAPI TestClient runs the app in-process (no sockets), with a
scripted extractor: every case is deterministic, and the assertions
pin the contract the Java client relies on: typed error bodies,
the credential boundary, contract versioning, merged facts, and the
stateless pending-proposal behavior.
"""

from __future__ import annotations

import inspect

import pytest
from fastapi.testclient import TestClient

from career_agent.api import create_app
from career_agent.interview import ExtractionError, InterviewFlow
from testing_app import (
    NullAudioSynthesizer,
    NullAudioTranscriber,
    NullResumeExtractor,
    create_test_app,
)

CREDENTIAL = "test-secret"
HEADERS = {"X-Internal-Credential": CREDENTIAL}
TURN_URL = "/internal/v1/interview/turn"

# Stored guided dates are canonical "Month YYYY" (2026-12-28), so the
# fixtures carry the canonical form the flow returns.
FOUR_FACTS = {
    "employer": "Example Bank",
    "job_title": "Software Engineer",
    "start_date": "January 2021",
    "end_date": "December 2023",
}
FULL_FACTS = {**FOUR_FACTS, "responsibilities": "Built data platforms"}


class ScriptedExtractor:
    """Fake FactExtractor: records calls, returns scripted facts or raises."""

    def __init__(self, result: dict[str, str] | None = None, error: Exception | None = None):
        self._result = result or {}
        self._error = error
        self.messages: list[str] = []

    def extract(self, message: str) -> dict[str, str]:
        self.messages.append(message)
        if self._error is not None:
            raise self._error
        return dict(self._result)


@pytest.fixture(autouse=True)
def _credential_configured(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CAREER_AGENT_INTERNAL_CREDENTIAL", CREDENTIAL)


def make_client(extractor: ScriptedExtractor) -> TestClient:
    # The turn endpoint never touches resume extraction or audio
    # transcription; the null fakes guard that wiring instead of
    # silently standing in.
    return TestClient(
        create_app(
            InterviewFlow(extractor),
            NullResumeExtractor(),
            NullAudioTranscriber(),
            NullAudioSynthesizer(),
        ),
        raise_server_exceptions=False,
    )


def turn_payload(**overrides: object) -> dict:
    payload: dict = {
        "contractVersion": "1",
        "sessionId": "44444444-4444-4444-4444-444444444444",
        "sessionVersion": 3,
        "status": "IN_PROGRESS",
        "facts": {},
        "pendingProposal": None,
        "userMessage": "I worked at Example Bank",
        "correlationId": "corr-123",
    }
    payload.update(overrides)
    return payload


def post(client: TestClient, payload: dict, headers: dict | None = HEADERS):
    return client.post(TURN_URL, json=payload, headers=headers)


def test_root_returns_status_without_credential() -> None:
    client = make_client(ScriptedExtractor())

    response = client.get("/")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "service": "career-agent"}


def test_follow_up_turn_returns_merged_facts() -> None:
    client = make_client(ScriptedExtractor({"employer": "Example Bank"}))

    response = post(client, turn_payload())

    assert response.status_code == 200
    body = response.json()
    assert body["type"] == "follow_up"
    assert body["proposal"] is None
    assert body["facts"] == {"employer": "Example Bank"}
    assert body["contractVersion"] == "1"


def test_turn_response_carries_the_interview_language() -> None:
    client = make_client(ScriptedExtractor({"employer": "Example Bank"}))

    response = post(client, turn_payload())

    assert response.status_code == 200
    assert response.json()["language"] == "en"


def test_request_language_is_used_and_returned() -> None:
    # The Java backend persists the language and sends it back on later
    # turns; the flow answers in it without re-detecting.
    client = make_client(ScriptedExtractor({"employer": "Example Bank"}))

    response = post(client, turn_payload(language="pt"))

    assert response.status_code == 200
    body = response.json()
    assert body["language"] == "pt"
    assert body["text"] == "Qual era o seu cargo nessa empresa?"


def test_detected_language_is_returned_when_the_request_has_none() -> None:
    # First turn: no language persisted yet, so the flow detects it from
    # this turn's extraction and returns it for the backend to persist.
    client = make_client(
        ScriptedExtractor({"employer": "Lumo Angola", "language": "pt"})
    )

    response = post(client, turn_payload(userMessage="Trabalhei na Lumo Angola."))

    assert response.status_code == 200
    body = response.json()
    assert body["language"] == "pt"
    assert body["text"] == "Qual era o seu cargo nessa empresa?"


def test_sufficient_information_returns_a_pending_proposal() -> None:
    client = make_client(ScriptedExtractor({"responsibilities": "Built data platforms"}))

    response = post(client, turn_payload(facts=FOUR_FACTS))

    assert response.status_code == 200
    body = response.json()
    assert body["type"] == "proposal"
    assert body["proposal"]["category"] == "WORK_EXPERIENCE"
    assert body["proposal"]["confirmationStatus"] == "PENDING"
    assert body["facts"] == FULL_FACTS


def test_wrong_contract_version_is_a_contract_violation() -> None:
    client = make_client(ScriptedExtractor())

    response = post(client, turn_payload(contractVersion="2"))

    assert response.status_code == 400
    assert response.json() == {
        "error": {"code": "UNSUPPORTED_CONTRACT_VERSION", "retryable": False}
    }


def test_missing_or_wrong_credential_is_unauthorized() -> None:
    client = make_client(ScriptedExtractor())

    assert post(client, turn_payload(), headers=None).status_code == 401
    assert post(client, turn_payload(), headers={"X-Internal-Credential": "nope"}).status_code == 401
    assert post(client, turn_payload(), headers={"X-Internal-Credential": "nope"}).json() == {
        "error": {"code": "UNAUTHORIZED", "retryable": False}
    }


def test_unconfigured_credential_fails_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CAREER_AGENT_INTERNAL_CREDENTIAL")
    client = make_client(ScriptedExtractor())

    response = post(client, turn_payload())

    assert response.status_code == 500
    assert response.json()["error"]["code"] == "INTERNAL_AUTH_NOT_CONFIGURED"


def test_malformed_requests_are_contract_violations() -> None:
    client = make_client(ScriptedExtractor())

    missing_message = turn_payload()
    del missing_message["userMessage"]
    assert post(client, missing_message).status_code == 400

    assert post(client, turn_payload(status="BOGUS")).status_code == 400
    assert post(client, turn_payload(status="BOGUS")).json() == {
        "error": {"code": "INVALID_REQUEST", "retryable": False}
    }


def test_unknown_fact_field_in_request_is_a_contract_violation() -> None:
    client = make_client(ScriptedExtractor())

    response = post(client, turn_payload(facts={"salary": "100000"}))

    assert response.status_code == 400
    assert response.json()["error"]["code"] == "INVALID_REQUEST"


def test_pending_proposal_blocks_the_turn_without_extracting() -> None:
    extractor = ScriptedExtractor({"employer": "Other Bank"})
    client = make_client(extractor)

    response = post(
        client,
        turn_payload(
            status="AWAITING_CONFIRMATION",
            facts=FULL_FACTS,
            pendingProposal={"category": "WORK_EXPERIENCE", "facts": FULL_FACTS},
            userMessage="actually, change the employer",
        ),
    )

    assert response.status_code == 200
    body = response.json()
    assert body["type"] == "message"
    # nothing was extracted or merged while a proposal awaits a decision
    assert extractor.messages == []
    assert body["facts"] == FULL_FACTS


def test_extraction_failure_is_a_recoverable_turn_not_a_500() -> None:
    client = make_client(ScriptedExtractor(error=ExtractionError("provider down")))

    response = post(client, turn_payload(facts=FOUR_FACTS))

    assert response.status_code == 200
    body = response.json()
    assert body["type"] == "message"
    assert body["facts"] == FOUR_FACTS


def test_unexpected_failure_is_a_retryable_500() -> None:
    client = make_client(ScriptedExtractor(error=RuntimeError("boom")))

    response = post(client, turn_payload())

    assert response.status_code == 500
    assert response.json() == {"error": {"code": "INTERNAL_ERROR", "retryable": True}}


def test_terminal_session_answers_without_extracting() -> None:
    extractor = ScriptedExtractor({"employer": "Example Bank"})
    client = make_client(extractor)

    response = post(client, turn_payload(status="COMPLETED", facts=FULL_FACTS))

    assert response.status_code == 200
    body = response.json()
    assert body["type"] == "message"
    assert body["facts"] == FULL_FACTS
    assert extractor.messages == []


# --- scripted extractor (test-only factory) ---

SCRIPTED_SEQUENCE = (
    '[{"employer": "Example Bank"}, '
    '{"job_title": "Software Engineer", "start_date": "Jan 2021", '
    '"end_date": "Dec 2023", "responsibilities": "Built data platforms"}]'
)


def make_scripted_client(scripted_facts_json: str | None = None, invalid: bool = False) -> TestClient:
    """App built by the test factory, with scripted facts passed explicitly."""
    return TestClient(
        create_test_app(
            scripted_facts_json=scripted_facts_json,
            scripted_invalid_response=invalid,
        ),
        raise_server_exceptions=False,
    )


def test_scripted_facts_sequence_drives_two_turns() -> None:
    client = make_scripted_client(SCRIPTED_SEQUENCE)

    first = post(client, turn_payload())
    assert first.status_code == 200
    assert first.json()["type"] == "follow_up"
    assert first.json()["facts"] == {"employer": "Example Bank"}

    # the second turn's extraction adds the remaining facts; the
    # employer survives because Java reconstructs the state from
    # durable facts and sends it back
    second = post(
        client,
        turn_payload(facts={"employer": "Example Bank"}, sessionVersion=1),
    )
    assert second.status_code == 200
    body = second.json()
    assert body["type"] == "proposal"
    assert body["facts"] == FULL_FACTS


def test_scripted_single_object_repeats_every_turn() -> None:
    client = make_scripted_client('{"employer": "Example Bank"}')

    for _ in range(2):
        response = post(client, turn_payload())
        assert response.json()["facts"] == {"employer": "Example Bank"}


def test_scripted_invalid_facts_fail_fast_at_startup() -> None:
    with pytest.raises(ValueError):
        create_test_app('{"salary": "100000"}')

    with pytest.raises(ValueError):
        create_test_app("not json")


def test_create_app_ignores_scripted_env_vars(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # There is no env-var precedence anymore: create_app takes its
    # dependencies explicitly, so a scripted env var cannot change
    # what an injected flow extracts. The scripted mode lives only in
    # the test factory.
    monkeypatch.setenv(
        "CAREER_AGENT_SCRIPTED_FACTS_JSON", '{"employer": "Example Bank"}'
    )
    client = make_client(ScriptedExtractor({}))

    response = post(client, turn_payload())

    assert response.json()["facts"] == {}


def test_create_app_has_no_invalid_response_mode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The boundary pin: production create_app takes no invalid-response
    # switch at all, so even with both scripted env vars set, an app
    # built by plain create_app answers a turn normally, never with the
    # bogus body. The malformed-response scenario lives only in the test
    # factory (create_test_app).
    assert "invalid_response" not in inspect.signature(create_app).parameters
    monkeypatch.setenv("CAREER_AGENT_SCRIPTED_FACTS_JSON", '{"employer": "Example Bank"}')
    monkeypatch.setenv("CAREER_AGENT_SCRIPTED_INVALID_RESPONSE", "1")
    client = make_client(ScriptedExtractor({"employer": "Example Bank"}))

    response = post(client, turn_payload())

    assert response.status_code == 200
    body = response.json()
    assert body["type"] == "follow_up"
    assert body["facts"] == {"employer": "Example Bank"}


def test_scripted_invalid_response_mode() -> None:
    client = make_scripted_client(invalid=True)

    response = post(client, turn_payload())

    assert response.status_code == 200
    assert response.json()["type"] == "bogus_type"
