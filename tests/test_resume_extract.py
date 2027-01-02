"""Tests for the internal resume extract endpoint and resume prompt.

The FastAPI TestClient runs the app in-process (no sockets), with a
fake resume extractor: every case is deterministic, and the
assertions pin the contract the Java client relies on. The Java
backend downloads the uploaded resume and extracts its text itself,
so this endpoint only ever sees text: the typed error bodies, the
credential boundary, contract versioning, the 30000 character limit,
and the most-recent-experience-only rule.

The extraction tests below use a fake LLM client with canned JSON,
so they pin what the resume prompt asks for and what
``extract_resume`` returns for it. They cannot prove the real model
picks the most recent job out of a resume: that is the live
verification still owed on production with an uploaded CV.
"""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from career_agent.api import (
    MAX_RESUME_TEXT_CHARS,
    create_app,
)
from career_agent.interview import ExtractionError, InterviewFlow, NullFactExtractor
from career_agent.llm_extractor import (
    RESUME_EXTRACTION_PROMPT_VERSION,
    RESUME_EXTRACTION_SYSTEM_PROMPT,
    LlmFactExtractor,
    RetryPolicy,
    TransientExtractionError,
)
from testing_app import NullAudioSynthesizer, NullAudioTranscriber, create_test_app

CREDENTIAL = "test-secret"
HEADERS = {"X-Internal-Credential": CREDENTIAL}
RESUME_URL = "/internal/v1/resume/extract"
CORRELATION_ID = "55555555-5555-5555-5555-555555555555"

FULL_FACTS = {
    "employer": "Example Bank",
    "job_title": "Software Engineer",
    "start_date": "Jan 2021",
    "end_date": "Dec 2023",
    "responsibilities": "Built data platforms",
}


class FakeResumeExtractor:
    """Fake resume extractor: records calls, returns scripted facts or raises."""

    def __init__(self, result: dict[str, str] | None = None, error: Exception | None = None):
        self._result = result or {}
        self._error = error
        self.texts: list[str] = []

    def extract_resume(self, resume_text: str) -> dict[str, str]:
        self.texts.append(resume_text)
        if self._error is not None:
            raise self._error
        return dict(self._result)


class FakeLlmClient:
    """Returns a canned raw response (or raises), like a provider would."""

    def __init__(self, response: str | Exception) -> None:
        self._response = response
        self.calls: list[tuple[str, str]] = []

    def complete(self, *, system: str, user: str) -> str:
        self.calls.append((system, user))
        if isinstance(self._response, Exception):
            raise self._response
        return self._response


def _json(payload: dict) -> str:
    return json.dumps(payload)


@pytest.fixture(autouse=True)
def _credential_configured(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CAREER_AGENT_INTERNAL_CREDENTIAL", CREDENTIAL)


def make_client(extractor: FakeResumeExtractor) -> TestClient:
    # The resume endpoint never touches the interview flow or audio
    # transcription; the null fakes keep the wiring honest instead of
    # silently standing in.
    return TestClient(
        create_app(
            InterviewFlow(NullFactExtractor()),
            extractor,
            NullAudioTranscriber(),
            NullAudioSynthesizer(),
        ),
        raise_server_exceptions=False,
    )


def resume_payload(**overrides: object) -> dict:
    payload: dict = {
        "contractVersion": "1",
        "resumeText": "Maria Silva\nSoftware Engineer at Example Bank, Jan 2021 to Dec 2023.",
        "correlationId": CORRELATION_ID,
    }
    payload.update(overrides)
    return payload


def post(client: TestClient, payload: dict, headers: dict | None = HEADERS):
    return client.post(RESUME_URL, json=payload, headers=headers)


# --- Endpoint: happy path ----------------------------------------------------


def test_happy_path_returns_the_extracted_facts() -> None:
    extractor = FakeResumeExtractor(FULL_FACTS)
    client = make_client(extractor)

    response = post(client, resume_payload())

    assert response.status_code == 200
    assert response.json() == {"facts": FULL_FACTS, "contractVersion": "1"}
    assert extractor.texts == [resume_payload()["resumeText"]]


def test_missing_fields_are_null_not_omitted() -> None:
    client = make_client(FakeResumeExtractor({"employer": "Example Bank"}))

    response = post(client, resume_payload())

    assert response.status_code == 200
    assert response.json()["facts"] == {
        "employer": "Example Bank",
        "job_title": None,
        "start_date": None,
        "end_date": None,
        "responsibilities": None,
    }


def test_unknown_fact_fields_are_dropped() -> None:
    client = make_client(
        FakeResumeExtractor({"employer": "Example Bank", "salary": "100000"})
    )

    response = post(client, resume_payload())

    assert response.status_code == 200
    assert "salary" not in response.json()["facts"]
    assert response.json()["facts"]["employer"] == "Example Bank"


def test_blank_fact_values_are_null() -> None:
    client = make_client(
        FakeResumeExtractor({"employer": "  ", "job_title": "Software Engineer"})
    )

    response = post(client, resume_payload())

    assert response.status_code == 200
    facts = response.json()["facts"]
    assert facts["employer"] is None
    assert facts["job_title"] == "Software Engineer"


def test_exactly_30000_characters_is_accepted() -> None:
    client = make_client(FakeResumeExtractor({}))

    response = post(client, resume_payload(resumeText="x" * MAX_RESUME_TEXT_CHARS))

    assert response.status_code == 200
    assert response.json()["facts"] == {
        "employer": None,
        "job_title": None,
        "start_date": None,
        "end_date": None,
        "responsibilities": None,
    }


# --- Endpoint: credential and validation --------------------------------------


def test_missing_or_wrong_credential_is_unauthorized() -> None:
    client = make_client(FakeResumeExtractor())

    assert post(client, resume_payload(), headers=None).status_code == 401
    assert post(client, resume_payload(), headers={"X-Internal-Credential": "nope"}).status_code == 401
    assert post(client, resume_payload(), headers={"X-Internal-Credential": "nope"}).json() == {
        "error": {"code": "UNAUTHORIZED", "retryable": False}
    }


def test_unconfigured_credential_fails_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CAREER_AGENT_INTERNAL_CREDENTIAL")
    client = make_client(FakeResumeExtractor())

    response = post(client, resume_payload())

    assert response.status_code == 500
    assert response.json()["error"]["code"] == "INTERNAL_AUTH_NOT_CONFIGURED"


def test_wrong_contract_version_is_a_contract_violation() -> None:
    client = make_client(FakeResumeExtractor())

    response = post(client, resume_payload(contractVersion="2"))

    assert response.status_code == 400
    assert response.json() == {
        "error": {"code": "UNSUPPORTED_CONTRACT_VERSION", "retryable": False}
    }


def test_blank_resume_text_is_a_contract_violation() -> None:
    client = make_client(FakeResumeExtractor())

    assert post(client, resume_payload(resumeText="")).status_code == 400
    assert post(client, resume_payload(resumeText="   ")).status_code == 400
    assert post(client, resume_payload(resumeText="")).json() == {
        "error": {"code": "INVALID_REQUEST", "retryable": False}
    }


def test_over_long_resume_text_is_a_contract_violation() -> None:
    extractor = FakeResumeExtractor(FULL_FACTS)
    client = make_client(extractor)

    response = post(client, resume_payload(resumeText="x" * (MAX_RESUME_TEXT_CHARS + 1)))

    assert response.status_code == 400
    assert response.json()["error"]["code"] == "INVALID_REQUEST"
    assert extractor.texts == []


def test_malformed_requests_are_contract_violations() -> None:
    client = make_client(FakeResumeExtractor())

    missing_text = resume_payload()
    del missing_text["resumeText"]
    assert post(client, missing_text).status_code == 400

    missing_correlation = resume_payload()
    del missing_correlation["correlationId"]
    assert post(client, missing_correlation).status_code == 400

    assert post(client, resume_payload(correlationId="not-a-uuid")).status_code == 400
    assert post(client, resume_payload(correlationId="not-a-uuid")).json() == {
        "error": {"code": "INVALID_REQUEST", "retryable": False}
    }


# --- Endpoint: extraction failures --------------------------------------------


def test_extraction_failure_is_a_non_retryable_500() -> None:
    client = make_client(FakeResumeExtractor(error=ExtractionError("bad output")))

    response = post(client, resume_payload())

    assert response.status_code == 500
    assert response.json() == {
        "error": {"code": "EXTRACTION_FAILED", "retryable": False}
    }


def test_transient_extraction_failure_is_a_retryable_500() -> None:
    client = make_client(
        FakeResumeExtractor(error=TransientExtractionError("provider down"))
    )

    response = post(client, resume_payload())

    assert response.status_code == 500
    assert response.json() == {
        "error": {"code": "EXTRACTION_FAILED", "retryable": True}
    }


def test_unexpected_failure_is_a_retryable_500() -> None:
    client = make_client(FakeResumeExtractor(error=RuntimeError("boom")))

    response = post(client, resume_payload())

    assert response.status_code == 500
    assert response.json() == {"error": {"code": "INTERNAL_ERROR", "retryable": True}}


# --- Scripted extractor (test-only factory) ---------------------------


def make_scripted_client(scripted_facts_json: str | None = None, invalid: bool = False) -> TestClient:
    """App built by the test factory, with scripted facts passed explicitly."""
    return TestClient(
        create_test_app(
            scripted_facts_json=scripted_facts_json,
            scripted_invalid_response=invalid,
        ),
        raise_server_exceptions=False,
    )


def test_scripted_facts_return_the_first_fact_set() -> None:
    client = make_scripted_client(
        '[{"employer": "Example Bank"}, {"employer": "Other Bank"}]'
    )

    response = post(client, resume_payload())

    assert response.status_code == 200
    assert response.json()["facts"]["employer"] == "Example Bank"


def test_scripted_single_object_repeats_every_call() -> None:
    client = make_scripted_client('{"employer": "Example Bank"}')

    for _ in range(2):
        response = post(client, resume_payload())
        assert response.json()["facts"]["employer"] == "Example Bank"


def test_create_app_ignores_scripted_env_vars(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # There is no env-var precedence anymore: create_app takes its
    # dependencies explicitly, so a scripted env var cannot change
    # what an injected extractor returns. The scripted mode lives only
    # in the test factory. Setting the invalid-response var too proves
    # the resume endpoint has no invalid-response mode either: with the
    # old flag the bogus body would carry an empty facts map and this
    # lookup would fail.
    monkeypatch.setenv(
        "CAREER_AGENT_SCRIPTED_FACTS_JSON", '{"employer": "Example Bank"}'
    )
    monkeypatch.setenv("CAREER_AGENT_SCRIPTED_INVALID_RESPONSE", "1")
    client = make_client(FakeResumeExtractor({}))

    response = post(client, resume_payload())

    assert response.json()["facts"]["employer"] is None


def test_scripted_invalid_response_mode() -> None:
    client = make_scripted_client(invalid=True)

    response = post(client, resume_payload())

    assert response.status_code == 200
    assert response.json()["type"] == "bogus_type"


# --- Resume prompt and extraction ---------------------------------------------


MULTI_JOB_RESUME = (
    "Maria Silva\n"
    "Software Engineer, Example Bank, Jan 2021 to present. Built data platforms.\n"
    "Junior Developer, Other Bank, Jun 2018 to Dec 2020. Wrote reports."
)

MOST_RECENT_FACTS = {
    "employer": "Example Bank",
    "job_title": "Software Engineer",
    "start_date": "Jan 2021",
    "end_date": "present",
    "responsibilities": "Built data platforms",
}


def test_resume_prompt_is_versioned_and_names_the_most_recent_rule() -> None:
    assert RESUME_EXTRACTION_PROMPT_VERSION == "1"
    assert "MOST RECENT" in RESUME_EXTRACTION_SYSTEM_PROMPT
    assert "one experience only" in RESUME_EXTRACTION_SYSTEM_PROMPT
    assert "Never invent" in RESUME_EXTRACTION_SYSTEM_PROMPT
    assert "present" in RESUME_EXTRACTION_SYSTEM_PROMPT


def test_extract_resume_uses_the_resume_prompt_not_the_interview_prompt() -> None:
    client = FakeLlmClient(_json(MOST_RECENT_FACTS))
    extractor = LlmFactExtractor(client)

    facts = extractor.extract_resume(MULTI_JOB_RESUME)

    assert facts == MOST_RECENT_FACTS
    assert len(client.calls) == 1
    system, user = client.calls[0]
    assert system == RESUME_EXTRACTION_SYSTEM_PROMPT
    assert user == MULTI_JOB_RESUME


def test_extract_resume_returns_the_most_recent_experience_only() -> None:
    # The canned output is what the prompt asks the model for: the most
    # recent job, with no trace of the older one.
    client = FakeLlmClient(_json(MOST_RECENT_FACTS))
    extractor = LlmFactExtractor(client)

    facts = extractor.extract_resume(MULTI_JOB_RESUME)

    assert facts["employer"] == "Example Bank"
    assert "Other Bank" not in facts.values()
    assert "Junior Developer" not in facts.values()
    assert len(facts) == 5


def test_current_job_yields_end_date_present() -> None:
    client = FakeLlmClient(
        _json(
            {
                "employer": "Example Bank",
                "job_title": "Software Engineer",
                "start_date": "Jan 2021",
                "end_date": "present",
                "responsibilities": "Built data platforms",
            }
        )
    )

    facts = LlmFactExtractor(client).extract_resume(
        "Software Engineer, Example Bank, Jan 2021 to present."
    )

    assert facts["end_date"] == "present"


def test_missing_fields_are_not_invented() -> None:
    client = FakeLlmClient(
        _json(
            {
                "employer": "Example Bank",
                "job_title": None,
                "start_date": None,
                "end_date": None,
                "responsibilities": None,
            }
        )
    )

    facts = LlmFactExtractor(client).extract_resume("Example Bank")

    assert facts == {"employer": "Example Bank"}


def test_malformed_resume_output_is_an_extraction_error() -> None:
    extractor = LlmFactExtractor(FakeLlmClient("not json at all"))

    with pytest.raises(ExtractionError):
        extractor.extract_resume("anything")


def test_unknown_field_in_resume_output_is_an_extraction_error() -> None:
    extractor = LlmFactExtractor(
        FakeLlmClient(_json({"employer": "X", "salary": "100k"}))
    )

    with pytest.raises(ExtractionError):
        extractor.extract_resume("anything")


def test_transient_resume_failures_are_retried_until_success() -> None:
    class SequenceLlmClient:
        def __init__(self, *steps: str | Exception) -> None:
            self._steps = list(steps)
            self.calls = 0

        def complete(self, *, system: str, user: str) -> str:
            self.calls += 1
            step = self._steps.pop(0)
            if isinstance(step, Exception):
                raise step
            return step

    client = SequenceLlmClient(
        TransientExtractionError("timeout"),
        _json({"employer": "Example Bank"}),
    )
    extractor = LlmFactExtractor(
        client, retry_policy=RetryPolicy(max_attempts=3), sleeper=lambda _: None
    )

    facts = extractor.extract_resume("Example Bank")

    assert facts == {"employer": "Example Bank"}
    assert client.calls == 2
