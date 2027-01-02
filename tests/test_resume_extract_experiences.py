"""Tests for the Quick Build multi-experience extraction endpoint.

The FastAPI TestClient runs the app in-process with a fake extractor,
so the contract Java relies on is pinned deterministically: every
experience in document order, null for unstated fields, the language
hint and detection rules, the credential boundary, contract
versioning, and the 30000 character limit. The extractor tests use a
fake LLM client with canned JSON, so they pin the prompt contract and
the parser; they cannot prove the real model splits a real resume
into the right experiences. That is live verification still owed.
"""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from career_agent.api import MAX_RESUME_TEXT_CHARS, create_app
from career_agent.experience_extraction import (
    EXPERIENCES_EXTRACTION_PROMPT_VERSION,
    EXPERIENCES_EXTRACTION_SYSTEM_PROMPT,
    MAX_EXPERIENCES,
    MAX_SECTION_ENTRIES,
    parse_experiences,
)
from career_agent.interview import ExtractionError, InterviewFlow, NullFactExtractor
from career_agent.llm_extractor import LlmFactExtractor, RetryPolicy, TransientExtractionError
from testing_app import NullAudioSynthesizer, NullAudioTranscriber

CREDENTIAL = "test-secret"
HEADERS = {"X-Internal-Credential": CREDENTIAL}
URL = "/internal/v1/resume/extract-experiences"
CORRELATION_ID = "55555555-5555-5555-5555-555555555555"

BANK = {
    "employer": "Example Bank",
    "job_title": "Software Engineer",
    "start_date": "Jan 2021",
    "end_date": "present",
    "responsibilities": "Built data platforms",
}
SHOP = {"employer": "Example Shop", "job_title": "Developer", "start_date": "Mar 2018"}
EMPTY_SECTIONS = {"education": [], "training": [], "languages": [], "skills": []}
SECTIONS = {
    "education": ["M.S. Computer Science, Example University, 2025"],
    "training": ["AWS Certified Developer, 2023"],
    "languages": ["Portuguese (native)", "English (fluent)"],
    "skills": ["Java", "Spring Boot"],
}


class FakeExperiencesExtractor:
    """Fake extractor: records calls, returns scripted batch or raises."""

    def __init__(self, result=None, error: Exception | None = None):
        self._result = result if result is not None else ([dict(BANK), dict(SHOP)], dict(EMPTY_SECTIONS), "en")
        self._error = error
        self.calls: list[tuple[str, str | None]] = []

    def extract_resume(self, resume_text: str) -> dict[str, str]:
        raise AssertionError("the experiences endpoint never calls extract_resume")

    def extract_experiences(self, resume_text: str, language: str | None = None):
        self.calls.append((resume_text, language))
        if self._error is not None:
            raise self._error
        return self._result


class FakeLlmClient:
    """Returns a canned raw response (or raises), like a provider would."""

    def __init__(self, response: str | Exception):
        self._response = response
        self.calls: list[dict] = []

    def complete(self, *, system: str, user: str, output_schema=None, schema_name="extracted_facts") -> str:
        self.calls.append(
            {"system": system, "user": user, "schema": output_schema, "name": schema_name}
        )
        if isinstance(self._response, Exception):
            raise self._response
        return self._response


@pytest.fixture(autouse=True)
def _credential_configured(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CAREER_AGENT_INTERNAL_CREDENTIAL", CREDENTIAL)


def make_client(extractor: FakeExperiencesExtractor) -> TestClient:
    return TestClient(
        create_app(
            InterviewFlow(NullFactExtractor()),
            extractor,
            NullAudioTranscriber(),
            NullAudioSynthesizer(),
        ),
        raise_server_exceptions=False,
    )


def payload(**overrides: object) -> dict:
    body: dict = {
        "contractVersion": "1",
        "resumeText": "Example Bank, Software Engineer, Jan 2021 to present.",
        "correlationId": CORRELATION_ID,
    }
    body.update(overrides)
    return body


# --- Endpoint: happy path ----------------------------------------------------


def test_returns_every_experience_in_order_with_nulls_for_missing_fields() -> None:
    extractor = FakeExperiencesExtractor()
    response = make_client(extractor).post(URL, json=payload(), headers=HEADERS)

    assert response.status_code == 200
    body = response.json()
    assert body["contractVersion"] == "1"
    assert body["language"] == "en"
    assert body["experiences"][0] == BANK
    assert body["experiences"][1] == {
        "employer": "Example Shop",
        "job_title": "Developer",
        "start_date": "Mar 2018",
        "end_date": None,
        "responsibilities": None,
    }
    assert extractor.calls == [(payload()["resumeText"], None)]


def test_empty_batch_is_a_valid_result() -> None:
    extractor = FakeExperiencesExtractor(result=([], dict(EMPTY_SECTIONS), None))
    response = make_client(extractor).post(URL, json=payload(), headers=HEADERS)
    assert response.status_code == 200
    assert response.json()["experiences"] == []
    assert response.json()["language"] is None


def test_language_hint_is_forwarded_and_used_when_detection_is_absent() -> None:
    extractor = FakeExperiencesExtractor(result=([dict(BANK)], dict(EMPTY_SECTIONS), None))
    response = make_client(extractor).post(
        URL, json=payload(language="pt-BR"), headers=HEADERS
    )
    assert response.status_code == 200
    assert response.json()["language"] == "pt"
    assert extractor.calls[0][1] == "pt"


def test_detected_language_wins_over_the_hint() -> None:
    extractor = FakeExperiencesExtractor(result=([dict(BANK)], dict(EMPTY_SECTIONS), "pt"))
    response = make_client(extractor).post(
        URL, json=payload(language="en"), headers=HEADERS
    )
    assert response.json()["language"] == "pt"


def test_unknown_fact_fields_are_dropped() -> None:
    extractor = FakeExperiencesExtractor(
        result=([{"employer": "Example Bank", "salary": "100000"}], dict(EMPTY_SECTIONS), "en")
    )
    response = make_client(extractor).post(URL, json=payload(), headers=HEADERS)
    assert response.status_code == 200
    assert "salary" not in response.json()["experiences"][0]


# --- Endpoint: contract violations -------------------------------------------


def test_missing_credential_is_401() -> None:
    response = make_client(FakeExperiencesExtractor()).post(URL, json=payload())
    assert response.status_code == 401
    assert response.json()["error"]["code"] == "UNAUTHORIZED"


def test_wrong_contract_version_is_400() -> None:
    response = make_client(FakeExperiencesExtractor()).post(
        URL, json=payload(contractVersion="2"), headers=HEADERS
    )
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "UNSUPPORTED_CONTRACT_VERSION"


def test_unknown_request_field_is_400() -> None:
    response = make_client(FakeExperiencesExtractor()).post(
        URL, json=payload(userId="someone"), headers=HEADERS
    )
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "INVALID_REQUEST"


def test_unsupported_language_hint_is_400() -> None:
    response = make_client(FakeExperiencesExtractor()).post(
        URL, json=payload(language="es"), headers=HEADERS
    )
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "INVALID_REQUEST"


def test_blank_text_is_400_and_never_reaches_the_extractor() -> None:
    extractor = FakeExperiencesExtractor()
    response = make_client(extractor).post(
        URL, json=payload(resumeText="   "), headers=HEADERS
    )
    assert response.status_code == 400
    assert extractor.calls == []


def test_text_over_the_cap_is_400() -> None:
    extractor = FakeExperiencesExtractor()
    response = make_client(extractor).post(
        URL, json=payload(resumeText="x" * (MAX_RESUME_TEXT_CHARS + 1)), headers=HEADERS
    )
    assert response.status_code == 400
    assert extractor.calls == []


def test_extraction_failure_is_500_not_retryable() -> None:
    extractor = FakeExperiencesExtractor(error=ExtractionError("invalid_json: no"))
    response = make_client(extractor).post(URL, json=payload(), headers=HEADERS)
    assert response.status_code == 500
    assert response.json()["error"] == {"code": "EXTRACTION_FAILED", "retryable": False}


def test_transient_extraction_failure_is_500_retryable() -> None:
    extractor = FakeExperiencesExtractor(error=TransientExtractionError("provider down"))
    response = make_client(extractor).post(URL, json=payload(), headers=HEADERS)
    assert response.status_code == 500
    assert response.json()["error"] == {"code": "EXTRACTION_FAILED", "retryable": True}


# --- Extractor: prompt, schema, parser ---------------------------------------


def test_prompt_asks_for_every_experience_and_forbids_invention() -> None:
    prompt = EXPERIENCES_EXTRACTION_SYSTEM_PROMPT
    assert EXPERIENCES_EXTRACTION_PROMPT_VERSION == "3"
    assert "EVERY work experience" in prompt
    assert "Never invent" in prompt
    assert "null" in prompt
    assert "Portuguese" in prompt
    assert "education" in prompt.lower()


def test_extract_experiences_parses_the_batch_and_language() -> None:
    raw = json.dumps(
        {
            "experiences": [
                BANK,
                {
                    "employer": "Banco Exemplo",
                    "job_title": None,
                    "start_date": "março de 2018",
                    "end_date": "present",
                    "responsibilities": None,
                },
            ],
            "language": "pt",
        }
    )
    client = FakeLlmClient(raw)
    experiences, sections, language = LlmFactExtractor(client).extract_experiences("texto", "en")

    assert language == "pt"
    # Dates canonicalize in the detected text language, the guided
    # interview's stored form: "Jan 2021" and "março de 2018" both
    # become Portuguese Month YYYY (2026-12-28 consistency fix).
    assert experiences[0] == {**BANK, "start_date": "Janeiro de 2021"}
    # Missing fields are absent from the fact map, never invented.
    assert experiences[1] == {
        "employer": "Banco Exemplo",
        "start_date": "Março de 2018",
        "end_date": "present",
    }
    # The multi-experience schema rides on the provider call.
    assert client.calls[0]["name"] == "extracted_experiences"
    assert client.calls[0]["schema"]["properties"]["experiences"]["type"] == "array"
    assert client.calls[0]["system"] == EXPERIENCES_EXTRACTION_SYSTEM_PROMPT


def test_extract_experiences_falls_back_to_the_hint_language() -> None:
    raw = json.dumps({"experiences": [], "language": None})
    experiences, sections, language = LlmFactExtractor(
        FakeLlmClient(raw)
    ).extract_experiences("text", "pt")
    assert experiences == []
    assert sections == EMPTY_SECTIONS
    assert language == "pt"


def test_parser_rejects_unknown_fields_without_leaking_values() -> None:
    raw = json.dumps(
        {"experiences": [{"employer": "Secret Bank", "salary": "100000"}], "language": "en"}
    )
    with pytest.raises(ExtractionError) as caught:
        parse_experiences(raw)
    assert "Secret Bank" not in str(caught.value)
    assert "100000" not in str(caught.value)


def test_parser_rejects_a_batch_over_the_cap() -> None:
    raw = json.dumps(
        {"experiences": [{"employer": "Bank"}] * (MAX_EXPERIENCES + 1), "language": "en"}
    )
    with pytest.raises(ExtractionError):
        parse_experiences(raw)


def test_parser_rejects_malformed_json() -> None:
    with pytest.raises(ExtractionError):
        parse_experiences("not json at all")


def test_transient_provider_failure_is_retried_then_raises() -> None:
    client = FakeLlmClient(TransientExtractionError("provider down"))
    extractor = LlmFactExtractor(
        client, retry_policy=RetryPolicy(max_attempts=2), sleeper=lambda _: None
    )
    with pytest.raises(ExtractionError):
        extractor.extract_experiences("text")
    assert len(client.calls) == 2


# --- Sections: endpoint, prompt, parser --------------------------------------


def test_returns_sections_alongside_experiences() -> None:
    extractor = FakeExperiencesExtractor(
        result=([dict(BANK)], {k: list(v) for k, v in SECTIONS.items()}, "en")
    )
    response = make_client(extractor).post(URL, json=payload(), headers=HEADERS)
    assert response.status_code == 200
    assert response.json()["sections"] == SECTIONS


def test_absent_sections_render_as_empty_lists() -> None:
    response = make_client(FakeExperiencesExtractor()).post(
        URL, json=payload(), headers=HEADERS
    )
    assert response.json()["sections"] == EMPTY_SECTIONS


def test_unknown_section_kinds_are_dropped_and_blanks_cleaned() -> None:
    extractor = FakeExperiencesExtractor(
        result=(
            [],
            {"skills": [" Java ", ""], "projects": ["Side project"]},
            "en",
        )
    )
    response = make_client(extractor).post(URL, json=payload(), headers=HEADERS)
    assert response.json()["sections"] == {
        **EMPTY_SECTIONS,
        "skills": ["Java"],
    }


def test_prompt_asks_for_sections_in_english_and_portuguese() -> None:
    prompt = EXPERIENCES_EXTRACTION_SYSTEM_PROMPT
    for heading in ("Education", "Educação", "Formação Profissional",
                    "Languages", "Línguas", "Skills", "Competências"):
        assert heading in prompt
    assert "Never add a proficiency" in prompt
    assert "empty list" in prompt


def test_extract_experiences_parses_sections_and_cleans_entries() -> None:
    raw = json.dumps(
        {
            "experiences": [BANK],
            "sections": {
                "education": [" M.S. Computer Science, Example University "],
                "training": [],
                "languages": ["Portuguese (native)", "  "],
                "skills": ["Java", "Spring Boot"],
            },
            "language": "en",
        }
    )
    experiences, sections, language = LlmFactExtractor(
        FakeLlmClient(raw)
    ).extract_experiences("text", "en")
    assert language == "en"
    assert sections == {
        "education": ["M.S. Computer Science, Example University"],
        "training": [],
        "languages": ["Portuguese (native)"],
        "skills": ["Java", "Spring Boot"],
    }


def test_parser_rejects_unknown_section_kind_without_leaking_values() -> None:
    raw = json.dumps(
        {
            "experiences": [],
            "sections": {"projects": ["Secret Project"]},
            "language": "en",
        }
    )
    with pytest.raises(ExtractionError) as caught:
        parse_experiences(raw)
    assert "Secret Project" not in str(caught.value)


def test_parser_rejects_a_section_over_the_cap() -> None:
    raw = json.dumps(
        {
            "experiences": [],
            "sections": {"skills": ["Java"] * (MAX_SECTION_ENTRIES + 1)},
            "language": "en",
        }
    )
    with pytest.raises(ExtractionError):
        parse_experiences(raw)


@pytest.mark.parametrize(
    "language,start,end,expected_start,expected_end",
    [
        # The owner's 2026-12-28 live case: numeric import beside
        # interview-normalized month names.
        ("en", "06/2023", "Current", "June 2023", "present"),
        ("en", "Jun 2023", "2024-01", "June 2023", "January 2024"),
        ("en", "June 2023", "Present", "June 2023", "present"),
        ("pt", "06/2023", "Atual", "Junho de 2023", "present"),
        ("pt", "junho de 2023", "Presente", "Junho de 2023", "present"),
        ("pt", "março de 2018", "dez 2020", "Março de 2018", "Dezembro de 2020"),
        # Bare years stay bare: no invented month, Java confirmation
        # keeps rejecting them under the existing policy.
        ("en", "2023", "2024", "2023", "2024"),
        ("pt", "2023", None, "2023", None),
    ],
)
def test_imported_dates_normalize_to_canonical_month_year(
    language, start, end, expected_start, expected_end
) -> None:
    raw = json.dumps(
        {
            "experiences": [
                {
                    "employer": "Example Bank",
                    "job_title": "Software Engineer",
                    "start_date": start,
                    "end_date": end,
                    "responsibilities": None,
                }
            ],
            "sections": EMPTY_SECTIONS,
            "language": language,
        }
    )
    experiences, _sections, detected = LlmFactExtractor(
        FakeLlmClient(raw)
    ).extract_experiences("text", None)
    assert detected == language
    assert experiences[0]["start_date"] == expected_start
    if expected_end is None:
        assert "end_date" not in experiences[0]
    else:
        assert experiences[0]["end_date"] == expected_end
