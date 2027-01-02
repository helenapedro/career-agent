"""Tests for the LLM-backed fact extractor (llm_extractor.py).

The LLM's only job is extraction: it must surface facts that are explicit
in the user's message and must not invent missing ones. It never decides
interview completion or confirms facts; that stays with InterviewFlow.

Provider calls are faked at the LlmClient seam. A real-provider test runs
only when OPENAI_API_KEY is set (opt-in integration check).
"""

import json
import os
import urllib.request

import pytest

from career_agent.interview import ExtractionError, InterviewFlow
from career_agent.state import InterviewState
from career_agent.llm_extractor import (
    EXTRACTION_PROMPT_VERSION,
    EXTRACTION_SYSTEM_PROMPT,
    EXTRACTABLE_FIELDS,
    ExtractedFacts,
    LlmConfig,
    LlmFactExtractor,
    build_client,
)
from career_agent.models import ResponseType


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


# --- Extraction contract ------------------------------------------------------


def test_contract_allows_exactly_the_five_fact_fields_plus_language():
    # The fact fields are exactly the five in EXTRACTABLE_FIELDS. The
    # sixth model field, "language", is metadata about the message, not
    # a fact: it never enters the fact map, the stored facts, or the
    # eval scoring. The split is pinned here so a new fact field cannot
    # slip in disguised as metadata.
    assert set(ExtractedFacts.model_fields) == set(EXTRACTABLE_FIELDS) | {"language"}
    assert set(EXTRACTABLE_FIELDS) == {
        "employer",
        "job_title",
        "start_date",
        "end_date",
        "responsibilities",
    }
    assert "language" not in EXTRACTABLE_FIELDS


def test_prompt_forbids_invention_and_names_the_fields():
    assert "Never invent" in EXTRACTION_SYSTEM_PROMPT
    for field in EXTRACTABLE_FIELDS:
        assert field in EXTRACTION_SYSTEM_PROMPT
    assert "language" in EXTRACTION_SYSTEM_PROMPT
    assert "BCP-47" in EXTRACTION_SYSTEM_PROMPT


def test_prompt_version_eight_requires_past_tense_bullets_in_both_languages():
    # Prompt v6, kept in v8: responsibilities are rewritten as concise
    # bullet points with strong action verbs in the professional past
    # tense, in both
    # English and Portuguese, not copied in the user's casual wording.
    # The version is pinned so a prompt change cannot slip in unnoticed.
    assert EXTRACTION_PROMPT_VERSION == "10"
    assert "bullet" in EXTRACTION_SYSTEM_PROMPT
    assert "one responsibility per bullet" in EXTRACTION_SYSTEM_PROMPT
    assert "strong action verb" in EXTRACTION_SYSTEM_PROMPT
    assert "past tense" in EXTRACTION_SYSTEM_PROMPT
    assert "Desenvolvi" in EXTRACTION_SYSTEM_PROMPT
    assert "Automatizei" in EXTRACTION_SYSTEM_PROMPT
    assert "never add a responsibility the user did not state" in EXTRACTION_SYSTEM_PROMPT
    # The before/after examples pin the rewrite in each language.
    assert "I develop software for the company" in EXTRACTION_SYSTEM_PROMPT
    assert "Built software for the company" in EXTRACTION_SYSTEM_PROMPT
    assert "eu desenvolvo software para a empresa" in EXTRACTION_SYSTEM_PROMPT
    assert "Desenvolvi software para a empresa" in EXTRACTION_SYSTEM_PROMPT
    # Prompt v8: Portuguese bullets stay first-person singular in
    # European Portuguese; "Planeei" must never become "Planejou".
    assert "first-person singular past tense" in EXTRACTION_SYSTEM_PROMPT
    assert "never third person" in EXTRACTION_SYSTEM_PROMPT
    assert "European Portuguese (Portugal)" in EXTRACTION_SYSTEM_PROMPT
    assert '"Planeei ciclos de testes" becomes "- Planeei ciclos de testes"' in EXTRACTION_SYSTEM_PROMPT
    assert "softwares" not in EXTRACTION_SYSTEM_PROMPT.replace(
        'never "softwares"', ""
    )
    # Prompt v9 language lock: the owner's 2026-12-28 English live
    # tests got "- Planeei ciclos de testes" back for English input;
    # each language's rules and examples are scoped to that language
    # and the English counter-example pins the exact sentence.
    assert "Language lock" in EXTRACTION_SYSTEM_PROMPT
    assert "never translated into another language" in EXTRACTION_SYSTEM_PROMPT
    assert "Only when the user's message is in English" in EXTRACTION_SYSTEM_PROMPT
    assert "Only when the user's message is in Portuguese" in EXTRACTION_SYSTEM_PROMPT
    assert (
        '"Planned test cycles and wrote test cases for the quality team" '
        'becomes "- Planned test cycles for the quality team"'
    ) in EXTRACTION_SYSTEM_PROMPT
    assert 'never "- Planeei ciclos de testes"' in EXTRACTION_SYSTEM_PROMPT
    # Prompt v7, kept in v9: one stated date is one fact, never both.
    assert "never copy the same date into both" in EXTRACTION_SYSTEM_PROMPT
    assert "states neither: both are null" in EXTRACTION_SYSTEM_PROMPT


def test_unknown_provider_is_rejected():
    with pytest.raises(ExtractionError):
        build_client(LlmConfig(provider="carrier-pigeon", api_key="x"))


def test_missing_api_key_is_a_configuration_error():
    with pytest.raises(ExtractionError):
        build_client(LlmConfig(provider="openai", api_key=""))


# --- Temperature: deterministic extraction for eval ---------------------------

class _FakeHttpResponse:
    """Minimal urlopen response: read() returns the provider body."""

    def __init__(self, body: dict) -> None:
        self._body = json.dumps(body).encode("utf-8")

    def read(self) -> bytes:
        return self._body

    def __enter__(self) -> "_FakeHttpResponse":
        return self

    def __exit__(self, *args: object) -> None:
        return None


class _CapturingUrlopen:
    """Captures the request payload sent to the provider."""

    def __init__(self, output_text: str) -> None:
        self.output_text = output_text
        self.payload: dict | None = None

    def __call__(self, request, timeout=None):
        self.payload = json.loads(request.data.decode("utf-8"))
        body = {
            "output": [
                {"content": [{"type": "output_text", "text": self.output_text}]}
            ]
        }
        return _FakeHttpResponse(body)


def test_openai_request_sends_temperature_zero_by_default(monkeypatch):
    from career_agent.llm_extractor import OpenAiClient

    captured = _CapturingUrlopen(_json({"employer": "Example Bank"}))
    monkeypatch.setattr("urllib.request.urlopen", captured)
    client = OpenAiClient(LlmConfig(provider="openai", api_key="test-key"))

    client.complete(system="sys", user="msg")

    assert captured.payload is not None
    assert captured.payload["temperature"] == 0
    assert captured.payload["model"] == "gpt-4o-mini"


def test_temperature_is_env_driven(monkeypatch):
    from career_agent.llm_extractor import OpenAiClient

    monkeypatch.setenv("CAREER_AGENT_LLM_TEMPERATURE", "0.5")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    config = LlmConfig.from_env()
    assert config.temperature == 0.5

    captured = _CapturingUrlopen(_json({"employer": "Example Bank"}))
    monkeypatch.setattr("urllib.request.urlopen", captured)
    OpenAiClient(config).complete(system="sys", user="msg")

    assert captured.payload is not None
    assert captured.payload["temperature"] == 0.5


def test_temperature_defaults_to_zero_when_env_is_unset(monkeypatch):
    monkeypatch.delenv("CAREER_AGENT_LLM_TEMPERATURE", raising=False)
    assert LlmConfig.from_env().temperature == 0.0


# --- Mapping: explicit facts only --------------------------------------------


def test_extracts_explicit_facts_and_omits_missing_ones():
    client = FakeLlmClient(
        _json(
            {
                "employer": "Example Bank",
                "job_title": "Software Engineer",
                "start_date": None,
                "end_date": None,
                "responsibilities": None,
            }
        )
    )
    facts = LlmFactExtractor(client).extract("I was a Software Engineer at Example Bank.")

    assert facts == {"employer": "Example Bank", "job_title": "Software Engineer"}


def test_realistic_message_maps_all_explicit_facts():
    client = FakeLlmClient(
        _json(
            {
                "employer": "Horizonte Atlântico",
                "job_title": "Backend Engineer",
                "start_date": "2022",
                "end_date": "2025",
                "responsibilities": "Built Spring Boot services and data pipelines.",
            }
        )
    )
    facts = LlmFactExtractor(client).extract(
        "I worked at Horizonte Atlântico as a Backend Engineer from 2022 to 2025, "
        "building Spring Boot services and data pipelines."
    )

    assert facts["employer"] == "Horizonte Atlântico"
    assert facts["start_date"] == "2022"
    assert facts["end_date"] == "2025"
    assert "Spring Boot" in facts["responsibilities"]


def test_blank_values_are_treated_as_missing_not_facts():
    client = FakeLlmClient(
        _json({"employer": "  ", "job_title": "Engineer", "start_date": None})
    )
    facts = LlmFactExtractor(client).extract("I am an engineer.")
    assert facts == {"job_title": "Engineer"}


# --- Language rides on the extraction call -------------------------------------


def test_extract_returns_detected_language_alongside_facts():
    client = FakeLlmClient(
        _json(
            {
                "employer": "Example Bank",
                "job_title": "engenheira de software",
                "start_date": None,
                "end_date": None,
                "responsibilities": None,
                "language": "pt",
            }
        )
    )
    result = LlmFactExtractor(client).extract(
        "Trabalhei na Example Bank como engenheira de software."
    )

    assert result["language"] == "pt"
    assert result["employer"] == "Example Bank"
    assert result["job_title"] == "engenheira de software"


def test_extract_without_a_language_key_returns_facts_only():
    client = FakeLlmClient(_json({"employer": "Example Bank"}))
    result = LlmFactExtractor(client).extract("I worked at Example Bank.")

    assert "language" not in result
    assert result == {"employer": "Example Bank"}


def test_extract_with_null_language_returns_facts_only():
    client = FakeLlmClient(_json({"employer": "Example Bank", "language": None}))
    result = LlmFactExtractor(client).extract("I worked at Example Bank.")

    assert "language" not in result
    assert result == {"employer": "Example Bank"}


def test_language_is_metadata_not_a_fact():
    # The fact map never carries the language key, so it can never be
    # stored as a fact or scored as one.
    facts = ExtractedFacts(employer="Example Bank", language="pt")
    assert facts.as_fact_map() == {"employer": "Example Bank"}


def test_strict_schema_requires_the_language_field(monkeypatch):
    from career_agent.llm_extractor import OpenAiClient

    captured = _CapturingUrlopen(_json({"employer": "Example Bank", "language": "en"}))
    monkeypatch.setattr("urllib.request.urlopen", captured)
    client = OpenAiClient(LlmConfig(provider="openai", api_key="test-key"))

    client.complete(system="sys", user="msg")

    schema = captured.payload["text"]["format"]["schema"]
    assert "language" in schema["properties"]
    assert "language" in schema["required"]
    assert schema["additionalProperties"] is False


# --- Malformed output and provider errors -------------------------------------


def test_malformed_json_is_an_extraction_error():
    extractor = LlmFactExtractor(FakeLlmClient("not json at all"))
    with pytest.raises(ExtractionError):
        extractor.extract("anything")


def test_unknown_field_in_output_is_an_extraction_error():
    extractor = LlmFactExtractor(FakeLlmClient(_json({"employer": "X", "salary": "100k"})))
    with pytest.raises(ExtractionError):
        extractor.extract("anything")


def test_wrong_value_type_is_an_extraction_error():
    extractor = LlmFactExtractor(FakeLlmClient(_json({"employer": 123})))
    with pytest.raises(ExtractionError):
        extractor.extract("anything")


def test_provider_failure_is_wrapped_as_extraction_error():
    extractor = LlmFactExtractor(FakeLlmClient(RuntimeError("connection reset")))
    with pytest.raises(ExtractionError):
        extractor.extract("anything")


# --- Flow integration: failures are recoverable ---------------------------------


class FailingExtractor:
    def extract(self, message: str) -> dict[str, str]:
        raise ExtractionError("provider unavailable")


def test_flow_recovers_from_extraction_failure_without_state_change():
    flow = InterviewFlow(FailingExtractor())
    state = InterviewState()

    response = flow.handle_turn(state, "I worked at Example Bank.")

    assert response.type is ResponseType.MESSAGE
    assert response.proposal is None
    assert state.facts == {}
    assert state.pending_proposal is None


# --- Opt-in live check (real provider) -----------------------------------------
#
# Runs only with OPENAI_API_KEY set. Verifies against the real model that
# explicit facts are extracted and missing ones are NOT invented.


@pytest.mark.skipif(not os.environ.get("OPENAI_API_KEY"), reason="no OPENAI_API_KEY")
def test_live_extractor_extracts_and_does_not_invent():
    extractor = LlmFactExtractor.from_env()

    facts = extractor.extract(
        "I worked at Example Bank as a Software Engineer from Jan 2021 to Dec 2023."
    )
    assert facts.get("employer") == "Example Bank"
    assert facts.get("job_title") == "Software Engineer"

    vague = extractor.extract("I have some experience with databases.")
    assert "employer" not in vague
    assert "start_date" not in vague
    assert "end_date" not in vague


# --- Retries: bounded, transient-only -----------------------------------------


class SequenceLlmClient:
    """Plays a scripted sequence of failures/successes, counting calls."""

    def __init__(self, *steps: str | Exception) -> None:
        self._steps = list(steps)
        self.calls = 0

    def complete(self, *, system: str, user: str) -> str:
        self.calls += 1
        step = self._steps.pop(0)
        if isinstance(step, Exception):
            raise step
        return step


GOOD_JSON = _json({"employer": "Example Bank", "job_title": "Engineer"})


def test_transient_failures_are_retried_until_success():
    from career_agent.llm_extractor import RetryPolicy, TransientExtractionError

    client = SequenceLlmClient(
        TransientExtractionError("timeout"),
        TransientExtractionError("connection reset"),
        GOOD_JSON,
    )
    delays: list[float] = []
    extractor = LlmFactExtractor(
        client, retry_policy=RetryPolicy(max_attempts=3), sleeper=delays.append
    )

    facts = extractor.extract("msg")

    assert facts["employer"] == "Example Bank"
    assert client.calls == 3
    assert delays == [0.5, 1.0]  # bounded exponential backoff, no real sleeping


def test_transient_failures_stop_at_max_attempts():
    from career_agent.llm_extractor import RetryPolicy, TransientExtractionError

    client = SequenceLlmClient(*[TransientExtractionError("down")] * 10)
    extractor = LlmFactExtractor(
        client, retry_policy=RetryPolicy(max_attempts=3), sleeper=lambda _: None
    )

    with pytest.raises(ExtractionError):
        extractor.extract("msg")
    assert client.calls == 3  # never retries indefinitely (each call costs)


def test_malformed_output_is_not_retried():
    client = SequenceLlmClient("not json", GOOD_JSON)
    extractor = LlmFactExtractor(client, sleeper=lambda _: None)

    with pytest.raises(ExtractionError):
        extractor.extract("msg")
    assert client.calls == 1  # schema/JSON failures fail fast, no extra spend


# --- Privacy: logs and errors carry metadata only ------------------------------


def test_logs_record_metadata_never_message_or_values(caplog):
    import logging

    secret_message = "I earned 999999 at Secret Corp as a Spy from 1999 to 2001."
    client = FakeLlmClient(
        _json(
            {
                "employer": "Secret Corp",
                "job_title": "Spy",
                "start_date": "1999",
                "end_date": "2001",
                "responsibilities": None,
            }
        )
    )
    with caplog.at_level(logging.INFO, logger="career_agent.extraction"):
        LlmFactExtractor(client).extract(secret_message)

    text = caplog.text
    assert "fields=4" in text
    assert "Secret Corp" not in text
    assert "999999" not in text
    assert secret_message not in text


def test_schema_error_never_leaks_submitted_values(caplog):
    import logging

    client = FakeLlmClient(_json({"employer": "Bank", "salary": "123456-secret"}))
    extractor = LlmFactExtractor(client)

    with caplog.at_level(logging.WARNING, logger="career_agent.extraction"):
        with pytest.raises(ExtractionError) as excinfo:
            extractor.extract("msg")

    assert "123456-secret" not in str(excinfo.value)
    assert "123456-secret" not in caplog.text
    assert "schema_violation" in caplog.text
