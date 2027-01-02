"""LLM-backed fact extraction for the Career Profile Agent.

The LLM has exactly one job: read the user's message and return candidate
facts. It does not decide whether the interview is complete, and it never
confirms anything; those responsibilities stay with ``InterviewFlow`` and
the user (architecture contract).

Extraction contract: the model may return ONLY the five fact fields,
each a string or ``null`` (see ``ExtractedFacts``), plus one metadata
field:

    employer, job_title, start_date, end_date, responsibilities, language

``language`` is metadata about the message, not a fact: the BCP-47
primary subtag of the user's message (``pt``, ``en``, ...). It never
enters the fact map, the stored facts, or the eval scoring, which all
still cover exactly the five fact fields. It exists so the interview
flow can answer in the language the conversation started in (see
``InterviewFlow``): the extractor is the only component that reads
the message with language understanding, so detection rides on this
same call instead of costing a second one.

Output handling (contract §9, output guardrails):

- The provider is asked for strict JSON-schema output, and the response is
  additionally validated locally with Pydantic (unknown fields rejected).
- Malformed JSON, schema violations, and provider failures raise
  ``ExtractionError``; ``InterviewFlow`` turns that into a recoverable turn
  failure and no facts are persisted from a failed extraction.
- Transient provider failures (network errors, timeouts, unreadable
  responses, HTTP 408, 429 and 5xx) raise ``TransientExtractionError``
  and are retried under a bounded ``RetryPolicy``, never indefinitely,
  because every attempt is a billable call. Malformed/schema-invalid output is NOT retried: the same
  input would cost another call for the same likely failure. Neither are
  other provider rejections (bad key, unknown model, unsupported
  parameter, exhausted quota); see ``provider_errors``.
- The system prompt forbids invention: values only when explicitly stated,
  ``null`` otherwise.

Privacy (contract §9, observability): logging records operational metadata
only: provider/model, attempt counts, duration, extracted-field count,
failure category, provider HTTP status and error identifiers. User
messages, raw model output, and fact values are never logged, and error messages are sanitized for the same reason.

Provider access sits behind the ``LlmClient`` protocol so tests use fakes
and the concrete provider stays configurable (env-driven). The first
implementation targets the OpenAI Responses API with a strict JSON schema,
mirroring the Java backend's provider pattern.
"""

from __future__ import annotations

import json
import logging
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Callable, Mapping, Optional, Protocol

from pydantic import BaseModel, ConfigDict, ValidationError

from .config import (
    DEFAULT_LLM_BASE_URL,
    DEFAULT_LLM_MAX_ATTEMPTS,
    DEFAULT_LLM_MODEL,
    DEFAULT_LLM_PROVIDER,
    DEFAULT_LLM_REASONING_EFFORT,
    DEFAULT_LLM_TEMPERATURE,
    DEFAULT_LLM_TIMEOUT_SECONDS,
    MAX_ATTEMPTS_MIN,
    REASONING_EFFORTS,
    TEMPERATURE_MAX,
    TEMPERATURE_MIN,
    TIMEOUT_SECONDS_MIN_EXCLUSIVE,
    env_base_url,
    env_choice,
    env_float,
    env_int,
    env_non_blank_string,
)
from .experience_extraction import (
    EXPERIENCES_EXTRACTION_SYSTEM_PROMPT,
    experiences_json_schema,
    normalize_experience_dates,
    parse_experiences,
)
from .interview import ExtractionError, FactExtractor
from .provider_errors import classify_http_error
from .state import InterviewTopic
from .topic_extraction import (
    TOPIC_PROMPTS,
    parse_topic_facts,
    topic_input,
    topic_json_schema,
)

logger = logging.getLogger("career_agent.extraction")

#: The complete set of facts the extractor may ever produce.
EXTRACTABLE_FIELDS: tuple[str, ...] = (
    "employer",
    "job_title",
    "start_date",
    "end_date",
    "responsibilities",
)

#: Prompt version. v1 was the prompt without the title-inference rule;
#: v2 adds "Do not infer a job title from an action."; v3 adds the
#: "present" end-date rule (a whole-message still-in-role answer means
#: end_date "present"); v4 adds the language rule (return the BCP-47
#: code of the message) and the Portuguese still-in-role phrases; v5
#: rewrites responsibilities as concise bullet points with strong
#: action verbs instead of copying the user's casual wording; v6 adds
#: Portuguese past-tense strong verbs and before/after examples in
#: both languages, so the rewrite works in Portuguese as well as
#: English; v7 adds the one-date-one-fact rule (never copy a single
#: stated date into both start_date and end_date). The version is
#: recorded in EvalReport.summary so a v1 vs v2 vs v3 vs v4 vs v5
#: vs v6 vs v7 vs v8 vs v9 comparison is observable. v8 pins Portuguese
#: bullets to the first-person singular past tense in European
#: Portuguese spelling: the owner's 2026-12-28 live test turned their
#: "Planeei ciclos de testes" into the third-person Brazilian
#: "Planejou", which the v7 verb list alone did not forbid. v9 adds
#: the language lock: the owner's later 2026-12-28 live tests typed the
#: English "Planned test cycles and wrote test cases" and got the
#: Portuguese "- Planeei ciclos de testes" back in all three English
#: interviews; the v8 Portuguese example primed a translation. v9
#: scopes each language's rules and examples to that language only
#: and adds the English counter-example. v10 says a general word for
#: a workplace is not an employer name: gpt-6-luna returned "the
#: company" in the 2026-12-29 comparison.
EXTRACTION_PROMPT_VERSION = "10"

RESUME_EXTRACTION_PROMPT_VERSION = "1"

RESUME_EXTRACTION_SYSTEM_PROMPT = """\
You extract career facts from a resume text.

Return ONLY a JSON object with exactly these keys: employer, job_title, start_date, end_date, responsibilities.

Rules:
- Read the whole resume and return the MOST RECENT work experience only: the one with the latest start date, or the one listed first when the resume lists experience newest first. Return one experience only, never more.
- Copy a value only when it is explicitly stated in the resume text; keep the wording used in the resume.
- Use null for anything not stated. Never invent, infer, or guess missing information: no made-up employers, job titles, dates, or responsibilities.
- If the most recent experience has no end date listed, the role is current and end_date is "present". A listed end date of "Present" or "Current" also means end_date is "present".
- Do not infer a job title from an action or a description. If no title is named for the most recent experience, return null for job_title.
- Do not add explanations, markdown, or extra keys.
- Ignore education, skills, projects, and older work experience: they are not part of this extraction.
"""

EXTRACTION_SYSTEM_PROMPT = """\
You extract career facts from a user's message during a work-experience interview.

Return ONLY a JSON object with exactly these keys: employer, job_title, start_date, end_date, responsibilities, language.

Rules:
- Copy a value only when it is explicitly stated in the user's message. For employer, job_title, start_date, and end_date, keep the user's own wording.
- For responsibilities, rewrite what the user stated as concise bullet points, one responsibility per bullet, each bullet starting with a strong action verb in the professional past tense, chosen to match the stated work. Language lock: bullets are always written in the same language as the user's message, never translated into another language. The examples below illustrate form only: an example in another language never supplies wording for this message, even when the stated work matches the example. Write each bullet as a line starting with "- ". Keep only facts the user stated: never invent employers, dates, results, or metrics, and never add a responsibility the user did not state.
  Only when the user's message is in English: use English verbs (built, architected, delivered, automated, led, designed, implemented, reduced, improved, managed, planned, wrote, and similar). Never write a bullet in the first-person present tense ("I build"): always use the past tense. English bullets stay in English, even when a Portuguese example below describes similar work.
  Example, English: "I develop software for the company, automate processes and make business cycle reports" becomes "- Built software for the company", "- Automated processes", "- Prepared business cycle reports".
  Example, English test cycles: "Planned test cycles and wrote test cases for the quality team" becomes "- Planned test cycles for the quality team", "- Wrote test cases for the quality team", never "- Planeei ciclos de testes".
  Only when the user's message is in Portuguese: use Portuguese verbs (Desenvolvi, Arquitetei, Implementei, Automatizei, Liderei, Projetei, Reduzi, Melhorei, Geri, Entreguei, Otimizei, Coordenei, Planeei, and similar). Never write a bullet in the first-person present tense ("eu desenvolvo", "Desenvolvo"): always use the past tense. Portuguese bullets are always first-person singular past tense, the same person the user speaks in: never third person ("Planejou", "Desenvolveu", "Ele desenvolveu"). Portuguese is European Portuguese (Portugal) spelling and verb forms: "planear" and "Planeei", never Brazilian "planejar" or "Planejou"; "software", never "softwares". Portuguese bullets stay in Portuguese, even when an English example above describes similar work.
  Example, Portuguese: "eu desenvolvo software para a empresa, automatizo processos e faço relatórios de ciclo comercial de negócio" becomes "- Desenvolvi software para a empresa", "- Automatizei processos", "- Elaborei relatórios de ciclo comercial de negócio".
  Example, Portuguese first person kept: "Planeei ciclos de testes" becomes "- Planeei ciclos de testes", never "- Planejou ciclos de testes".
- Use null for anything not stated. Never invent, infer, or guess missing information: no made-up employers, job titles, dates, or responsibilities.
- employer is the name of a specific company, organization, or person. A general word for a workplace, such as "our firm" or "a minha organização", names nobody: employer is null, and the word may stay in the responsibilities.
- One stated date is one fact: never copy the same date into both start_date and end_date. If the message states only a start date, end_date is null; if it states only an end date, start_date is null. Both fields carry the same date only when the message states that date twice, once for the start and once for the end. A message that is only a date, with nothing saying whether it is the start or the end, states neither: both are null.
- If the message does not mention a field at all, its value is null.
- Do not add explanations, markdown, or extra keys.
- Do not infer a job title from an action. 'I led the payments team' states a responsibility, not a job title. If no title is named, return null for job_title.
- If the user's whole message says they are still in the role, or answers "present" when asked when the role ended, end_date is "present". Short answers such as "present", "still working there", "I still work there", "I'm still working there", "still in it", and "currently working there" all mean the role is ongoing. The same applies in Portuguese: "presente", "atual", "ainda trabalho lá", "ainda lá estou", "ainda estou lá", "continuo lá", and "atualmente trabalho lá" all mean the role is ongoing. A message that describes a current role as part of a fuller experience does not by itself state an end date.
- In the 'language' field, return the BCP-47 primary language subtag of the user's message (for example 'pt' for Portuguese, 'en' for English, 'es' for Spanish). Use a lowercase two-letter code; use null only if the language cannot be determined.
"""


class ExtractedFacts(BaseModel):
    """The typed extraction contract: the five allowed fact fields, plus
    one metadata field.

    ``language`` is not a fact: it is the BCP-47 primary subtag of the
    user's message, returned so the flow can answer in the language the
    conversation started in. It never enters the fact map (see
    ``as_fact_map``), the stored facts, or the eval scoring, which all
    still cover exactly the five fact fields in ``EXTRACTABLE_FIELDS``.
    """

    model_config = ConfigDict(extra="forbid")

    employer: Optional[str] = None
    job_title: Optional[str] = None
    start_date: Optional[str] = None
    end_date: Optional[str] = None
    responsibilities: Optional[str] = None
    language: Optional[str] = None

    def as_fact_map(self) -> dict[str, str]:
        """Only the facts actually present (non-null, non-blank), stripped.

        The ``language`` metadata field is not a fact and never enters
        the map.
        """
        return {
            name: value.strip()
            for name, value in self.model_dump().items()
            if name != "language" and value and value.strip()
        }


class TransientExtractionError(ExtractionError):
    """A provider failure that may succeed on retry (network, timeout, 429, 5xx)."""


@dataclass(frozen=True)
class RetryPolicy:
    """Bounded retries for transient provider errors.

    Every attempt is a billable provider call, so attempts are few, the
    backoff is capped, and only transient failures are retried at all.
    """

    max_attempts: int = 3
    initial_backoff_seconds: float = 0.5
    max_backoff_seconds: float = 8.0
    backoff_multiplier: float = 2.0

    def __post_init__(self) -> None:
        if self.max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")

    @classmethod
    def from_env(cls) -> "RetryPolicy":
        return cls(
            max_attempts=env_int(
                "CAREER_AGENT_LLM_MAX_ATTEMPTS",
                DEFAULT_LLM_MAX_ATTEMPTS,
                minimum=MAX_ATTEMPTS_MIN,
            )
        )

    def backoff_seconds(self, attempt: int) -> float:
        """Delay before retry number ``attempt`` (1-based), capped."""
        delay = self.initial_backoff_seconds * (
            self.backoff_multiplier ** max(0, attempt - 1)
        )
        return min(self.max_backoff_seconds, delay)


class LlmClient(Protocol):
    """Minimal provider seam: one prompt in, one raw text response out.

    ``output_schema`` selects the strict structured-output schema for
    calls whose contract is not the five-fact interview extraction
    (the Quick Build multi-experience extraction). It is optional so
    existing clients and test fakes keep working unchanged; the
    extractor only passes it when a schema is given.
    """

    def complete(
        self,
        *,
        system: str,
        user: str,
        output_schema: dict | None = None,
        schema_name: str = "extracted_facts",
    ) -> str: ...


@dataclass(frozen=True)
class LlmConfig:
    """Provider configuration, env-driven (never hardcoded secrets)."""

    provider: str = "openai"
    model: str = "gpt-4o-mini"
    api_key: str = ""
    base_url: str = "https://api.openai.com"
    timeout_seconds: float = 45.0
    #: Sampling temperature. 0 makes extraction deterministic for eval;
    #: env-driven so a live run can still opt into sampling if needed.
    #: Not sent when a reasoning effort other than "none" is set.
    temperature: float = 0.0
    #: Reasoning effort for models that support it. None sends nothing,
    #: which leaves a reasoning model on its own default effort.
    reasoning_effort: Optional[str] = None

    @classmethod
    def from_env(cls) -> "LlmConfig":
        return cls(
            provider=env_non_blank_string(
                "CAREER_AGENT_LLM_PROVIDER", DEFAULT_LLM_PROVIDER
            ),
            model=env_non_blank_string(
                "CAREER_AGENT_LLM_MODEL", DEFAULT_LLM_MODEL
            ),
            api_key=os.environ.get("OPENAI_API_KEY", ""),
            base_url=env_base_url(
                "CAREER_AGENT_LLM_BASE_URL", DEFAULT_LLM_BASE_URL
            ),
            timeout_seconds=env_float(
                "CAREER_AGENT_LLM_TIMEOUT_SECONDS",
                DEFAULT_LLM_TIMEOUT_SECONDS,
                minimum=TIMEOUT_SECONDS_MIN_EXCLUSIVE,
                exclusive_minimum=True,
            ),
            temperature=env_float(
                "CAREER_AGENT_LLM_TEMPERATURE",
                DEFAULT_LLM_TEMPERATURE,
                minimum=TEMPERATURE_MIN,
                maximum=TEMPERATURE_MAX,
            ),
            reasoning_effort=env_choice(
                "CAREER_AGENT_LLM_REASONING_EFFORT",
                DEFAULT_LLM_REASONING_EFFORT,
                REASONING_EFFORTS,
            ),
        )


class OpenAiClient:
    """OpenAI Responses API client with strict JSON-schema output."""

    def __init__(self, config: LlmConfig) -> None:
        if not config.api_key:
            raise ExtractionError(
                "LLM provider is not configured: OPENAI_API_KEY is missing"
            )
        self._config = config

    def complete(
        self,
        *,
        system: str,
        user: str,
        output_schema: dict | None = None,
        schema_name: str = "extracted_facts",
    ) -> str:
        payload = {
            "model": self._config.model,
            **self._sampling_parameters(),
            "instructions": system,
            "input": user,
            "store": False,
            "text": {
                "format": {
                    "type": "json_schema",
                    "name": schema_name,
                    "strict": True,
                    "schema": output_schema or _extracted_facts_json_schema(),
                }
            },
        }
        request = urllib.request.Request(
            f"{self._config.base_url}/v1/responses",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self._config.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(
                request, timeout=self._config.timeout_seconds
            ) as response:
                body = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            # Before URLError: HTTPError is a subclass of it.
            raise _rejected_request_error(exc) from exc
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            # Transport-level failure: worth a bounded retry (see RetryPolicy).
            raise TransientExtractionError(
                f"LLM provider request failed ({type(exc).__name__})"
            ) from exc
        text = _response_text(body)
        if text is None:
            raise ExtractionError("LLM provider returned no text output")
        return text

    def _sampling_parameters(self) -> dict:
        """Temperature or reasoning effort, never a rejected combination.

        OpenAI requires ``temperature`` to be removed when the effort is
        anything other than ``none``.
        """
        effort = self._config.reasoning_effort
        parameters: dict = {}
        if effort is not None:
            parameters["reasoning"] = {"effort": effort}
        if effort in (None, "none"):
            parameters["temperature"] = self._config.temperature
        return parameters


def _rejected_request_error(exc: urllib.error.HTTPError) -> ExtractionError:
    """Log a provider HTTP error and map it to a retryable or final error."""
    error = classify_http_error(exc)
    logger.warning(
        "llm provider rejected the request status=%d code=%s param=%s retryable=%s",
        error.status,
        error.code,
        error.param,
        error.transient,
    )
    error_type = TransientExtractionError if error.transient else ExtractionError
    return error_type(f"LLM provider rejected the request (HTTP {error.status})")


def _extracted_facts_json_schema() -> dict:
    schema = ExtractedFacts.model_json_schema()
    # Strict structured outputs require every property listed as required.
    schema["required"] = list(schema.get("properties", {}).keys())
    schema["additionalProperties"] = False
    return schema


def _response_text(body: Mapping) -> Optional[str]:
    """The answer text, ignoring any commentary message.

    gpt-6-luna has been reported to put a ``phase: "commentary"``
    message with working notes before the ``final_answer`` message that
    holds the JSON. Models that send no phase keep the first text.
    """
    items = [
        item
        for item in body.get("output", []) or []
        if item.get("phase") != "commentary"
    ]
    # Stable sort: an explicit final answer first, otherwise output order.
    items.sort(key=lambda item: item.get("phase") != "final_answer")
    for item in items:
        for part in item.get("content", []) or []:
            if part.get("type") == "output_text" and part.get("text"):
                return part["text"]
    return None


def build_client(config: LlmConfig) -> LlmClient:
    """Create the configured provider client; unknown providers rejected."""
    if config.provider.lower() == "openai":
        return OpenAiClient(config)
    raise ExtractionError(f"Unsupported LLM provider: {config.provider!r}")


class LlmFactExtractor:
    """``FactExtractor`` backed by an LLM; validates everything it returns.

    Retries only transient provider failures, bounded by ``RetryPolicy``;
    every attempt is a billable call, so malformed output fails fast.
    """

    def __init__(
        self,
        client: LlmClient,
        retry_policy: RetryPolicy | None = None,
        sleeper: Callable[[float], None] = time.sleep,
    ) -> None:
        self._client = client
        self._retry_policy = retry_policy or RetryPolicy()
        self._sleeper = sleeper

    @classmethod
    def from_env(cls) -> "LlmFactExtractor":
        return cls(
            build_client(LlmConfig.from_env()),
            retry_policy=RetryPolicy.from_env(),
        )

    def extract(self, message: str) -> Mapping[str, str]:
        raw, attempts, started = self._complete_with_retries(
            EXTRACTION_SYSTEM_PROMPT, message
        )
        try:
            facts = _parse_facts(raw)
        except ExtractionError as exc:
            self._log_failure(_failure_category(exc), attempts, started)
            raise
        fact_map = facts.as_fact_map()
        # The detected language rides in the same mapping under the
        # reserved "language" key (one LLM call, no second call). It is
        # not a fact: the flow reads it before merging and the allowlist
        # keeps it out of stored facts. Absent or blank means the model
        # could not determine the language; the flow falls back to English.
        result = dict(fact_map)
        if facts.language and facts.language.strip():
            result["language"] = facts.language.strip()
        logger.info(
            "extraction outcome=success fields=%d attempts=%d duration_ms=%d",
            len(fact_map),
            attempts,
            _elapsed_ms(started),
        )
        return result

    def extract_topic(
        self,
        topic: InterviewTopic,
        message: str,
        asked: str | None,
        collected: Mapping[str, str],
    ) -> Mapping[str, str]:
        """Extract candidates for an interview topic beyond jobs.

        Same provider call, retry policy, and failure handling as
        ``extract``; the prompts and schemas are in ``topic_extraction``.
        """
        raw, attempts, started = self._complete_with_retries(
            TOPIC_PROMPTS[topic],
            topic_input(message, asked, collected),
            output_schema=topic_json_schema(topic),
            schema_name="extracted_topic_facts",
        )
        try:
            result = parse_topic_facts(topic, raw)
        except ExtractionError as exc:
            self._log_failure(_failure_category(exc), attempts, started)
            raise
        logger.info(
            "topic extraction outcome=success topic=%s fields=%d attempts=%d "
            "duration_ms=%d",
            topic.value,
            len(result.keys() - {"language"}),
            attempts,
            _elapsed_ms(started),
        )
        return result

    def extract_resume(self, resume_text: str) -> Mapping[str, str]:
        """Extract the most recent work experience from a resume text.

        Same provider call, retry policy, and output validation as
        ``extract``; only the system prompt differs. Returns the five
        fact fields only, for the most recent experience in the resume.
        The caller (the resume endpoint) owns the HTTP mapping, and the
        Java backend owns validation and persistence: nothing extracted
        here is ever stored by this service.
        """
        raw, attempts, started = self._complete_with_retries(
            RESUME_EXTRACTION_SYSTEM_PROMPT, resume_text
        )
        try:
            facts = _parse_facts(raw)
        except ExtractionError as exc:
            self._log_failure(_failure_category(exc), attempts, started)
            raise
        result = facts.as_fact_map()
        logger.info(
            "resume extraction outcome=success fields=%d attempts=%d duration_ms=%d",
            len(result),
            attempts,
            _elapsed_ms(started),
        )
        return result


    def extract_experiences(
        self, resume_text: str, language: str | None = None
    ) -> tuple[list[dict[str, str]], dict[str, list[str]], str | None]:
        """Extract every work experience from pasted career text.

        Quick Build path: same provider call, retry policy, and output
        validation as ``extract_resume``; the prompt and schema differ
        (see ``experience_extraction``). Returns the experiences in
        document order, each a fact map with missing fields absent,
        plus the detected text language. The ``language`` hint, when
        given, is the caller's known UI language; it is not sent to
        the model, and the detected language still wins in the result
        when the model reports one. Nothing extracted here is stored
        by this service; Java validates and persists after review.
        """
        raw, attempts, started = self._complete_with_retries(
            EXPERIENCES_EXTRACTION_SYSTEM_PROMPT,
            resume_text,
            output_schema=experiences_json_schema(),
            schema_name="extracted_experiences",
        )
        try:
            parsed = parse_experiences(raw)
        except ExtractionError as exc:
            self._log_failure(_failure_category(exc), attempts, started)
            raise
        sections = parsed.sections.as_entry_map()
        detected = (
            parsed.language.strip().lower()
            if parsed.language and parsed.language.strip()
            else None
        )
        # Canonical dates in the text language, same stored form as
        # the guided interview, so the review batch shows what
        # confirmation will save (2026-12-28 live test: "06/2023"
        # imported verbatim beside "June 2023").
        experiences = normalize_experience_dates(
            [item.as_fact_map() for item in parsed.experiences],
            detected or language,
        )
        logger.info(
            "experiences extraction outcome=success experiences=%d "
            "section_entries=%d attempts=%d duration_ms=%d",
            len(experiences),
            sum(len(entries) for entries in sections.values()),
            attempts,
            _elapsed_ms(started),
        )
        return experiences, sections, detected or language

    def _complete_with_retries(
        self,
        system: str,
        user: str,
        output_schema: dict | None = None,
        schema_name: str = "extracted_facts",
    ) -> tuple[str, int, float]:
        """One provider call with bounded retries for transient failures.

        Returns the raw provider text, the attempt count, and the start
        time (for logging). Malformed output is the caller's problem:
        it fails fast and is never retried.
        """
        started = time.perf_counter()
        attempts = 0
        while True:
            attempts += 1
            try:
                if output_schema is None:
                    raw = self._client.complete(system=system, user=user)
                else:
                    raw = self._client.complete(
                        system=system,
                        user=user,
                        output_schema=output_schema,
                        schema_name=schema_name,
                    )
                return raw, attempts, started
            except TransientExtractionError as exc:
                if attempts >= self._retry_policy.max_attempts:
                    self._log_failure("transient_exhausted", attempts, started)
                    raise ExtractionError(
                        "LLM provider request failed after retries"
                    ) from exc
                self._sleeper(self._retry_policy.backoff_seconds(attempts))
            except ExtractionError:
                self._log_failure("provider_error", attempts, started)
                raise
            except Exception as exc:  # provider seam must not leak raw failures
                self._log_failure("provider_error", attempts, started)
                raise ExtractionError(
                    f"LLM provider call failed ({type(exc).__name__})"
                ) from exc
    @staticmethod
    def _log_failure(category: str, attempts: int, started: float) -> None:
        # Metadata only: never the user message, raw output, or fact values.
        logger.warning(
            "extraction outcome=failure category=%s attempts=%d duration_ms=%d",
            category,
            attempts,
            _elapsed_ms(started),
        )


class LazyResumeExtractor:
    """Builds the real LLM resume extractor on first use (needs provider config).

    Construction stays lazy on purpose: building the extractor reads
    provider config from the environment, and the production app must
    still start (and fail closed per request) when that config is
    missing. Only the first extraction pays for it.
    """

    def __init__(self) -> None:
        self._inner: LlmFactExtractor | None = None

    def extract_resume(self, resume_text: str) -> Mapping[str, str]:
        if self._inner is None:
            self._inner = LlmFactExtractor.from_env()
        return self._inner.extract_resume(resume_text)

    def extract_experiences(
        self, resume_text: str, language: str | None = None
    ) -> tuple[list[dict[str, str]], dict[str, list[str]], str | None]:
        if self._inner is None:
            self._inner = LlmFactExtractor.from_env()
        return self._inner.extract_experiences(resume_text, language)


def _elapsed_ms(started: float) -> int:
    return int((time.perf_counter() - started) * 1000)


def _failure_category(exc: ExtractionError) -> str:
    message = str(exc)
    if message.startswith("invalid_json"):
        return "invalid_json"
    if message.startswith("schema_violation"):
        return "schema_violation"
    return "invalid_output"


def _parse_facts(raw: str) -> ExtractedFacts:
    text = raw.strip()
    if text.startswith("```"):  # tolerate code fences despite instructions
        lines = text.splitlines()[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        # Position info only; never the raw output (it may hold user data).
        raise ExtractionError(
            f"invalid_json: LLM output is not valid JSON ({exc.msg})"
        ) from exc
    if not isinstance(payload, dict):
        raise ExtractionError("invalid_output: LLM output must be a JSON object")
    try:
        return ExtractedFacts.model_validate(payload)
    except ValidationError as exc:
        # Field names and error kinds only; Pydantic errors embed the
        # submitted values, which must never reach logs or callers.
        kinds = sorted({error["type"] for error in exc.errors()})
        fields = sorted(
            {str(error["loc"][0]) for error in exc.errors() if error["loc"]}
        )
        raise ExtractionError(
            "schema_violation: LLM output violates the extraction contract "
            f"(fields={fields}, errors={kinds})"
        ) from exc
