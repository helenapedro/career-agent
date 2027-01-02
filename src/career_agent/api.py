"""Internal HTTP API for the Career Profile Agent.

Exposes five internal endpoints to the Java backend
(career-profile-persistence.md §8): ``POST
/internal/v1/interview/turn`` for one interview turn, ``POST
/internal/v1/resume/extract`` for extracting the most recent work
experience from resume text the Java backend already extracted from
an uploaded file, ``POST /internal/v1/resume/extract-experiences``
for extracting every work experience from pasted career text (Quick
Build), ``POST /internal/v1/audio/transcribe`` for
transcribing one spoken turn, and ``POST /internal/v1/audio/synthesize``
for turning a reply text into spoken audio. All share the credential boundary
and the typed error shape below, plus a public ``GET /`` status route
so the service answers something useful at its root. The service is
stateless: every request carries what it needs, and nothing is
persisted here. Durable state, identity, and confirmation live in
the Java backend, which calls these endpoints server-to-server only.

Security boundary (§9): callers authenticate with a shared internal
credential (header ``X-Internal-Credential``, from the
``CAREER_AGENT_INTERNAL_CREDENTIAL`` environment variable, never
from source control). No user identity or JWT ever reaches this
service; the request carries an opaque session id and a correlation
id born in the Java flow.

Errors follow the typed shape ``{"error": {"code": ..., "retryable":
...}}``: 4xx marks contract violations (never retried by Java), 5xx
marks server-side failures. A malformed runtime setting is a 500
``CONFIGURATION_ERROR`` that is never retried; any other unexpected
failure is a 500 ``INTERNAL_ERROR`` that may be retried. Logging
carries correlation ids and metadata only, never message content
or fact values.

Dependencies arrive explicitly: ``create_app`` takes the interview
flow, the resume extractor, the audio transcriber, and the audio
synthesizer as arguments, and the production wiring lives in
``composition.py`` (``create_production_app``). There is no test-mode
selection here: scripted extractors and the invalid-response mode
live in ``tests/testing_app.py`` and are reachable only through the
test-only runner (``tests/run_test_server.py``).
"""

from __future__ import annotations

import hmac
import logging
import os
from typing import Mapping, NamedTuple, Protocol
from uuid import UUID

from fastapi import Depends, FastAPI, File, Form, Header, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .audio import (
    ALLOWED_AUDIO_CONTENT_TYPES,
    AudioNotConfiguredError,
    AudioProviderError,
    AudioTranscriber,
    AudioValidationError,
)
from .audio_config import AudioConfig
from .config import ConfigurationError
from .helpers.language import SUPPORTED_LANGUAGES, normalize_language
from .helpers.responses import experience_summary
from .interview import ExtractionError, InterviewFlow
from .speech import MAX_SYNTHESIZE_TEXT_CHARS, AudioSynthesizer
from .state import (
    ENTRY_FIELD,
    REQUIRED_EXPERIENCE_FIELDS,
    InterviewState,
    InterviewStatus,
    InterviewTopic,
    allowed_fields,
)
from .llm_extractor import TransientExtractionError
from .models import (
    ProfileChangeProposal,
    ProposalCategory,
    ProposalSource,
    ProposalSourceType,
)

logger = logging.getLogger("career_agent.api")

CONTRACT_VERSION = "1"
CREDENTIAL_ENV_VAR = "CAREER_AGENT_INTERNAL_CREDENTIAL"
TURN_PATH = "/internal/v1/interview/turn"
RESUME_PATH = "/internal/v1/resume/extract"
EXPERIENCES_PATH = "/internal/v1/resume/extract-experiences"
TRANSCRIBE_PATH = "/internal/v1/audio/transcribe"
SYNTHESIZE_PATH = "/internal/v1/audio/synthesize"
#: Longest resume text the extract endpoint accepts. The Java backend
#: extracts the text from the uploaded file first, so this limit bounds
#: the provider call, not the upload.
MAX_RESUME_TEXT_CHARS = 30000
#: One read from an uploaded audio file. The transcribe route reads
#: in chunks of this size and stops past the configured byte cap, so
#: an oversized upload is rejected after at most one extra chunk.
AUDIO_UPLOAD_CHUNK_SIZE = 65536


class _ApiError(Exception):
    """An error that maps onto the typed contract error body."""

    def __init__(self, status_code: int, code: str, retryable: bool) -> None:
        super().__init__(code)
        self.status_code = status_code
        self.code = code
        self.retryable = retryable


def _error_body(code: str, retryable: bool) -> dict:
    return {"error": {"code": code, "retryable": retryable}}


def _reject_unknown_fact_fields(facts: dict[str, str], topic: InterviewTopic) -> None:
    unknown = sorted(set(facts) - allowed_fields(topic))
    if unknown:
        raise ValueError(f"fact fields outside the contract: {unknown}")


class PendingProposalPayload(BaseModel):
    """A proposal still awaiting the user's decision, as proposed."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    category: str = Field(min_length=1)
    facts: dict[str, str] = Field(default_factory=dict)


class TurnRequest(BaseModel):
    """One interview turn request, mirroring the Java contract (§8.1)."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    contract_version: str = Field(alias="contractVersion", min_length=1)
    session_id: UUID = Field(alias="sessionId")
    session_version: int = Field(alias="sessionVersion", ge=0)
    status: InterviewStatus
    facts: dict[str, str] = Field(default_factory=dict)
    pending_proposal: PendingProposalPayload | None = Field(
        default=None, alias="pendingProposal"
    )
    user_message: str = Field(alias="userMessage", min_length=1)
    correlation_id: str = Field(alias="correlationId", min_length=1)
    #: Interview language locked at the first processed turn (BCP-47
    #: primary subtag, e.g. "pt"). Optional: absent on requests from a
    #: Java backend that has not persisted one yet, and the flow then
    #: detects it from this turn's message and returns it in the
    #: response, so the backend can persist it. Never required, so the
    #: contract stays backward compatible in both directions.
    language: str | None = Field(default=None)
    #: What the interview collects. Absent or null means a job, so an
    #: older Java backend keeps working.
    topic: InterviewTopic | None = Field(default=None)

    @model_validator(mode="after")
    def _facts_match_the_topic(self) -> "TurnRequest":
        topic = self.topic or InterviewTopic.WORK_EXPERIENCE
        _reject_unknown_fact_fields(self.facts, topic)
        if self.pending_proposal is not None:
            _reject_unknown_fact_fields(self.pending_proposal.facts, topic)
            if (
                topic is not InterviewTopic.WORK_EXPERIENCE
                and self.pending_proposal.category != topic.value
            ):
                raise ValueError("pending proposal category is not the topic")
        return self


class ResumeExtractRequest(BaseModel):
    """A resume extraction request.

    The Java backend downloads the uploaded resume and extracts its
    text itself; this service never sees the file. The response carries
    the most recent work experience only.
    """

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    contract_version: str = Field(alias="contractVersion", min_length=1)
    resume_text: str = Field(alias="resumeText")
    correlation_id: UUID = Field(alias="correlationId")


class ResumeExperiencesRequest(BaseModel):
    """A multi-experience extraction request (Quick Build paste-text).

    The Java backend sends text the user pasted; this service never
    sees a file. ``language`` is the caller's optional UI language
    hint (``en`` or ``pt``); the response language is the detected
    text language when the model reports one, else the hint, else
    null. Unknown fields are rejected, as on every endpoint here, so
    this endpoint must deploy before a Java backend that calls it.
    """

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    contract_version: str = Field(alias="contractVersion", min_length=1)
    resume_text: str = Field(alias="resumeText")
    language: str | None = Field(default=None)
    correlation_id: UUID = Field(alias="correlationId")

    @field_validator("language")
    @classmethod
    def _supported_language(cls, language: str | None) -> str | None:
        if language is None:
            return None
        normalized = normalize_language(language)
        if normalized not in SUPPORTED_LANGUAGES:
            raise ValueError(f"unsupported language: {language}")
        return normalized


class ExperiencesExtraction(NamedTuple):
    """Every extracted work experience and profile section, plus language.

    Each experience is a fact map with missing fields absent (the
    endpoint renders them as null). ``sections`` holds the four
    profile sections (education, training, languages, skills) as
    entry lines, empty lists when the text states none. ``language``
    is the detected text language, the request hint when detection
    is absent, or None.
    """

    experiences: list[Mapping[str, str]]
    sections: Mapping[str, list[str]]
    language: str | None


class ResumeFactExtractor(Protocol):
    """Extracts work experiences from resume or pasted career text.

    ``extract_resume`` returns a mapping of fact field to candidate
    value for the most recent experience only. ``extract_experiences``
    returns every experience in document order (Quick Build).
    Candidates are never confirmed facts. Implementations raise
    ``ExtractionError`` when extraction fails; a
    ``TransientExtractionError`` marks a failure Java may retry.
    """

    def extract_resume(self, resume_text: str) -> Mapping[str, str]: ...

    def extract_experiences(
        self, resume_text: str, language: str | None = None
    ) -> ExperiencesExtraction: ...


class SynthesizeRequest(BaseModel):
    """A speech synthesis request: a reply text plus the session language.

    The text is the reply the interview already produced; the language
    is the locked session language (BCP-47, normalized to its primary
    subtag, English or Portuguese). The voice is optional: absent
    means the configured default voice. The response is audio bytes,
    not JSON.
    """

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    contract_version: str = Field(alias="contractVersion", min_length=1)
    text: str = Field(min_length=1, max_length=MAX_SYNTHESIZE_TEXT_CHARS)
    language: str
    voice: str | None = None
    correlation_id: str = Field(alias="correlationId", min_length=1)

    @field_validator("text")
    @classmethod
    def _non_blank_text(cls, text: str) -> str:
        cleaned = text.strip()
        if not cleaned:
            raise ValueError("text must be non-blank")
        return cleaned

    @field_validator("language")
    @classmethod
    def _supported_language(cls, language: str) -> str:
        normalized = normalize_language(language)
        if normalized not in SUPPORTED_LANGUAGES:
            raise ValueError(f"unsupported language: {language}")
        return normalized

    @field_validator("voice")
    @classmethod
    def _non_blank_voice(cls, voice: str | None) -> str | None:
        if voice is None:
            return None
        cleaned = voice.strip()
        if not cleaned:
            raise ValueError("voice must be non-blank")
        return cleaned


def _require_internal_credential(
    x_internal_credential: str | None = Header(default=None),
) -> None:
    expected = os.environ.get(CREDENTIAL_ENV_VAR)
    if not expected:
        # fail closed: a deployment without the credential configured
        # must not silently serve an unauthenticated internal endpoint
        raise _ApiError(500, "INTERNAL_AUTH_NOT_CONFIGURED", retryable=False)
    if x_internal_credential is None or not hmac.compare_digest(
        x_internal_credential, expected
    ):
        raise _ApiError(401, "UNAUTHORIZED", retryable=False)


def _clean_facts(facts: dict[str, str]) -> dict[str, str]:
    return {name: value.strip() for name, value in facts.items() if value.strip()}


def _pending_value(facts: dict[str, str], language: str | None) -> str:
    """Display text for a reconstructed pending proposal.

    The flow never re-reads this text (existence is what blocks new
    turns); it is rebuilt faithfully from the stored facts, mirroring
    the summary composed when the proposal was created, in the session
    language.
    """
    if all(name in facts for name in REQUIRED_EXPERIENCE_FIELDS):
        return experience_summary(facts, language)
    return "; ".join(f"{name}: {value}" for name, value in facts.items()) or "Pending proposal"


def _to_interview_state(payload: TurnRequest) -> InterviewState:
    topic = payload.topic or InterviewTopic.WORK_EXPERIENCE
    is_job = topic is InterviewTopic.WORK_EXPERIENCE
    pending = None
    if payload.pending_proposal is not None:
        try:
            category = ProposalCategory(payload.pending_proposal.category)
        except ValueError:
            raise _ApiError(400, "INVALID_REQUEST", retryable=False) from None
        pending_facts = _clean_facts(payload.pending_proposal.facts)
        pending = ProfileChangeProposal(
            category=category,
            field="work_experience" if is_job else ENTRY_FIELD,
            value=_pending_value(pending_facts, payload.language),
            source=ProposalSource(type=ProposalSourceType.USER_MESSAGE),
        )
    return InterviewState(
        facts=_clean_facts(payload.facts),
        status=payload.status,
        pending_proposal=pending,
        language=normalize_language(payload.language),
        topic=topic,
    )



def _resume_facts(extracted: Mapping[str, str]) -> dict[str, str | None]:
    """The five contract fields, null for anything not extracted.

    Unknown fields are dropped: the extractor is untrusted input, and
    only the five allowlisted fields may cross the boundary to Java.
    """
    facts: dict[str, str | None] = {}
    for name in REQUIRED_EXPERIENCE_FIELDS:
        value = extracted.get(name)
        facts[name] = value.strip() if isinstance(value, str) and value.strip() else None
    return facts


#: The four profile sections, in client preview order.
SECTION_KINDS = ("education", "training", "languages", "skills")


def _section_entries(
    extracted: Mapping[str, list[str]] | None,
) -> dict[str, list[str]]:
    """The four sections as cleaned entry lines, empty when unstated.

    Unknown section kinds are dropped: the extractor is untrusted
    input, and only the four contract sections may cross the boundary
    to Java. Blank entries mean absent, as with fact values.
    """
    sections: dict[str, list[str]] = {}
    for kind in SECTION_KINDS:
        entries = (extracted or {}).get(kind) or []
        sections[kind] = [
            entry.strip()
            for entry in entries
            if isinstance(entry, str) and entry.strip()
        ]
    return sections


def _is_transient_extraction_error(exc: ExtractionError) -> bool:
    """True when the extraction failure was a transient provider failure.

    ``LlmFactExtractor`` wraps an exhausted transient failure as a
    plain ``ExtractionError`` chained to the transient error, so both
    the error itself and its cause count. Anything else (malformed
    output, bad configuration) is not retryable.
    """
    return isinstance(exc, TransientExtractionError) or isinstance(
        exc.__cause__, TransientExtractionError
    )


async def _read_bounded_audio(audio: UploadFile, max_bytes: int) -> bytes:
    """Reads an upload in bounded chunks, stopping past the cap.

    The upload is never fully materialized: reading stops as soon as
    the accumulated size exceeds ``max_bytes``, so an oversized body
    is rejected with a 400 before the transcriber (and the provider)
    ever see it. At most one chunk past the cap is held in memory.
    """
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await audio.read(AUDIO_UPLOAD_CHUNK_SIZE)
        if not chunk:
            break
        chunks.append(chunk)
        total += len(chunk)
        if total > max_bytes:
            raise _ApiError(400, "INVALID_REQUEST", retryable=False)
    return b"".join(chunks)


def create_app(
    flow: InterviewFlow,
    resume_extractor: ResumeFactExtractor,
    audio_transcriber: AudioTranscriber,
    audio_synthesizer: AudioSynthesizer,
) -> FastAPI:
    """Builds the internal API from explicitly provided dependencies.

    The caller supplies the interview flow, the resume extractor, the
    audio transcriber, and the audio synthesizer; this factory never
    selects an extractor, never reads test configuration, and has no
    test-only mode at all. Production wiring is
    ``composition.create_production_app``; test wiring is
    ``tests.testing_app.create_test_app``.

    The dependencies are synchronous and may block on the network, so
    the routes run them in worker threads to keep the event loop free.
    They must therefore be safe to call concurrently.
    """
    app = FastAPI(
        title="Career Profile Agent (internal)",
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )
    interview_flow = flow
    resume_extraction = resume_extractor
    audio_transcription = audio_transcriber
    audio_synthesis = audio_synthesizer

    @app.exception_handler(_ApiError)
    async def _api_error_handler(_: Request, exc: _ApiError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code, content=_error_body(exc.code, exc.retryable)
        )

    @app.exception_handler(RequestValidationError)
    async def _validation_handler(_: Request, __: RequestValidationError) -> JSONResponse:
        return JSONResponse(status_code=400, content=_error_body("INVALID_REQUEST", False))

    @app.exception_handler(ConfigurationError)
    async def _configuration_error_handler(
        _: Request, exc: ConfigurationError
    ) -> JSONResponse:
        # A permanent configuration mistake (e.g. a typo in a numeric
        # setting) is not retryable: retrying the same request can
        # never succeed until the setting is fixed. The message names
        # the variable and never carries a secret value, so it is safe
        # to log. Registered for the specific type so it wins over the
        # generic Exception handler below (Starlette resolves handlers
        # by exception class); the endpoint tests pin that ordering.
        logger.warning("configuration error: %s", exc)
        return JSONResponse(
            status_code=500, content=_error_body("CONFIGURATION_ERROR", False)
        )

    @app.exception_handler(AudioValidationError)
    async def _audio_validation_handler(
        _: Request, exc: AudioValidationError
    ) -> JSONResponse:
        logger.warning("audio validation failed: %s", exc)
        return JSONResponse(
            status_code=400, content=_error_body("INVALID_REQUEST", False)
        )

    @app.exception_handler(AudioNotConfiguredError)
    async def _audio_not_configured_handler(
        _: Request, exc: AudioNotConfiguredError
    ) -> JSONResponse:
        # A missing key (or credentials the provider rejects) is a
        # deployment problem, not a bad request: never retryable, and
        # the message never names the key.
        logger.warning("audio not configured: %s", exc)
        return JSONResponse(
            status_code=500, content=_error_body("AUDIO_NOT_CONFIGURED", False)
        )

    @app.exception_handler(AudioProviderError)
    async def _audio_provider_handler(
        _: Request, exc: AudioProviderError
    ) -> JSONResponse:
        logger.warning("audio provider failed: %s", exc)
        return JSONResponse(
            status_code=500, content=_error_body("AUDIO_PROVIDER_FAILED", True)
        )

    @app.exception_handler(Exception)
    async def _unexpected_handler(request: Request, _: Exception) -> JSONResponse:
        logger.exception(
            "turn failed correlation_id=%s", request.headers.get("x-correlation-id")
        )
        return JSONResponse(status_code=500, content=_error_body("INTERNAL_ERROR", True))

    @app.get("/")
    async def root() -> dict:
        return {"status": "ok", "service": "career-agent"}

    @app.post(TURN_PATH, dependencies=[Depends(_require_internal_credential)])
    async def run_turn(payload: TurnRequest) -> dict:
        if payload.contract_version != CONTRACT_VERSION:
            raise _ApiError(400, "UNSUPPORTED_CONTRACT_VERSION", retryable=False)
        state = _to_interview_state(payload)
        response = await run_in_threadpool(
            interview_flow.handle_turn, state, payload.user_message
        )
        body = response.model_dump(by_alias=True, mode="json")
        # the full merged candidate set after the turn (contract §8.1)
        body["facts"] = dict(state.facts)
        # the interview language after the turn: the locked session
        # language when set, English otherwise (a turn that was blocked
        # before extraction never detects). Java persists this value.
        body["language"] = state.language or "en"
        body["contractVersion"] = CONTRACT_VERSION
        logger.info(
            "turn correlation_id=%s session_id=%s type=%s",
            payload.correlation_id,
            payload.session_id,
            response.type.value,
        )
        return body

    @app.post(RESUME_PATH, dependencies=[Depends(_require_internal_credential)])
    async def extract_resume(payload: ResumeExtractRequest) -> dict:
        """Extract the most recent work experience from resume text.

        One experience only, by design: the resume prompt returns the
        most recent experience, and later increments can add the rest.
        The LLM only extracts facts; it never writes the profile. The
        Java backend validates everything returned against the
        five-field allowlist before storing anything, and accepts any
        non-blank value, including end_date "present" for a current
        role. Extraction failures are 500s: retryable only for
        transient provider failures, never for malformed output.
        """
        if payload.contract_version != CONTRACT_VERSION:
            raise _ApiError(400, "UNSUPPORTED_CONTRACT_VERSION", retryable=False)
        if not payload.resume_text.strip():
            raise _ApiError(400, "INVALID_REQUEST", retryable=False)
        if len(payload.resume_text) > MAX_RESUME_TEXT_CHARS:
            raise _ApiError(400, "INVALID_REQUEST", retryable=False)
        try:
            extracted = await run_in_threadpool(
                resume_extraction.extract_resume, payload.resume_text
            )
        except ExtractionError as exc:
            retryable = _is_transient_extraction_error(exc)
            logger.warning(
                "resume extraction failed correlation_id=%s retryable=%s",
                payload.correlation_id,
                retryable,
            )
            raise _ApiError(500, "EXTRACTION_FAILED", retryable=retryable) from exc
        facts = _resume_facts(extracted)
        logger.info(
            "resume extraction correlation_id=%s fields=%d",
            payload.correlation_id,
            sum(1 for value in facts.values() if value is not None),
        )
        return {"facts": facts, "contractVersion": CONTRACT_VERSION}

    @app.post(EXPERIENCES_PATH, dependencies=[Depends(_require_internal_credential)])
    async def extract_experiences(payload: ResumeExperiencesRequest) -> dict:
        """Extract every work experience from pasted career text.

        Quick Build path: all experiences in document order, each with
        the five contract fields and null for anything not stated, plus
        the four profile sections as entry lines, so the user reviews
        and completes the batch in the client before anything is
        confirmed. Empty lists are valid results. The
        existing single-experience endpoint is unchanged. Extraction
        failures are 500s: retryable only for transient provider
        failures, never for malformed output.
        """
        if payload.contract_version != CONTRACT_VERSION:
            raise _ApiError(400, "UNSUPPORTED_CONTRACT_VERSION", retryable=False)
        if not payload.resume_text.strip():
            raise _ApiError(400, "INVALID_REQUEST", retryable=False)
        if len(payload.resume_text) > MAX_RESUME_TEXT_CHARS:
            raise _ApiError(400, "INVALID_REQUEST", retryable=False)
        try:
            extracted = await run_in_threadpool(
                resume_extraction.extract_experiences,
                payload.resume_text,
                payload.language,
            )
        except ExtractionError as exc:
            retryable = _is_transient_extraction_error(exc)
            logger.warning(
                "experiences extraction failed correlation_id=%s retryable=%s",
                payload.correlation_id,
                retryable,
            )
            raise _ApiError(500, "EXTRACTION_FAILED", retryable=retryable) from exc
        experiences = [_resume_facts(item) for item in extracted[0]]
        sections = _section_entries(extracted[1])
        language = normalize_language(extracted[2]) or payload.language
        logger.info(
            "experiences extraction correlation_id=%s experiences=%d "
            "section_entries=%d language=%s",
            payload.correlation_id,
            len(experiences),
            sum(len(entries) for entries in sections.values()),
            language,
        )
        return {
            "experiences": experiences,
            "sections": sections,
            "language": language,
            "contractVersion": CONTRACT_VERSION,
        }

    @app.post(TRANSCRIBE_PATH, dependencies=[Depends(_require_internal_credential)])
    async def transcribe_audio(
        audio: UploadFile = File(...),
        contract_version: str = Form(..., alias="contractVersion", min_length=1),
        session_id: UUID = Form(..., alias="sessionId"),
        correlation_id: str = Form(..., alias="correlationId", min_length=1),
        language: str | None = Form(default=None),
    ) -> dict:
        """Transcribe one spoken turn.

        The audio file plus the session and correlation ids, the
        contract version, and an optional language hint. The response
        language is what the provider detected (or the hint when
        detection is unavailable); the transcript is returned as-is
        for the caller to review before it becomes a turn. Audio is
        never persisted and never logged.
        """
        if contract_version != CONTRACT_VERSION:
            raise _ApiError(400, "UNSUPPORTED_CONTRACT_VERSION", retryable=False)
        content_type = audio.content_type
        if content_type not in ALLOWED_AUDIO_CONTENT_TYPES:
            raise _ApiError(400, "INVALID_REQUEST", retryable=False)
        # The cap is read here so the bounded read can stop early; a
        # malformed audio setting still answers CONFIGURATION_ERROR
        # through the handler, as it did when the transcriber built
        # the config itself. The transcriber keeps its own byte check
        # as defense in depth.
        data = await _read_bounded_audio(audio, AudioConfig.from_env().max_bytes)
        result = await run_in_threadpool(
            audio_transcription.transcribe, data, content_type, language
        )
        logger.info(
            "transcription correlation_id=%s session_id=%s language=%s",
            correlation_id,
            session_id,
            result.language,
        )
        return {
            "transcript": result.transcript,
            "language": result.language,
            "contractVersion": CONTRACT_VERSION,
        }

    @app.post(SYNTHESIZE_PATH, dependencies=[Depends(_require_internal_credential)])
    async def synthesize_audio(payload: SynthesizeRequest) -> Response:
        """Synthesize reply text into spoken audio.

        The text is the reply the interview already produced, in the
        locked session language. The response is audio/wav bytes, not
        JSON; typed JSON error bodies still apply on failure. The text
        is message content, so it is never logged; the log carries the
        correlation id and metadata only. No session state is read or
        written, and no audio is stored.
        """
        if payload.contract_version != CONTRACT_VERSION:
            raise _ApiError(400, "UNSUPPORTED_CONTRACT_VERSION", retryable=False)
        data = await run_in_threadpool(
            audio_synthesis.synthesize,
            payload.text,
            payload.language,
            payload.voice,
        )
        logger.info(
            "synthesis correlation_id=%s language=%s audio_bytes=%d",
            payload.correlation_id,
            payload.language,
            len(data),
        )
        return Response(content=data, media_type="audio/wav")

    return app
