"""Tests for the internal audio transcribe endpoint.

The FastAPI TestClient runs the app in-process (no sockets), with a
fake transcriber: every case is deterministic, and the assertions
pin the contract the Java client relies on: the multipart request,
the typed error bodies, the credential boundary, contract
versioning, and the error mapping (unusable audio, missing key,
transient provider failure, malformed settings). The route enforces
the byte cap with a bounded read before the transcriber runs, so an
oversize body is rejected without being fully buffered or sent to
the provider; the cases that need the real transcriber (missing key,
malformed settings) use the production wiring with a dummy key or
none, and never reach the provider.
"""

from __future__ import annotations

import asyncio
import pytest
from fastapi.testclient import TestClient

from career_agent.api import (
    AUDIO_UPLOAD_CHUNK_SIZE,
    TRANSCRIBE_PATH,
    _ApiError,
    _read_bounded_audio,
    create_app,
)
from career_agent.audio import (
    AudioTranscriber,
    OpenAiAudioClient,
    TranscriptionResult,
)
from career_agent.audio_config import AudioConfig
from career_agent.audio_wire import AudioProviderError, AudioValidationError
from career_agent.composition import create_production_app
from career_agent.interview import InterviewFlow, NullFactExtractor
from test_audio import silent_wav
from testing_app import NullAudioSynthesizer, NullResumeExtractor

CREDENTIAL = "test-secret"
HEADERS = {"X-Internal-Credential": CREDENTIAL}
SESSION_ID = "44444444-4444-4444-4444-444444444444"
CORRELATION_ID = "corr-123"


@pytest.fixture(autouse=True)
def _credential_configured(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CAREER_AGENT_INTERNAL_CREDENTIAL", CREDENTIAL)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("CAREER_AGENT_AUDIO_TRANSCRIBE_MODEL", raising=False)
    monkeypatch.delenv("CAREER_AGENT_AUDIO_MAX_SECONDS", raising=False)
    monkeypatch.delenv("CAREER_AGENT_AUDIO_MAX_BYTES", raising=False)


class FakeAudioTranscriber:
    """Fake AudioTranscriber: records calls, returns a canned result or raises."""

    def __init__(
        self,
        result: TranscriptionResult | None = None,
        error: Exception | None = None,
    ) -> None:
        self._result = result or TranscriptionResult(
            transcript="Ola, trabalhei no Banco Exemplo", language="pt"
        )
        self._error = error
        self.calls: list[tuple[bytes, str, str | None]] = []

    def transcribe(
        self,
        audio: bytes,
        content_type: str,
        language: str | None,
    ) -> TranscriptionResult:
        self.calls.append((audio, content_type, language))
        if self._error is not None:
            raise self._error
        return self._result


def make_client(transcriber: AudioTranscriber) -> TestClient:
    return TestClient(
        create_app(
            InterviewFlow(NullFactExtractor()),
            NullResumeExtractor(),
            transcriber,
            NullAudioSynthesizer(),
        ),
        raise_server_exceptions=False,
    )


def _form(**overrides: object) -> dict:
    fields: dict = {
        "contractVersion": "1",
        "sessionId": SESSION_ID,
        "correlationId": CORRELATION_ID,
    }
    fields.update(overrides)
    return fields


def _post(
    client: TestClient,
    audio: bytes | None = None,
    content_type: str = "audio/wav",
    filename: str = "clip.wav",
    headers: dict | None = HEADERS,
    **form_overrides: object,
):
    files = None
    if audio is not None:
        files = {"audio": (filename, audio, content_type)}
    return client.post(
        TRANSCRIBE_PATH, files=files, data=_form(**form_overrides), headers=headers
    )


def _error(code: str, retryable: bool) -> dict:
    return {"error": {"code": code, "retryable": retryable}}


# --- Endpoint: happy path ----------------------------------------------------

def test_valid_audio_returns_transcript_and_detected_language() -> None:
    # The hint ("en") is passed through, but the response language is
    # what the transcriber detected ("pt"), not the hint.
    wav = silent_wav()
    fake = FakeAudioTranscriber()
    response = _post(make_client(fake), audio=wav, language="en")

    assert response.status_code == 200
    assert response.json() == {
        "transcript": "Ola, trabalhei no Banco Exemplo",
        "language": "pt",
        "contractVersion": "1",
    }
    assert fake.calls == [(wav, "audio/wav", "en")]


def test_transcribe_without_language_hint() -> None:
    fake = FakeAudioTranscriber()
    response = _post(make_client(fake), audio=silent_wav())
    assert response.status_code == 200
    assert fake.calls[0][2] is None


# --- Endpoint: the uploaded filename is ignored ------------------------------

@pytest.mark.parametrize(
    "filename",
    [
        'evil".wav',
        "evil\r\nContent-Type: text/html\r\n\r\n.wav",
        "../../etc/passwd.wav",
        "recording.wav",
    ],
)
def test_transcribe_ignores_the_uploaded_filename(filename: str) -> None:
    # The name never reaches the transcriber or the provider: the
    # provider file part always carries the fixed name built from the
    # validated content type, so a malicious name is accepted as a
    # plain upload and cannot alter any header.
    fake = FakeAudioTranscriber()
    response = _post(make_client(fake), audio=silent_wav(), filename=filename)
    assert response.status_code == 200
    assert fake.calls == [(silent_wav(), "audio/wav", None)]


# --- Endpoint: credential and contract ---------------------------------------

def test_transcribe_without_credential_is_401() -> None:
    response = _post(
        make_client(FakeAudioTranscriber()), audio=silent_wav(), headers=None
    )
    assert response.status_code == 401
    assert response.json() == _error("UNAUTHORIZED", False)


def test_transcribe_wrong_contract_version_is_400() -> None:
    response = _post(
        make_client(FakeAudioTranscriber()),
        audio=silent_wav(),
        contractVersion="2",
    )
    assert response.status_code == 400
    assert response.json() == _error("UNSUPPORTED_CONTRACT_VERSION", False)


def test_transcribe_missing_audio_part_is_400() -> None:
    response = _post(make_client(FakeAudioTranscriber()), audio=None)
    assert response.status_code == 400
    assert response.json() == _error("INVALID_REQUEST", False)


def test_transcribe_bad_session_id_is_400() -> None:
    response = _post(
        make_client(FakeAudioTranscriber()),
        audio=silent_wav(),
        sessionId="not-a-uuid",
    )
    assert response.status_code == 400
    assert response.json() == _error("INVALID_REQUEST", False)


# --- Endpoint: audio validation ----------------------------------------------

def test_transcribe_unsupported_format_is_400() -> None:
    fake = FakeAudioTranscriber()
    response = _post(
        make_client(fake), audio=b"fake ogg bytes", content_type="audio/ogg"
    )
    assert response.status_code == 400
    assert response.json() == _error("INVALID_REQUEST", False)
    assert fake.calls == []


def test_transcribe_oversize_audio_is_400() -> None:
    client = make_client(
        OpenAiAudioClient(AudioConfig(max_bytes=10, api_key="test-key"))
    )
    response = _post(client, audio=b"x" * 100)
    assert response.status_code == 400
    assert response.json() == _error("INVALID_REQUEST", False)


def test_transcribe_oversize_audio_is_rejected_before_the_transcriber(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The route enforces the configured cap while reading, so the
    # transcriber (and the provider) never see an oversize body.
    monkeypatch.setenv("CAREER_AGENT_AUDIO_MAX_BYTES", "10")
    fake = FakeAudioTranscriber()
    response = _post(make_client(fake), audio=b"x" * 100)
    assert response.status_code == 400
    assert response.json() == _error("INVALID_REQUEST", False)
    assert fake.calls == []


class _SpyUpload:
    """An upload that tracks how much was read and refuses to serve more
    once the cap is already exceeded: a route that keeps reading past
    the limit fails loudly instead of silently buffering the rest."""

    def __init__(self, body: bytes, limit: int) -> None:
        self._body = body
        self._limit = limit
        self._offset = 0
        self.served = 0
        self.reads = 0

    async def read(self, size: int = -1) -> bytes:
        if self.served > self._limit:
            raise AssertionError("read past the byte cap")
        end = len(self._body) if size < 0 else min(len(self._body), self._offset + size)
        chunk = self._body[self._offset:end]
        self._offset += len(chunk)
        self.served += len(chunk)
        self.reads += 1
        return chunk


def test_oversize_upload_stops_reading_early() -> None:
    # A 200 KiB body with a 10 byte cap: the bounded read stops after
    # the first chunk, so most of the body is never buffered. The
    # coroutine is driven with asyncio.run (no async test runner in
    # this repo); the spy refuses any read past the cap, so a route
    # that kept reading would fail loudly instead of silently
    # buffering the rest.
    body = b"x" * 200_000
    spy = _SpyUpload(body, limit=10)
    with pytest.raises(_ApiError) as excinfo:
        asyncio.run(_read_bounded_audio(spy, max_bytes=10))  # type: ignore[arg-type]
    assert excinfo.value.status_code == 400
    assert excinfo.value.code == "INVALID_REQUEST"
    assert spy.served < len(body)
    assert spy.served <= 10 + AUDIO_UPLOAD_CHUNK_SIZE
    assert spy.reads == 1


def test_bounded_read_returns_small_uploads_whole() -> None:
    spy = _SpyUpload(silent_wav(), limit=10_000_000)
    data = asyncio.run(_read_bounded_audio(spy, max_bytes=10_000_000))  # type: ignore[arg-type]
    assert data == silent_wav()


def test_transcribe_provider_rejected_audio_is_400() -> None:
    fake = FakeAudioTranscriber(error=AudioValidationError("bad audio"))
    response = _post(make_client(fake), audio=silent_wav())
    assert response.status_code == 400
    assert response.json() == _error("INVALID_REQUEST", False)


# --- Endpoint: provider and configuration failures ---------------------------

def test_transcribe_transient_provider_failure_is_retryable_500() -> None:
    fake = FakeAudioTranscriber(error=AudioProviderError("provider down"))
    response = _post(make_client(fake), audio=silent_wav())
    assert response.status_code == 500
    assert response.json() == _error("AUDIO_PROVIDER_FAILED", True)


def test_transcribe_without_openai_key_is_non_retryable_500() -> None:
    # The production app still starts and serves without a key; only
    # the transcribe call fails, and it never retries.
    client = TestClient(create_production_app(), raise_server_exceptions=False)
    assert client.get("/").status_code == 200
    response = _post(client, audio=silent_wav())
    assert response.status_code == 500
    assert response.json() == _error("AUDIO_NOT_CONFIGURED", False)


def test_transcribe_malformed_audio_setting_is_configuration_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CAREER_AGENT_AUDIO_TRANSCRIBE_MODEL", "")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    client = TestClient(create_production_app(), raise_server_exceptions=False)
    response = _post(client, audio=silent_wav())
    assert response.status_code == 500
    assert response.json() == _error("CONFIGURATION_ERROR", False)
