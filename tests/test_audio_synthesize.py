"""Tests for the internal audio synthesize endpoint.

The FastAPI TestClient runs the app in-process (no sockets), with a
fake synthesizer: every case is deterministic, and the assertions
pin the contract the Java client relies on: the JSON request, the
audio/wav response, the typed error bodies, the credential
boundary, contract versioning, and the error mapping (unusable
text, missing key, transient provider failure, malformed settings).
The cases that need the real synthesizer (missing key, malformed
settings) use the production wiring with a dummy key or none, and
never reach the provider.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from career_agent.api import SYNTHESIZE_PATH, create_app
from career_agent.audio_wire import AudioProviderError, AudioValidationError
from career_agent.composition import create_production_app
from career_agent.interview import InterviewFlow, NullFactExtractor
from career_agent.speech import MAX_SYNTHESIZE_TEXT_CHARS, AudioSynthesizer
from testing_app import NullAudioTranscriber, NullResumeExtractor

CREDENTIAL = "test-secret"
HEADERS = {"X-Internal-Credential": CREDENTIAL}
CORRELATION_ID = "corr-123"
FAKE_MP3 = b"ID3\x04\x00\x00\x00\x00\x00\x00fake mp3 bytes"


@pytest.fixture(autouse=True)
def _credential_configured(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CAREER_AGENT_INTERNAL_CREDENTIAL", CREDENTIAL)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("CAREER_AGENT_AUDIO_TTS_MODEL", raising=False)
    monkeypatch.delenv("CAREER_AGENT_AUDIO_TTS_VOICE", raising=False)


class FakeAudioSynthesizer:
    """Fake AudioSynthesizer: records calls, returns canned audio or raises."""

    def __init__(
        self,
        result: bytes | None = None,
        error: Exception | None = None,
    ) -> None:
        self._result = result if result is not None else FAKE_MP3
        self._error = error
        self.calls: list[tuple[str, str, str | None]] = []

    def synthesize(
        self, text: str, language: str, voice: str | None
    ) -> bytes:
        self.calls.append((text, language, voice))
        if self._error is not None:
            raise self._error
        return self._result


def make_client(synthesizer: AudioSynthesizer) -> TestClient:
    return TestClient(
        create_app(
            InterviewFlow(NullFactExtractor()),
            NullResumeExtractor(),
            NullAudioTranscriber(),
            synthesizer,
        ),
        raise_server_exceptions=False,
    )


def _payload(**overrides: object) -> dict:
    body: dict = {
        "contractVersion": "1",
        "text": "Ola, aqui esta a tua experiencia.",
        "language": "pt",
        "correlationId": CORRELATION_ID,
    }
    body.update(overrides)
    return body


def _post(client: TestClient, headers: dict | None = HEADERS, **overrides: object):
    return client.post(SYNTHESIZE_PATH, json=_payload(**overrides), headers=headers)


def _error(code: str, retryable: bool) -> dict:
    return {"error": {"code": code, "retryable": retryable}}


# --- Endpoint: happy path ----------------------------------------------------

def test_valid_text_returns_audio_wav_bytes() -> None:
    fake = FakeAudioSynthesizer()
    response = _post(make_client(fake), voice="marin")

    assert response.status_code == 200
    assert response.headers["content-type"] == "audio/wav"
    assert response.content == FAKE_MP3
    assert fake.calls == [
        ("Ola, aqui esta a tua experiencia.", "pt", "marin")
    ]


def test_synthesize_without_voice_passes_none_through() -> None:
    # The route passes the absent voice through; the client resolves
    # the configured default voice (pinned in test_speech.py).
    fake = FakeAudioSynthesizer()
    response = _post(make_client(fake))
    assert response.status_code == 200
    assert fake.calls[0][2] is None


def test_synthesize_normalizes_a_regional_language() -> None:
    fake = FakeAudioSynthesizer()
    response = _post(make_client(fake), language="pt-PT")
    assert response.status_code == 200
    assert fake.calls[0][1] == "pt"


# --- Endpoint: credential and contract ---------------------------------------

def test_synthesize_without_credential_is_401() -> None:
    response = _post(make_client(FakeAudioSynthesizer()), headers=None)
    assert response.status_code == 401
    assert response.json() == _error("UNAUTHORIZED", False)


def test_synthesize_wrong_contract_version_is_400() -> None:
    response = _post(
        make_client(FakeAudioSynthesizer()), contractVersion="2"
    )
    assert response.status_code == 400
    assert response.json() == _error("UNSUPPORTED_CONTRACT_VERSION", False)


def test_synthesize_missing_text_is_400() -> None:
    client = make_client(FakeAudioSynthesizer())
    body = _payload()
    del body["text"]
    response = client.post(SYNTHESIZE_PATH, json=body, headers=HEADERS)
    assert response.status_code == 400
    assert response.json() == _error("INVALID_REQUEST", False)


# --- Endpoint: text, language, and voice validation --------------------------

def test_synthesize_empty_text_is_400() -> None:
    fake = FakeAudioSynthesizer()
    for text in ("", "   "):
        response = _post(make_client(fake), text=text)
        assert response.status_code == 400
        assert response.json() == _error("INVALID_REQUEST", False)
    assert fake.calls == []


def test_synthesize_over_cap_text_is_400() -> None:
    fake = FakeAudioSynthesizer()
    response = _post(
        make_client(fake), text="x" * (MAX_SYNTHESIZE_TEXT_CHARS + 1)
    )
    assert response.status_code == 400
    assert response.json() == _error("INVALID_REQUEST", False)
    assert fake.calls == []


def test_synthesize_text_at_the_cap_is_accepted() -> None:
    fake = FakeAudioSynthesizer()
    response = _post(
        make_client(fake), text="x" * MAX_SYNTHESIZE_TEXT_CHARS
    )
    assert response.status_code == 200
    assert response.content == FAKE_MP3


def test_synthesize_unsupported_language_is_400() -> None:
    fake = FakeAudioSynthesizer()
    for language in ("fr", "Portuguese", ""):
        response = _post(make_client(fake), language=language)
        assert response.status_code == 400
        assert response.json() == _error("INVALID_REQUEST", False)
    assert fake.calls == []


def test_synthesize_blank_voice_is_400() -> None:
    fake = FakeAudioSynthesizer()
    for voice in ("", "   "):
        response = _post(make_client(fake), voice=voice)
        assert response.status_code == 400
        assert response.json() == _error("INVALID_REQUEST", False)
    assert fake.calls == []


def test_synthesize_provider_rejected_voice_is_400() -> None:
    # An unknown voice is a caller choice, not a server setting: the
    # provider rejects it and the endpoint answers 400.
    fake = FakeAudioSynthesizer(error=AudioValidationError("unknown voice"))
    response = _post(make_client(fake), voice="not-a-voice")
    assert response.status_code == 400
    assert response.json() == _error("INVALID_REQUEST", False)


# --- Endpoint: provider and configuration failures ---------------------------

def test_synthesize_transient_provider_failure_is_retryable_500() -> None:
    fake = FakeAudioSynthesizer(error=AudioProviderError("provider down"))
    response = _post(make_client(fake))
    assert response.status_code == 500
    assert response.json() == _error("AUDIO_PROVIDER_FAILED", True)


def test_synthesize_without_openai_key_is_non_retryable_500() -> None:
    # The production app still starts and serves without a key; only
    # the synthesize call fails, and it never retries.
    client = TestClient(create_production_app(), raise_server_exceptions=False)
    assert client.get("/").status_code == 200
    response = _post(client)
    assert response.status_code == 500
    assert response.json() == _error("AUDIO_NOT_CONFIGURED", False)


def test_synthesize_malformed_tts_model_is_configuration_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CAREER_AGENT_AUDIO_TTS_MODEL", "")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    client = TestClient(create_production_app(), raise_server_exceptions=False)
    response = _post(client, voice="marin")
    assert response.status_code == 500
    assert response.json() == _error("CONFIGURATION_ERROR", False)


def test_synthesize_malformed_tts_voice_is_configuration_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CAREER_AGENT_AUDIO_TTS_VOICE", "   ")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    client = TestClient(create_production_app(), raise_server_exceptions=False)
    response = _post(client)
    assert response.status_code == 500
    assert response.json() == _error("CONFIGURATION_ERROR", False)
