"""Tests for the Realtime speech synthesis client.

The WebSocket transport is faked: no test calls the provider. The
tests pin the session the client opens (URL, auth header, verbatim
instructions, voice, PCM format), the WAV wrapping of the streamed
audio, the local validation (text cap, language, voice), and the
error mapping (handshake failures, error events, unknown model as
a configuration error, timeouts, empty audio).
"""

from __future__ import annotations

import base64
import io
import json
import wave

import pytest

from career_agent.audio_config import AudioConfig
from career_agent.audio_wire import (
    AudioNotConfiguredError,
    AudioProviderError,
    AudioValidationError,
)
from career_agent.config import ConfigurationError
from career_agent.realtime_speech import pcm16_to_wav, verbatim_instructions
from career_agent.realtime_ws import WebSocketError, WebSocketHandshakeError
from career_agent.speech import MAX_SYNTHESIZE_TEXT_CHARS, OpenAiSpeechClient

FAKE_PCM = b"\x00\x00\x10\x27\x00\x00\xf0\xd8" * 4


def _audio_events(pcm: bytes = FAKE_PCM) -> list[dict]:
    half = len(pcm) // 2
    return [
        {"type": "session.created"},
        {"type": "session.updated"},
        {"type": "response.created"},
        {"type": "response.output_audio.delta",
         "delta": base64.b64encode(pcm[:half]).decode()},
        {"type": "response.output_audio.delta",
         "delta": base64.b64encode(pcm[half:]).decode()},
        {"type": "response.output_audio_transcript.done",
         "transcript": "ignored"},
        {"type": "response.done", "response": {"status": "completed"}},
    ]


class _FakeConnection:
    """Scripted server events; records what the client sent."""

    def __init__(self, events: list[dict]) -> None:
        self._events = [json.dumps(e) for e in events]
        self.sent: list[dict] = []
        self.closed = False

    def __enter__(self) -> "_FakeConnection":
        return self

    def __exit__(self, *exc: object) -> bool:
        self.closed = True
        return False

    def set_timeout(self, seconds: float) -> None:
        pass

    def send_text(self, text: str) -> None:
        self.sent.append(json.loads(text))

    def recv_text(self) -> str:
        if not self._events:
            raise WebSocketError("no more scripted events")
        return self._events.pop(0)


class _FakeConnector:
    """Records the connect call; answers scripted or raises."""

    def __init__(
        self,
        events: list[dict] | None = None,
        error: Exception | None = None,
    ) -> None:
        self.connection = _FakeConnection(
            events if events is not None else _audio_events()
        )
        self._error = error
        self.calls: list[dict] = []

    def __call__(self, url, *, headers, timeout_seconds):  # noqa: ANN001, ANN202
        self.calls.append(
            {"url": url, "headers": headers, "timeout": timeout_seconds}
        )
        if self._error is not None:
            raise self._error
        return self.connection


def _synthesize(
    fake: _FakeConnector,
    text: str = "Ola, aqui esta a tua experiencia.",
    language: str = "pt",
    voice: str | None = None,
    **overrides: object,
) -> bytes:
    config = AudioConfig(api_key="test-key", **overrides)  # type: ignore[arg-type]
    return OpenAiSpeechClient(config, connector=fake).synthesize(
        text, language, voice
    )


# --- Session shape -----------------------------------------------------------

def test_client_opens_a_verbatim_realtime_session() -> None:
    fake = _FakeConnector()
    result = _synthesize(fake, voice="marin")

    assert result == pcm16_to_wav(FAKE_PCM)
    assert len(fake.calls) == 1
    call = fake.calls[0]
    assert call["url"] == (
        "wss://api.openai.com/v1/realtime?model=gpt-realtime-2.1-mini"
    )
    assert call["headers"] == {"Authorization": "Bearer test-key"}
    sent = fake.connection.sent
    assert [e["type"] for e in sent] == [
        "session.update", "conversation.item.create", "response.create",
    ]
    session = sent[0]["session"]
    assert session["type"] == "realtime"
    assert session["output_modalities"] == ["audio"]
    assert session["audio"]["input"]["turn_detection"] is None
    assert session["audio"]["output"] == {
        "format": {"type": "audio/pcm", "rate": 24000},
        "voice": "marin",
    }
    instructions = session["instructions"]
    assert "exactly as written" in instructions
    assert "Portuguese" in instructions
    assert "Do not" in instructions and "answer" in instructions
    item = sent[1]["item"]
    assert item["role"] == "user"
    assert item["content"] == [
        {"type": "input_text", "text": "Ola, aqui esta a tua experiencia."}
    ]
    assert sent[2]["response"] == {"output_modalities": ["audio"]}
    assert fake.connection.closed


def test_result_is_a_wav_of_the_streamed_pcm() -> None:
    result = _synthesize(_FakeConnector())
    with wave.open(io.BytesIO(result), "rb") as wav:
        assert wav.getnchannels() == 1
        assert wav.getsampwidth() == 2
        assert wav.getframerate() == 24000
        assert wav.readframes(wav.getnframes()) == FAKE_PCM


def test_client_uses_the_configured_voice_when_none_is_given() -> None:
    fake = _FakeConnector()
    _synthesize(fake, voice=None)
    assert fake.connection.sent[0]["session"]["audio"]["output"]["voice"] == "marin"

    fake = _FakeConnector()
    _synthesize(fake, voice=None, tts_voice="cedar")
    assert fake.connection.sent[0]["session"]["audio"]["output"]["voice"] == "cedar"


def test_client_sends_custom_model_and_base_url() -> None:
    fake = _FakeConnector()
    _synthesize(fake, tts_model="gpt-realtime-2.1", base_url="http://localhost:8080")
    assert fake.calls[0]["url"] == (
        "ws://localhost:8080/v1/realtime?model=gpt-realtime-2.1"
    )


def test_client_normalizes_a_regional_language() -> None:
    fake = _FakeConnector()
    _synthesize(fake, language="pt-PT")
    instructions = fake.connection.sent[0]["session"]["instructions"]
    assert "Portuguese" in instructions


def test_verbatim_instructions_name_the_language() -> None:
    assert "in English" in verbatim_instructions("en")
    assert "in Portuguese" in verbatim_instructions("pt")


# --- Local validation --------------------------------------------------------

def test_client_rejects_empty_text_and_over_cap_text() -> None:
    fake = _FakeConnector()
    client = OpenAiSpeechClient(AudioConfig(api_key="test-key"), connector=fake)
    with pytest.raises(AudioValidationError):
        client.synthesize("", "en", None)
    with pytest.raises(AudioValidationError):
        client.synthesize("   ", "en", None)
    with pytest.raises(AudioValidationError):
        client.synthesize("x" * (MAX_SYNTHESIZE_TEXT_CHARS + 1), "en", None)
    assert fake.calls == []


def test_client_accepts_text_at_the_cap() -> None:
    result = _synthesize(_FakeConnector(), text="x" * MAX_SYNTHESIZE_TEXT_CHARS)
    assert result == pcm16_to_wav(FAKE_PCM)


def test_client_rejects_unsupported_language() -> None:
    fake = _FakeConnector()
    client = OpenAiSpeechClient(AudioConfig(api_key="test-key"), connector=fake)
    for language in ("fr", "Portuguese", ""):
        with pytest.raises(AudioValidationError):
            client.synthesize("hello", language, None)
    with pytest.raises(AudioValidationError):
        client.synthesize("hello", None, None)  # type: ignore[arg-type]
    assert fake.calls == []


def test_client_rejects_blank_voice() -> None:
    fake = _FakeConnector()
    client = OpenAiSpeechClient(AudioConfig(api_key="test-key"), connector=fake)
    with pytest.raises(AudioValidationError):
        client.synthesize("hello", "en", "")
    with pytest.raises(AudioValidationError):
        client.synthesize("hello", "en", "   ")
    assert fake.calls == []


# --- Missing key -------------------------------------------------------------

def test_client_without_key_fails_at_construction() -> None:
    with pytest.raises(AudioNotConfiguredError):
        OpenAiSpeechClient(AudioConfig(api_key=""))


# --- Provider failures -------------------------------------------------------

@pytest.mark.parametrize("code", [401, 403])
def test_handshake_auth_failure_is_not_configured(code: int) -> None:
    fake = _FakeConnector(error=WebSocketHandshakeError(code, b""))
    with pytest.raises(AudioNotConfiguredError):
        _synthesize(fake)


def test_handshake_400_is_a_validation_error() -> None:
    body = b'{"error": {"message": "unknown voice"}}'
    fake = _FakeConnector(error=WebSocketHandshakeError(400, body))
    with pytest.raises(AudioValidationError):
        _synthesize(fake, voice="not-a-voice")


def test_handshake_unknown_model_is_a_configuration_error() -> None:
    body = json.dumps(
        {"error": {"code": "model_not_found", "message": "no such model"}}
    ).encode()
    fake = _FakeConnector(error=WebSocketHandshakeError(400, body))
    with pytest.raises(ConfigurationError) as excinfo:
        _synthesize(fake)
    assert "CAREER_AGENT_AUDIO_TTS_MODEL" in str(excinfo.value)


@pytest.mark.parametrize("code", [500, 502, 503])
def test_handshake_5xx_is_a_transient_failure(code: int) -> None:
    fake = _FakeConnector(error=WebSocketHandshakeError(code, b""))
    with pytest.raises(AudioProviderError):
        _synthesize(fake)


def test_error_event_unknown_voice_is_a_validation_error() -> None:
    events = [
        {"type": "session.created"},
        {"type": "error", "error": {
            "code": "invalid_value", "param": "session.audio.output.voice",
        }},
    ]
    with pytest.raises(AudioValidationError):
        _synthesize(_FakeConnector(events), voice="not-a-voice")


def test_error_event_unknown_model_is_a_configuration_error() -> None:
    events = [
        {"type": "error", "error": {"code": "model_not_found"}},
    ]
    with pytest.raises(ConfigurationError) as excinfo:
        _synthesize(_FakeConnector(events))
    assert "CAREER_AGENT_AUDIO_TTS_MODEL" in str(excinfo.value)


def test_incomplete_response_and_empty_audio_are_transient() -> None:
    incomplete = _audio_events()[:-1] + [
        {"type": "response.done", "response": {"status": "incomplete"}},
    ]
    with pytest.raises(AudioProviderError):
        _synthesize(_FakeConnector(incomplete))
    with pytest.raises(AudioProviderError):
        _synthesize(_FakeConnector(_audio_events(b"")))


def test_network_error_and_timeout_are_transient() -> None:
    for error in (WebSocketError("connection refused"), TimeoutError()):
        with pytest.raises(AudioProviderError):
            _synthesize(_FakeConnector(error=error))
