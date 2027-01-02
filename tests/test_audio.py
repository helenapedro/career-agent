"""Tests for the audio transcription client (audio.py, audio_wire.py).

The HTTP layer is mocked: no test calls the provider. The tests pin
the request the client sends (multipart fields, URL, auth header),
the response shapes it accepts (verbose_json and plain json), and
the error mapping (unusable audio, missing key, provider failures,
unknown model name as a configuration error).
"""

from __future__ import annotations

import io
import json
import urllib.error
import wave

import pytest

from career_agent.audio import (
    ALLOWED_AUDIO_CONTENT_TYPES,
    OpenAiAudioClient,
    TranscriptionResult,
)
from career_agent.audio_config import AudioConfig
from career_agent.audio_wire import (
    AudioNotConfiguredError,
    AudioProviderError,
    AudioValidationError,
    parse_transcription,
)
from career_agent.config import ConfigurationError

WAV = b"RIFF\x24\x00\x00\x00WAVEfmt \x10\x00\x00\x00\x01\x00\x01\x00\x40\x1f\x00\x00\x80\x3e\x00\x00\x02\x00\x10\x00data\x00\x00\x00\x00"


def silent_wav(seconds: float = 0.1, sample_rate: int = 8000) -> bytes:
    """A tiny silent WAV, built with the stdlib: no real recording."""
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(b"\x00\x00" * int(seconds * sample_rate))
    return buffer.getvalue()


class _FakeResponse:
    def __init__(self, body: bytes) -> None:
        self._body = body

    def read(self) -> bytes:
        return self._body

    def __enter__(self) -> "_FakeResponse":
        return self

    def __exit__(self, *exc: object) -> bool:
        return False


class _FakeUrlopen:
    """Records the request; answers with a canned body or raises."""

    def __init__(
        self,
        body: bytes | None = None,
        error: Exception | None = None,
    ) -> None:
        self._body = body if body is not None else b'{"text": "hello"}'
        self._error = error
        self.requests: list = []

    def __call__(self, request, timeout=None):  # noqa: ANN001, ANN202
        self.requests.append(request)
        if self._error is not None:
            raise self._error
        return _FakeResponse(self._body)


def _client(monkeypatch: pytest.MonkeyPatch, **overrides: object) -> OpenAiAudioClient:
    config = AudioConfig(api_key="test-key", **overrides)  # type: ignore[arg-type]
    return OpenAiAudioClient(config)


def _transcribe(
    monkeypatch: pytest.MonkeyPatch,
    fake: _FakeUrlopen,
    audio: bytes = WAV,
    content_type: str = "audio/wav",
    language: str | None = None,
    **overrides: object,
) -> TranscriptionResult:
    monkeypatch.setattr("urllib.request.urlopen", fake)
    return _client(monkeypatch, **overrides).transcribe(
        audio, content_type, language
    )


def _http_error(code: int, body: bytes = b"") -> urllib.error.HTTPError:
    return urllib.error.HTTPError(
        url="https://api.openai.com/v1/audio/transcriptions",
        code=code,
        msg="error",
        hdrs=None,
        fp=io.BytesIO(body),
    )


# --- Request shape -----------------------------------------------------------

def test_client_posts_multipart_with_the_contract_fields(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = _FakeUrlopen(b'{"text": "ola", "language": "pt", "duration": 1.5}')
    result = _transcribe(monkeypatch, fake, language="pt")

    assert result == TranscriptionResult(
        transcript="ola", language="pt", duration_seconds=1.5
    )
    assert len(fake.requests) == 1
    request = fake.requests[0]
    assert request.full_url == "https://api.openai.com/v1/audio/transcriptions"
    assert request.get_method() == "POST"
    assert request.get_header("Authorization") == "Bearer test-key"
    content_type = request.get_header("Content-type")
    assert content_type.startswith("multipart/form-data; boundary=")
    body = request.data
    assert b'Content-Disposition: form-data; name="file"; filename="audio.wav"' in body
    assert b"Content-Type: audio/wav" in body
    assert WAV in body
    assert b'Content-Disposition: form-data; name="model"' in body
    assert b"gpt-transcribe" in body
    assert b'Content-Disposition: form-data; name="response_format"' in body
    assert b'name="response_format"\r\n\r\njson\r\n' in body
    assert b'Content-Disposition: form-data; name="language"' in body
    assert b"\r\n\r\npt\r\n" in body


def test_client_omits_language_when_no_hint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = _FakeUrlopen(b'{"text": "hello", "language": "en"}')
    _transcribe(monkeypatch, fake)
    assert b'name="language"' not in fake.requests[0].data


def test_client_sends_custom_model_and_base_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = _FakeUrlopen(b'{"text": "hello", "language": "en"}')
    _transcribe(
        monkeypatch,
        fake,
        transcribe_model="gpt-4o-transcribe",
        base_url="http://localhost:8080",
    )
    request = fake.requests[0]
    assert request.full_url == "http://localhost:8080/v1/audio/transcriptions"
    assert b"gpt-4o-transcribe" in request.data


def test_client_uses_a_fixed_filename_from_the_content_type(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The uploaded name is never forwarded: the provider file part
    # always carries a fixed name built from the validated content
    # type, so a quote or CR/LF in an uploaded name cannot alter the
    # constructed Content-Disposition header. The extension is what
    # the provider uses to infer the format.
    expected = {
        "audio/webm": "audio.webm",
        "audio/mp4": "audio.mp4",
        "audio/mpeg": "audio.mp3",
        "audio/wav": "audio.wav",
        "audio/x-wav": "audio.wav",
    }
    for content_type, name in expected.items():
        fake = _FakeUrlopen(b'{"text": "hello", "language": "en"}')
        _transcribe(monkeypatch, fake, content_type=content_type)
        assert (
            f'Content-Disposition: form-data; name="file"; filename="{name}"'.encode()
            in fake.requests[0].data
        )


# --- Response shapes ---------------------------------------------------------

def test_parser_accepts_plain_json_languages_array() -> None:
    text, language, duration = parse_transcription(
        {"text": "bonjour", "languages": [{"code": "fr", "score": 0.9}]}, None
    )
    assert (text, language, duration) == ("bonjour", "fr", None)


def test_parser_prefers_detection_over_hint() -> None:
    _, language, _ = parse_transcription({"text": "x", "language": "pt"}, "en")
    assert language == "pt"


def test_parser_falls_back_to_hint_then_english() -> None:
    _, language, _ = parse_transcription({"text": "x"}, "pt")
    assert language == "pt"
    _, language, _ = parse_transcription({"text": "x"}, None)
    assert language == "en"


def test_parser_rejects_non_dict_and_missing_text() -> None:
    with pytest.raises(AudioProviderError):
        parse_transcription(["not", "a", "dict"], None)
    with pytest.raises(AudioProviderError):
        parse_transcription({"language": "en"}, None)
    with pytest.raises(AudioProviderError):
        parse_transcription({"text": 42}, None)


# --- Local validation --------------------------------------------------------

def test_client_rejects_unsupported_format_and_empty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = _FakeUrlopen()
    monkeypatch.setattr("urllib.request.urlopen", fake)
    client = _client(monkeypatch)
    with pytest.raises(AudioValidationError):
        client.transcribe(b"data", "audio/ogg", None)
    with pytest.raises(AudioValidationError):
        client.transcribe(b"", "audio/wav", None)
    assert fake.requests == []


def test_client_accepts_all_allowlisted_formats(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert ALLOWED_AUDIO_CONTENT_TYPES == {
        "audio/webm",
        "audio/mp4",
        "audio/mpeg",
        "audio/wav",
        "audio/x-wav",
    }
    for content_type in sorted(ALLOWED_AUDIO_CONTENT_TYPES):
        fake = _FakeUrlopen(b'{"text": "ok", "language": "en"}')
        result = _transcribe(monkeypatch, fake, content_type=content_type)
        assert result.transcript == "ok"


def test_client_with_small_byte_cap_rejects_larger_audio(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = _FakeUrlopen()
    monkeypatch.setattr("urllib.request.urlopen", fake)
    client = _client(monkeypatch, max_bytes=10)
    with pytest.raises(AudioValidationError):
        client.transcribe(b"x" * 11, "audio/wav", None)
    assert fake.requests == []


# --- Missing key -------------------------------------------------------------

def test_client_without_key_fails_at_construction() -> None:
    with pytest.raises(AudioNotConfiguredError):
        OpenAiAudioClient(AudioConfig(api_key=""))


# --- Provider failures -------------------------------------------------------

@pytest.mark.parametrize("code", [401, 403])
def test_provider_auth_failure_is_not_configured(
    monkeypatch: pytest.MonkeyPatch, code: int
) -> None:
    fake = _FakeUrlopen(error=_http_error(code))
    with pytest.raises(AudioNotConfiguredError):
        _transcribe(monkeypatch, fake)


def test_provider_400_is_a_validation_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = _FakeUrlopen(error=_http_error(400, b'{"error": {"message": "bad audio"}}'))
    with pytest.raises(AudioValidationError):
        _transcribe(monkeypatch, fake)


def test_provider_unknown_model_is_a_configuration_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    body = json.dumps(
        {"error": {"code": "model_not_found", "message": "no such model"}}
    ).encode()
    fake = _FakeUrlopen(error=_http_error(400, body))
    with pytest.raises(ConfigurationError) as excinfo:
        _transcribe(monkeypatch, fake)
    assert "CAREER_AGENT_AUDIO_TRANSCRIBE_MODEL" in str(excinfo.value)


@pytest.mark.parametrize("code", [500, 502, 503])
def test_provider_5xx_is_a_transient_failure(
    monkeypatch: pytest.MonkeyPatch, code: int
) -> None:
    fake = _FakeUrlopen(error=_http_error(code))
    with pytest.raises(AudioProviderError):
        _transcribe(monkeypatch, fake)


def test_network_error_timeout_and_unreadable_body_are_transient(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for error in (
        urllib.error.URLError("connection refused"),
        TimeoutError(),
    ):
        fake = _FakeUrlopen(error=error)
        with pytest.raises(AudioProviderError):
            _transcribe(monkeypatch, fake)
    fake = _FakeUrlopen(b"not json at all")
    with pytest.raises(AudioProviderError):
        _transcribe(monkeypatch, fake)
    fake = _FakeUrlopen(b'{"language": "en"}')
    with pytest.raises(AudioProviderError):
        _transcribe(monkeypatch, fake)
