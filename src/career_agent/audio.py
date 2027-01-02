"""Audio transcription for the Career Profile Agent.

One job: turn a spoken turn into text. The client posts the clip to
the provider's transcriptions endpoint and returns the transcript
plus the language the transcription used. It never stores audio, and
it never logs audio bytes or transcripts: logs carry correlation ids
and metadata only, the same rule as the turn endpoint. The wire
format (multipart encoding, response parsing, provider error
mapping) lives in ``audio_wire.py``; the settings live in
``audio_config.py``.

Error mapping: a malformed audio setting is ``ConfigurationError``
(non-retryable 500, as with the LLM settings). A missing key, or
credentials the provider rejects (401/403), is a non-retryable
``AUDIO_NOT_CONFIGURED``. Audio the provider rejects (4xx) is a 400,
except a ``model_not_found`` error, which is a configuration error
naming the model variable. Network errors, timeouts, 5xx, and
unreadable provider responses are transient (retryable
``AUDIO_PROVIDER_FAILED``).

Duration is not enforced here: the true duration of an encoded clip
is only known by decoding it, which this service does not do. The
byte cap and the format allowlist are enforced before the provider
call; the 120 second cap is enforced by the browser stopping the
recording there and by the provider's own limits.
"""

from __future__ import annotations

import json
import logging
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Protocol

from .audio_config import AudioConfig
from .audio_wire import (
    AudioNotConfiguredError, AudioProviderError, AudioValidationError,
    audio_filename, parse_transcription, raise_provider_error,
    transcription_body, transcription_request,
)
from .helpers.language import normalize_language

logger = logging.getLogger("career_agent.audio")

#: Audio formats the endpoint accepts: the formats the transcription
#: API accepts and what browsers record. Anything else is a 400.
ALLOWED_AUDIO_CONTENT_TYPES: frozenset[str] = frozenset(
    {"audio/webm", "audio/mp4", "audio/mpeg", "audio/wav", "audio/x-wav"}
)
_CONTENT_TYPE_EXTENSIONS: dict[str, str] = {
    "audio/webm": "webm",
    "audio/mp4": "mp4",
    "audio/mpeg": "mp3",
    "audio/wav": "wav",
    "audio/x-wav": "wav",
}
_TRANSCRIBE_RESPONSE_FORMAT = "json"


@dataclass(frozen=True)
class TranscriptionResult:
    """One transcription: the text, the language it was transcribed in,
    and the audio duration in seconds when the provider reports it."""

    transcript: str
    language: str
    duration_seconds: float | None = None


class AudioTranscriber(Protocol):
    """Transcribes one audio clip. Implementations raise
    ``AudioValidationError`` for unusable audio,
    ``AudioNotConfiguredError`` when no key is configured, and
    ``AudioProviderError`` for transient provider failures. The
    uploaded filename is never passed here: the provider file part
    always carries a fixed name built from the validated content
    type (see ``audio_wire.audio_filename``)."""

    def transcribe(
        self,
        audio: bytes,
        content_type: str,
        language: str | None,
    ) -> TranscriptionResult: ...


class OpenAiAudioClient:
    """Transcribes audio with the OpenAI transcriptions API."""

    def __init__(self, config: AudioConfig) -> None:
        if not config.api_key:
            raise AudioNotConfiguredError(
                "audio provider is not configured: OPENAI_API_KEY is missing"
            )
        self._config = config

    def transcribe(
        self,
        audio: bytes,
        content_type: str,
        language: str | None,
    ) -> TranscriptionResult:
        if content_type not in ALLOWED_AUDIO_CONTENT_TYPES:
            raise AudioValidationError(
                f"unsupported audio format: {content_type or 'unknown'}"
            )
        if not audio:
            raise AudioValidationError("audio is empty")
        if len(audio) > self._config.max_bytes:
            raise AudioValidationError(
                f"audio is over the {self._config.max_bytes} byte cap"
            )
        hint = normalize_language(language)
        fields: dict[str, str] = {
            "model": self._config.transcribe_model,
            "response_format": _TRANSCRIBE_RESPONSE_FORMAT,
        }
        if hint is not None:
            fields["language"] = hint
        body, boundary = transcription_body(
            fields=fields,
            filename=audio_filename(_CONTENT_TYPE_EXTENSIONS[content_type]),
            content_type=content_type,
            data=audio,
        )
        request = transcription_request(
            base_url=self._config.base_url,
            api_key=self._config.api_key,
            body=body,
            boundary=boundary,
            timeout_seconds=self._config.timeout_seconds,
        )
        try:
            with urllib.request.urlopen(
                request, timeout=self._config.timeout_seconds
            ) as response:
                raw = response.read()
            parsed = json.loads(raw.decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raise_provider_error(exc)
        except (urllib.error.URLError, TimeoutError) as exc:
            raise AudioProviderError(
                f"audio provider request failed ({type(exc).__name__})"
            ) from exc
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise AudioProviderError(
                "audio provider returned an unreadable response"
            ) from exc
        text, language_used, duration = parse_transcription(parsed, hint)
        logger.info(
            "transcription outcome=success audio_bytes=%d audio_seconds=%s language=%s",
            len(audio),
            duration,
            language_used,
        )
        return TranscriptionResult(
            transcript=text, language=language_used, duration_seconds=duration
        )


class LazyAudioTranscriber:
    """Builds the real audio transcriber on first use (needs provider config).

    Construction stays lazy on purpose, like the LLM extractors: the
    production app must still start (and fail closed per request) when
    the provider config is missing. Only the first transcription pays
    for reading the settings.
    """

    def __init__(self) -> None:
        self._inner: OpenAiAudioClient | None = None

    def transcribe(
        self,
        audio: bytes,
        content_type: str,
        language: str | None,
    ) -> TranscriptionResult:
        if self._inner is None:
            self._inner = OpenAiAudioClient(AudioConfig.from_env())
        return self._inner.transcribe(audio, content_type, language)
