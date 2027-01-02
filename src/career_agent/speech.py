"""Speech synthesis for the Career Profile Agent.

One job: turn a reply text into spoken audio. Since the
``gpt-4o-mini-tts`` shutdown (2027-01-06) the provider path is the
OpenAI Realtime API with ``gpt-realtime-2.1-mini``: a short-lived
WebSocket session, verbatim-reading instructions, the reply text as
one user message, and the streamed PCM16 audio wrapped as WAV. The
internal contract is unchanged apart from the audio format: the
endpoint returns WAV bytes instead of MP3, because the Realtime API
offers only PCM and G.711 output (verified 2026-12-28, see
``realtime_speech.py``).

Text and provider transcript are message content and are never
logged; logs carry metadata only. Error mapping is unchanged from
the speech-API slice. The 4000 character
cap is unchanged; one Realtime response reads the text.
"""

from __future__ import annotations

import base64
import json
import logging
import time
from typing import Callable, Protocol

from .audio_config import AudioConfig
from .audio_wire import (
    AudioNotConfiguredError, AudioProviderError, AudioValidationError,
)
from .helpers.language import SUPPORTED_LANGUAGES, normalize_language
from .realtime_speech import (
    TTS_MODEL_ENV_VAR, pcm16_to_wav, raise_event_error,
    raise_handshake_error, realtime_url, response_create_event,
    session_update_event, text_item_event,
)
from .realtime_ws import (
    WebSocketConnection, WebSocketError, WebSocketHandshakeError,
    connect_websocket,
)

logger = logging.getLogger("career_agent.audio")

#: Longest text the synthesize endpoint accepts, as before.
MAX_SYNTHESIZE_TEXT_CHARS = 4000

#: Opens one provider WebSocket. Injectable for tests.
Connector = Callable[..., WebSocketConnection]



class AudioSynthesizer(Protocol):
    """Synthesizes reply text into spoken audio. Implementations raise
    ``AudioValidationError`` for unusable text, voice, or language,
    ``AudioNotConfiguredError`` when no key is configured, and
    ``AudioProviderError`` for transient provider failures. A null
    voice means the configured default voice."""
    def synthesize(
        self, text: str, language: str, voice: str | None
    ) -> bytes: ...


class OpenAiSpeechClient:
    """Synthesizes speech with the OpenAI Realtime API."""
    def __init__(
        self, config: AudioConfig, connector: Connector = connect_websocket
    ) -> None:
        if not config.api_key:
            raise AudioNotConfiguredError(
                "audio provider is not configured: OPENAI_API_KEY is missing"
            )
        self._config = config
        self._connector = connector
    def synthesize(
        self, text: str, language: str, voice: str | None
    ) -> bytes:
        cleaned = text.strip()
        if not cleaned:
            raise AudioValidationError("text is empty")
        if len(cleaned) > MAX_SYNTHESIZE_TEXT_CHARS:
            raise AudioValidationError(
                f"text is over the {MAX_SYNTHESIZE_TEXT_CHARS} character cap"
            )
        normalized = normalize_language(language)
        if normalized not in SUPPORTED_LANGUAGES:
            raise AudioValidationError(
                f"unsupported language: {language or 'unknown'}"
            )
        if voice is None:
            voice = self._config.tts_voice
        elif not voice.strip():
            raise AudioValidationError("voice is blank")
        else:
            voice = voice.strip()
        pcm = self._read_aloud(cleaned, normalized, voice)
        if not pcm:
            raise AudioProviderError("audio provider returned empty audio")
        logger.info(
            "synthesis outcome=success text_chars=%d language=%s",
            len(cleaned), normalized,
        )
        return pcm16_to_wav(pcm)
    def _read_aloud(self, text: str, language: str, voice: str) -> bytes:
        deadline = time.monotonic() + self._config.timeout_seconds
        try:
            connection = self._connector(
                realtime_url(self._config.base_url, self._config.tts_model),
                headers={"Authorization": f"Bearer {self._config.api_key}"},
                timeout_seconds=self._config.timeout_seconds,
            )
        except WebSocketHandshakeError as exc:
            raise_handshake_error(exc)
            raise AssertionError("unreachable") from exc
        except TimeoutError as exc:
            raise AudioProviderError("audio provider request timed out") from exc
        except WebSocketError as exc:
            raise AudioProviderError(
                "audio provider request failed (WebSocketError)"
            ) from exc
        with connection:
            try:
                self._await_event(connection, deadline, "session.created")
                connection.send_text(
                    json.dumps(session_update_event(language, voice))
                )
                self._await_event(connection, deadline, "session.updated")
                connection.send_text(json.dumps(text_item_event(text)))
                connection.send_text(json.dumps(response_create_event()))
                return self._collect_audio(connection, deadline)
            except TimeoutError as exc:
                raise AudioProviderError(
                    "audio provider request timed out"
                ) from exc
            except WebSocketError as exc:
                raise AudioProviderError(
                    "audio provider request failed (WebSocketError)"
                ) from exc
    def _next_event(self, connection: WebSocketConnection, deadline: float) -> dict:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("synthesis deadline exceeded")
        connection.set_timeout(remaining)
        try:
            event = json.loads(connection.recv_text())
        except ValueError as exc:
            raise AudioProviderError(
                "audio provider returned an unreadable response"
            ) from exc
        if not isinstance(event, dict):
            raise AudioProviderError(
                "audio provider returned an unreadable response"
            )
        if event.get("type") == "error":
            raise_event_error(event)
        return event
    def _await_event(
        self, connection: WebSocketConnection, deadline: float, wanted: str
    ) -> None:
        while self._next_event(connection, deadline).get("type") != wanted:
            pass
    def _collect_audio(
        self, connection: WebSocketConnection, deadline: float
    ) -> bytes:
        chunks: list[bytes] = []
        while True:
            event = self._next_event(connection, deadline)
            kind = event.get("type")
            if kind == "response.output_audio.delta":
                delta = event.get("delta")
                if isinstance(delta, str) and delta:
                    try:
                        chunks.append(base64.b64decode(delta, validate=True))
                    except ValueError as exc:
                        raise AudioProviderError(
                            "audio provider returned unreadable audio"
                        ) from exc
            elif kind == "response.done":
                response = event.get("response")
                status = response.get("status") if isinstance(response, dict) else None
                if status != "completed":
                    raise AudioProviderError(
                        "audio provider response did not complete"
                    )
                return b"".join(chunks)


class LazyAudioSynthesizer:
    """Builds the real synthesizer on first use, like the transcriber:
    the app must start (and fail closed per request) without provider
    config; only the first synthesis reads the settings."""
    def __init__(self) -> None:
        self._inner: OpenAiSpeechClient | None = None
    def synthesize(
        self, text: str, language: str, voice: str | None
    ) -> bytes:
        if self._inner is None:
            self._inner = OpenAiSpeechClient(AudioConfig.from_env())
        return self._inner.synthesize(text, language, voice)
