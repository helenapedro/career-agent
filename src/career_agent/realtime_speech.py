"""Realtime API pieces for speech synthesis (see ``speech.py``).

Event construction, PCM-to-WAV wrapping, and provider error
mapping for the verbatim-reading session. Verified against the
OpenAI Realtime conversations guide and API reference, 2026-12-28:
``session.update`` with nested ``session.audio.output`` format and
voice, text input via ``conversation.item.create``, audio streamed
back as base64 ``response.output_audio.delta`` events, PCM16 at
24 kHz mono as the only PCM format, ``marin`` among the built-in
voices. Message content is never logged here.
"""

from __future__ import annotations

import io
import json
import logging
import wave
from urllib.parse import quote

from .audio_wire import (
    AudioNotConfiguredError, AudioProviderError, AudioValidationError,
)
from .config import ConfigurationError
from .realtime_ws import WebSocketHandshakeError

logger = logging.getLogger("career_agent.audio")

#: The setting whose value the provider rejected, for a
#: ``model_not_found`` error naming the right variable.
TTS_MODEL_ENV_VAR = "CAREER_AGENT_AUDIO_TTS_MODEL"
#: Realtime PCM output is 24 kHz mono 16-bit (the only PCM rate).
PCM_SAMPLE_RATE = 24000

_LANGUAGE_NAMES = {"en": "English", "pt": "Portuguese"}


def realtime_url(base_url: str, model: str) -> str:
    """The Realtime WebSocket URL for the configured base and model."""
    base = base_url.rstrip("/")
    if base.startswith("https://"):
        base = "wss://" + base[len("https://"):]
    elif base.startswith("http://"):
        base = "ws://" + base[len("http://"):]
    return f"{base}/v1/realtime?model={quote(model, safe='')}"


def verbatim_instructions(language: str) -> str:
    """Session instructions pinning the model to verbatim reading.

    The Realtime model is conversational by default; without this it
    would answer the reply text instead of reading it. The language
    is named explicitly so Portuguese text is read as Portuguese.
    """
    name = _LANGUAGE_NAMES.get(language, "English")
    return (
        "You are a text-to-speech engine. Speak the user's message "
        f"exactly as written, word for word, in {name}. Do not "
        "answer it, comment on it, translate it, summarize it, or "
        "add, remove, or change any word. Read numbers, dates, and "
        "names as they are written. Stop when the message ends."
    )


def session_update_event(language: str, voice: str) -> dict:
    """The session configuration for one verbatim reading."""
    return {
        "type": "session.update",
        "session": {
            "type": "realtime",
            "output_modalities": ["audio"],
            "instructions": verbatim_instructions(language),
            "audio": {
                "input": {"turn_detection": None},
                "output": {
                    "format": {"type": "audio/pcm", "rate": PCM_SAMPLE_RATE},
                    "voice": voice,
                },
            },
        },
    }


def text_item_event(text: str) -> dict:
    """The reply text as one user message for the model to read."""
    return {
        "type": "conversation.item.create",
        "item": {
            "type": "message",
            "role": "user",
            "content": [{"type": "input_text", "text": text}],
        },
    }


def response_create_event() -> dict:
    return {
        "type": "response.create",
        "response": {"output_modalities": ["audio"]},
    }


def pcm16_to_wav(pcm: bytes) -> bytes:
    """Wrap raw PCM16 mono samples in a WAV container."""
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(PCM_SAMPLE_RATE)
        wav.writeframes(pcm)
    return buffer.getvalue()


def raise_handshake_error(exc: WebSocketHandshakeError) -> None:
    """Map a rejected upgrade handshake onto the audio error types."""
    logger.warning("audio provider rejected the request status=%d", exc.status)
    if exc.status in (401, 403):
        raise AudioNotConfiguredError(
            "audio provider rejected the credentials"
        ) from exc
    if 400 <= exc.status < 500:
        if _error_code(exc.body) == "model_not_found":
            raise ConfigurationError(
                f"{TTS_MODEL_ENV_VAR} names a model the provider "
                "does not support"
            ) from exc
        raise AudioValidationError(
            f"audio provider rejected the audio (HTTP {exc.status})"
        ) from exc
    raise AudioProviderError(
        f"audio provider request failed (HTTP {exc.status})"
    ) from exc


def raise_event_error(event: dict) -> None:
    """Map a Realtime ``error`` event onto the audio error types."""
    error = event.get("error")
    code = error.get("code") if isinstance(error, dict) else None
    param = error.get("param") if isinstance(error, dict) else None
    logger.warning("audio provider error event code=%s", code)
    if code == "model_not_found" or param == "model":
        raise ConfigurationError(
            f"{TTS_MODEL_ENV_VAR} names a model the provider "
            "does not support"
        )
    if code in ("invalid_api_key", "authentication_error"):
        raise AudioNotConfiguredError(
            "audio provider rejected the credentials"
        )
    if param and "voice" in str(param):
        raise AudioValidationError("audio provider rejected the voice")
    raise AudioProviderError("audio provider returned an error")


def _error_code(body: bytes) -> str | None:
    try:
        parsed = json.loads(body.decode("utf-8"))
    except (ValueError, UnicodeDecodeError):
        return None
    error = parsed.get("error") if isinstance(parsed, dict) else None
    code = error.get("code") if isinstance(error, dict) else None
    return code if isinstance(code, str) else None
