"""Speech synthesis settings, env-driven.

The provider connection (base URL, key, timeout) reuses the LLM
settings' variables, so the key stays in one place; the model and
the caps are audio-only. The key is passed through unvalidated,
like the LLM key: a missing key is not a configuration error.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from .config import (
    AUDIO_MAX_BYTES_MIN, AUDIO_MAX_SECONDS_MIN, DEFAULT_AUDIO_MAX_BYTES,
    DEFAULT_AUDIO_MAX_SECONDS, DEFAULT_AUDIO_TRANSCRIBE_MODEL,
    DEFAULT_AUDIO_TTS_MODEL, DEFAULT_AUDIO_TTS_VOICE, DEFAULT_LLM_BASE_URL,
    DEFAULT_LLM_TIMEOUT_SECONDS, TIMEOUT_SECONDS_MIN_EXCLUSIVE, env_base_url,
    env_float, env_int, env_non_blank_string,
)


@dataclass(frozen=True)
class AudioConfig:
    transcribe_model: str = DEFAULT_AUDIO_TRANSCRIBE_MODEL
    tts_model: str = DEFAULT_AUDIO_TTS_MODEL
    tts_voice: str = DEFAULT_AUDIO_TTS_VOICE
    max_seconds: int = DEFAULT_AUDIO_MAX_SECONDS
    max_bytes: int = DEFAULT_AUDIO_MAX_BYTES
    base_url: str = DEFAULT_LLM_BASE_URL
    api_key: str = ""
    timeout_seconds: float = DEFAULT_LLM_TIMEOUT_SECONDS

    @classmethod
    def from_env(cls) -> "AudioConfig":
        return cls(
            transcribe_model=env_non_blank_string(
                "CAREER_AGENT_AUDIO_TRANSCRIBE_MODEL",
                DEFAULT_AUDIO_TRANSCRIBE_MODEL,
            ),
            tts_model=env_non_blank_string(
                "CAREER_AGENT_AUDIO_TTS_MODEL",
                DEFAULT_AUDIO_TTS_MODEL,
            ),
            tts_voice=env_non_blank_string(
                "CAREER_AGENT_AUDIO_TTS_VOICE",
                DEFAULT_AUDIO_TTS_VOICE,
            ),
            max_seconds=env_int(
                "CAREER_AGENT_AUDIO_MAX_SECONDS",
                DEFAULT_AUDIO_MAX_SECONDS,
                minimum=AUDIO_MAX_SECONDS_MIN,
            ),
            max_bytes=env_int(
                "CAREER_AGENT_AUDIO_MAX_BYTES",
                DEFAULT_AUDIO_MAX_BYTES,
                minimum=AUDIO_MAX_BYTES_MIN,
            ),
            base_url=env_base_url(
                "CAREER_AGENT_LLM_BASE_URL", DEFAULT_LLM_BASE_URL
            ),
            api_key=os.environ.get("OPENAI_API_KEY", ""),
            timeout_seconds=env_float(
                "CAREER_AGENT_LLM_TIMEOUT_SECONDS",
                DEFAULT_LLM_TIMEOUT_SECONDS,
                minimum=TIMEOUT_SECONDS_MIN_EXCLUSIVE,
                exclusive_minimum=True,
            ),
        )
