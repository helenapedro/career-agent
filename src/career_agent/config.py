"""Validated runtime configuration for the Career Profile Agent.

Centralizes environment parsing and validation for the runtime
settings: the LLM provider settings, the retry policy, and the server
host and port. Every error names its variable and the expected format
or range. Error messages never include secret values; secret-valued
variables are never parsed here at all (the internal credential is
checked per request by the API, and the OpenAI key is passed through
unvalidated by ``LlmConfig.from_env``).

Two behaviors are intentional and preserved:

- LLM settings are validated only when the extractor is built, lazily
  on first use (see ``LlmFactExtractor.from_env``). A missing OpenAI
  key is not a configuration error: the provider client raises
  ``ExtractionError`` when constructed, and the flow turns that into a
  recoverable turn failure. The service must still start and serve
  without OpenAI configuration.
- The internal credential is never read here and never validated at
  startup: the API checks it per request and fails closed.

Parse errors raise ``ConfigurationError`` below. It subclasses
``ValueError`` so existing callers that catch ``ValueError`` keep
working; the API maps it to a non-retryable 500
``CONFIGURATION_ERROR`` instead of a retryable internal error, so a
permanent typo in a setting is never retried.

Server settings are the exception: ``server_settings()`` is called by
``composition.run()`` before uvicorn starts, so a bad port fails fast
at startup with a clear message. The host is passed through
unvalidated: no rule in this change constrains it.
"""

from __future__ import annotations

import math
import os
import urllib.parse
from dataclasses import dataclass


class ConfigurationError(ValueError):
    """A runtime setting is malformed or out of range.

    Raised by the parsing helpers in this module with a message naming
    the variable and the expected format or range. Never carries a
    secret value: secret-valued variables are never parsed here.
    """

# Defaults (also the defaults of the LlmConfig / RetryPolicy dataclasses).
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8081
DEFAULT_LLM_PROVIDER = "openai"
DEFAULT_LLM_MODEL = "gpt-4o-mini"
DEFAULT_LLM_BASE_URL = "https://api.openai.com"
DEFAULT_LLM_TIMEOUT_SECONDS = 45.0
DEFAULT_LLM_TEMPERATURE = 0.0
DEFAULT_LLM_MAX_ATTEMPTS = 3
# None sends no reasoning setting, as gpt-4o-mini requires.
DEFAULT_LLM_REASONING_EFFORT = None
DEFAULT_AUDIO_TRANSCRIBE_MODEL = "gpt-transcribe"
DEFAULT_AUDIO_TTS_MODEL = "gpt-realtime-2.1-mini"
DEFAULT_AUDIO_TTS_VOICE = "marin"
DEFAULT_AUDIO_MAX_SECONDS = 120
DEFAULT_AUDIO_MAX_BYTES = 10485760

# Valid ranges.
PORT_MIN = 1
PORT_MAX = 65535
# A timeout must be strictly greater than zero: a zero or negative
# timeout can never complete a provider call.
TIMEOUT_SECONDS_MIN_EXCLUSIVE = 0
# The OpenAI range for the temperature parameter.
TEMPERATURE_MIN = 0
TEMPERATURE_MAX = 2
# The values gpt-6-luna supports (OpenAI model page, 2026-12-28).
REASONING_EFFORTS = ("none", "low", "medium", "high", "xhigh", "max")
MAX_ATTEMPTS_MIN = 1
AUDIO_MAX_SECONDS_MIN = 1
AUDIO_MAX_BYTES_MIN = 1


def _describe_range(kind, *, minimum, maximum, exclusive_minimum) -> str:
    """Human-readable expectation, e.g. 'an integer in [1, 65535]'."""
    if minimum is not None and maximum is not None:
        return f"{kind} in [{minimum}, {maximum}]"
    if minimum is not None and exclusive_minimum:
        return f"{kind} greater than {minimum}"
    if minimum is not None:
        return f"{kind} at least {minimum}"
    if maximum is not None:
        return f"{kind} at most {maximum}"
    return kind


def _parse_int(name, raw, *, minimum=None, maximum=None) -> int:
    expectation = _describe_range(
        "an integer", minimum=minimum, maximum=maximum, exclusive_minimum=False
    )
    try:
        value = int(raw)
    except ValueError:
        raise ConfigurationError(f"{name} must be {expectation}, got {raw!r}") from None
    if (minimum is not None and value < minimum) or (
        maximum is not None and value > maximum
    ):
        raise ConfigurationError(f"{name} must be {expectation}, got {value}") from None
    return value


def _parse_float(name, raw, *, minimum=None, maximum=None, exclusive_minimum=False) -> float:
    expectation = _describe_range(
        "a number", minimum=minimum, maximum=maximum, exclusive_minimum=exclusive_minimum
    )
    try:
        value = float(raw)
    except ValueError:
        raise ConfigurationError(f"{name} must be {expectation}, got {raw!r}") from None
    if not math.isfinite(value):
        raise ConfigurationError(f"{name} must be {expectation}, got {raw!r}") from None
    below_min = value <= minimum if exclusive_minimum else value < minimum
    if (minimum is not None and below_min) or (
        maximum is not None and value > maximum
    ):
        raise ConfigurationError(f"{name} must be {expectation}, got {value}") from None
    return value


def _parse_non_blank_string(name, raw) -> str:
    value = raw.strip()
    if not value:
        raise ConfigurationError(f"{name} must be a non-blank string")
    return value


def _parse_base_url(name, raw) -> str:
    value = _parse_non_blank_string(name, raw)
    parsed = urllib.parse.urlparse(value)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ConfigurationError(
            f"{name} must be a valid http(s) URL with a host, got {value!r}"
        )
    return value


def env_int(name, default, *, minimum=None, maximum=None) -> int:
    """An integer setting from the environment, or the default when unset."""
    raw = os.environ.get(name)
    if raw is None:
        return default
    return _parse_int(name, raw, minimum=minimum, maximum=maximum)


def env_float(name, default, *, minimum=None, maximum=None, exclusive_minimum=False) -> float:
    """A numeric setting from the environment, or the default when unset."""
    raw = os.environ.get(name)
    if raw is None:
        return default
    return _parse_float(
        name, raw, minimum=minimum, maximum=maximum, exclusive_minimum=exclusive_minimum
    )


def env_non_blank_string(name, default) -> str:
    """A non-blank string setting, stripped, or the default when unset."""
    raw = os.environ.get(name)
    if raw is None:
        return default
    return _parse_non_blank_string(name, raw)


def env_choice(name, default, choices):
    """One of ``choices`` (case-insensitive), or the default when unset."""
    raw = os.environ.get(name)
    if raw is None:
        return default
    value = raw.strip().lower()
    if value not in choices:
        raise ConfigurationError(
            f"{name} must be one of {', '.join(choices)}, got {raw!r}"
        )
    return value


def env_base_url(name, default) -> str:
    """An http(s) base URL with a host, or the default when unset."""
    raw = os.environ.get(name)
    if raw is None:
        return default
    return _parse_base_url(name, raw)


@dataclass(frozen=True)
class ServerSettings:
    """The listener settings, validated at startup by composition.run()."""

    host: str = DEFAULT_HOST
    port: int = DEFAULT_PORT


def server_settings() -> ServerSettings:
    """Reads and validates the server settings from the environment."""
    return ServerSettings(
        host=os.environ.get("CAREER_AGENT_HOST", DEFAULT_HOST),
        port=env_int("CAREER_AGENT_PORT", DEFAULT_PORT, minimum=PORT_MIN, maximum=PORT_MAX),
    )
