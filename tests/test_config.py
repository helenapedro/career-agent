"""Tests for validated runtime configuration (config.py).

Every rule is pinned through the real call sites
(``LlmConfig.from_env``, ``RetryPolicy.from_env``,
``config.server_settings``) so the tests prove what a deployment
actually gets, not just the helpers. The two preserved behaviors are
pinned too: a missing OpenAI key is allowed at config time and the
production app still starts and serves without it.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from career_agent import config
from career_agent.audio_config import AudioConfig
from career_agent.composition import create_production_app, run
from career_agent.llm_extractor import LlmConfig, RetryPolicy

_RUNTIME_ENV_VARS = (
    "CAREER_AGENT_INTERNAL_CREDENTIAL",
    "CAREER_AGENT_LLM_PROVIDER",
    "CAREER_AGENT_LLM_MODEL",
    "CAREER_AGENT_LLM_BASE_URL",
    "CAREER_AGENT_LLM_TIMEOUT_SECONDS",
    "CAREER_AGENT_LLM_TEMPERATURE",
    "CAREER_AGENT_LLM_REASONING_EFFORT",
    "CAREER_AGENT_LLM_MAX_ATTEMPTS",
    "CAREER_AGENT_AUDIO_TRANSCRIBE_MODEL",
    "CAREER_AGENT_AUDIO_TTS_MODEL",
    "CAREER_AGENT_AUDIO_TTS_VOICE",
    "CAREER_AGENT_AUDIO_MAX_SECONDS",
    "CAREER_AGENT_AUDIO_MAX_BYTES",
    "CAREER_AGENT_HOST",
    "CAREER_AGENT_PORT",
    "OPENAI_API_KEY",
)


@pytest.fixture(autouse=True)
def _clean_runtime_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in _RUNTIME_ENV_VARS:
        monkeypatch.delenv(name, raising=False)


def _load(name: str) -> object:
    """The call site that reads the named setting."""
    if name == "CAREER_AGENT_PORT":
        return config.server_settings()
    if name == "CAREER_AGENT_LLM_MAX_ATTEMPTS":
        return RetryPolicy.from_env()
    if name.startswith("CAREER_AGENT_AUDIO_"):
        return AudioConfig.from_env()
    return LlmConfig.from_env()


def test_llm_defaults_when_env_is_unset() -> None:
    settings = LlmConfig.from_env()
    assert settings.provider == "openai"
    assert settings.model == "gpt-4o-mini"
    assert settings.api_key == ""
    assert settings.base_url == "https://api.openai.com"
    assert settings.timeout_seconds == 45.0
    assert settings.temperature == 0.0
    assert settings.reasoning_effort is None
    assert RetryPolicy.from_env().max_attempts == 3


def test_llm_valid_values_are_accepted(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CAREER_AGENT_LLM_PROVIDER", "openai")
    monkeypatch.setenv("CAREER_AGENT_LLM_MODEL", "gpt-4o")
    monkeypatch.setenv("CAREER_AGENT_LLM_BASE_URL", "http://localhost:8080")
    monkeypatch.setenv("CAREER_AGENT_LLM_TIMEOUT_SECONDS", "0.5")
    monkeypatch.setenv("CAREER_AGENT_LLM_TEMPERATURE", "2")
    monkeypatch.setenv("CAREER_AGENT_LLM_MAX_ATTEMPTS", "1")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")

    settings = LlmConfig.from_env()
    assert settings.provider == "openai"
    assert settings.model == "gpt-4o"
    assert settings.base_url == "http://localhost:8080"
    assert settings.timeout_seconds == 0.5
    assert settings.temperature == 2.0
    assert settings.api_key == "test-key"
    assert RetryPolicy.from_env().max_attempts == 1


def test_server_settings_defaults_when_env_is_unset() -> None:
    settings = config.server_settings()
    assert settings.host == "127.0.0.1"
    assert settings.port == 8081


@pytest.mark.parametrize("port", ["1", "65535"])
def test_server_settings_accepts_port_boundaries(
    monkeypatch: pytest.MonkeyPatch,
    port: str,
) -> None:
    monkeypatch.setenv("CAREER_AGENT_PORT", port)
    assert config.server_settings().port == int(port)


@pytest.mark.parametrize(
    ("name", "value", "message"),
    [
        ("CAREER_AGENT_PORT", "abc", "CAREER_AGENT_PORT must be an integer in [1, 65535], got 'abc'"),
        ("CAREER_AGENT_PORT", "0", "CAREER_AGENT_PORT must be an integer in [1, 65535], got 0"),
        ("CAREER_AGENT_PORT", "99999", "CAREER_AGENT_PORT must be an integer in [1, 65535], got 99999"),
        ("CAREER_AGENT_PORT", "8081.5", "CAREER_AGENT_PORT must be an integer in [1, 65535], got '8081.5'"),
        ("CAREER_AGENT_LLM_TIMEOUT_SECONDS", "abc", "CAREER_AGENT_LLM_TIMEOUT_SECONDS must be a number greater than 0, got 'abc'"),
        ("CAREER_AGENT_LLM_TIMEOUT_SECONDS", "0", "CAREER_AGENT_LLM_TIMEOUT_SECONDS must be a number greater than 0, got 0.0"),
        ("CAREER_AGENT_LLM_TIMEOUT_SECONDS", "-5", "CAREER_AGENT_LLM_TIMEOUT_SECONDS must be a number greater than 0, got -5.0"),
        ("CAREER_AGENT_LLM_TIMEOUT_SECONDS", "nan", "CAREER_AGENT_LLM_TIMEOUT_SECONDS must be a number greater than 0, got 'nan'"),
        ("CAREER_AGENT_LLM_TEMPERATURE", "abc", "CAREER_AGENT_LLM_TEMPERATURE must be a number in [0, 2], got 'abc'"),
        ("CAREER_AGENT_LLM_TEMPERATURE", "3", "CAREER_AGENT_LLM_TEMPERATURE must be a number in [0, 2], got 3.0"),
        ("CAREER_AGENT_LLM_TEMPERATURE", "-0.5", "CAREER_AGENT_LLM_TEMPERATURE must be a number in [0, 2], got -0.5"),
        ("CAREER_AGENT_LLM_REASONING_EFFORT", "", "CAREER_AGENT_LLM_REASONING_EFFORT must be one of none, low, medium, high, xhigh, max, got ''"),
        ("CAREER_AGENT_LLM_REASONING_EFFORT", "lowish", "CAREER_AGENT_LLM_REASONING_EFFORT must be one of none, low, medium, high, xhigh, max, got 'lowish'"),
        ("CAREER_AGENT_LLM_MAX_ATTEMPTS", "abc", "CAREER_AGENT_LLM_MAX_ATTEMPTS must be an integer at least 1, got 'abc'"),
        ("CAREER_AGENT_LLM_MAX_ATTEMPTS", "0", "CAREER_AGENT_LLM_MAX_ATTEMPTS must be an integer at least 1, got 0"),
        ("CAREER_AGENT_LLM_MAX_ATTEMPTS", "-2", "CAREER_AGENT_LLM_MAX_ATTEMPTS must be an integer at least 1, got -2"),
        ("CAREER_AGENT_LLM_PROVIDER", "", "CAREER_AGENT_LLM_PROVIDER must be a non-blank string"),
        ("CAREER_AGENT_LLM_PROVIDER", "   ", "CAREER_AGENT_LLM_PROVIDER must be a non-blank string"),
        ("CAREER_AGENT_LLM_MODEL", "", "CAREER_AGENT_LLM_MODEL must be a non-blank string"),
        ("CAREER_AGENT_LLM_BASE_URL", "", "CAREER_AGENT_LLM_BASE_URL must be a non-blank string"),
        ("CAREER_AGENT_LLM_BASE_URL", "api.openai.com", "CAREER_AGENT_LLM_BASE_URL must be a valid http(s) URL with a host, got 'api.openai.com'"),
        ("CAREER_AGENT_LLM_BASE_URL", "https://", "CAREER_AGENT_LLM_BASE_URL must be a valid http(s) URL with a host, got 'https://'"),
        ("CAREER_AGENT_LLM_BASE_URL", "ftp://example.com", "CAREER_AGENT_LLM_BASE_URL must be a valid http(s) URL with a host, got 'ftp://example.com'"),
        ("CAREER_AGENT_AUDIO_TRANSCRIBE_MODEL", "", "CAREER_AGENT_AUDIO_TRANSCRIBE_MODEL must be a non-blank string"),
        ("CAREER_AGENT_AUDIO_TRANSCRIBE_MODEL", "   ", "CAREER_AGENT_AUDIO_TRANSCRIBE_MODEL must be a non-blank string"),
        ("CAREER_AGENT_AUDIO_TTS_MODEL", "", "CAREER_AGENT_AUDIO_TTS_MODEL must be a non-blank string"),
        ("CAREER_AGENT_AUDIO_TTS_MODEL", "   ", "CAREER_AGENT_AUDIO_TTS_MODEL must be a non-blank string"),
        ("CAREER_AGENT_AUDIO_TTS_VOICE", "", "CAREER_AGENT_AUDIO_TTS_VOICE must be a non-blank string"),
        ("CAREER_AGENT_AUDIO_TTS_VOICE", "   ", "CAREER_AGENT_AUDIO_TTS_VOICE must be a non-blank string"),
        ("CAREER_AGENT_AUDIO_MAX_SECONDS", "abc", "CAREER_AGENT_AUDIO_MAX_SECONDS must be an integer at least 1, got 'abc'"),
        ("CAREER_AGENT_AUDIO_MAX_SECONDS", "0", "CAREER_AGENT_AUDIO_MAX_SECONDS must be an integer at least 1, got 0"),
        ("CAREER_AGENT_AUDIO_MAX_SECONDS", "-5", "CAREER_AGENT_AUDIO_MAX_SECONDS must be an integer at least 1, got -5"),
        ("CAREER_AGENT_AUDIO_MAX_BYTES", "abc", "CAREER_AGENT_AUDIO_MAX_BYTES must be an integer at least 1, got 'abc'"),
        ("CAREER_AGENT_AUDIO_MAX_BYTES", "0", "CAREER_AGENT_AUDIO_MAX_BYTES must be an integer at least 1, got 0"),
        ("CAREER_AGENT_AUDIO_MAX_BYTES", "-100", "CAREER_AGENT_AUDIO_MAX_BYTES must be an integer at least 1, got -100"),
    ],
)
def test_malformed_runtime_setting_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    value: str,
    message: str,
) -> None:
    monkeypatch.setenv(name, value)
    with pytest.raises(ValueError) as excinfo:
        _load(name)
    assert str(excinfo.value) == message


def test_missing_openai_key_is_allowed_at_config_time() -> None:
    assert LlmConfig.from_env().api_key == ""


def test_audio_defaults_when_env_is_unset() -> None:
    settings = AudioConfig.from_env()
    assert settings.transcribe_model == "gpt-transcribe"
    assert settings.tts_model == "gpt-realtime-2.1-mini"
    assert settings.tts_voice == "marin"
    assert settings.max_seconds == 120
    assert settings.max_bytes == 10485760
    assert settings.base_url == "https://api.openai.com"
    assert settings.api_key == ""
    assert settings.timeout_seconds == 45.0


def test_audio_valid_values_are_accepted(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CAREER_AGENT_AUDIO_TRANSCRIBE_MODEL", "gpt-4o-transcribe")
    monkeypatch.setenv("CAREER_AGENT_AUDIO_TTS_MODEL", "tts-1")
    monkeypatch.setenv("CAREER_AGENT_AUDIO_TTS_VOICE", "cedar")
    monkeypatch.setenv("CAREER_AGENT_AUDIO_MAX_SECONDS", "60")
    monkeypatch.setenv("CAREER_AGENT_AUDIO_MAX_BYTES", "1024")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")

    settings = AudioConfig.from_env()
    assert settings.transcribe_model == "gpt-4o-transcribe"
    assert settings.tts_model == "tts-1"
    assert settings.tts_voice == "cedar"
    assert settings.max_seconds == 60
    assert settings.max_bytes == 1024
    assert settings.api_key == "test-key"


def test_audio_config_reuses_llm_connection_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The audio client shares the LLM base URL, key, and timeout, so
    # the connection is configured in one place.
    monkeypatch.setenv("CAREER_AGENT_LLM_BASE_URL", "http://localhost:8080")
    monkeypatch.setenv("CAREER_AGENT_LLM_TIMEOUT_SECONDS", "0.5")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")

    settings = AudioConfig.from_env()
    assert settings.base_url == "http://localhost:8080"
    assert settings.timeout_seconds == 0.5
    assert settings.api_key == "test-key"


def test_configuration_error_is_a_value_error() -> None:
    # Parse errors are ConfigurationError, a ValueError subclass, so
    # existing callers that catch ValueError (including the startup
    # fail-fast in composition.run) keep working.
    assert issubclass(config.ConfigurationError, ValueError)


def test_app_starts_and_serves_without_openai_config(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CAREER_AGENT_INTERNAL_CREDENTIAL", "test-secret")
    client = TestClient(create_production_app(), raise_server_exceptions=False)

    root = client.get("/")
    assert root.status_code == 200
    assert root.json() == {"status": "ok", "service": "career-agent"}

    response = client.post(
        "/internal/v1/interview/turn",
        json={
            "contractVersion": "1",
            "sessionId": "44444444-4444-4444-4444-444444444444",
            "sessionVersion": 3,
            "status": "IN_PROGRESS",
            "facts": {},
            "pendingProposal": None,
            "userMessage": "I worked at Example Bank",
            "correlationId": "corr-123",
        },
        headers={"X-Internal-Credential": "test-secret"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["type"] == "message"
    assert "trouble processing" in body["text"]


def test_run_fails_fast_on_bad_port(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    calls: list[tuple] = []
    monkeypatch.setattr(
        "uvicorn.run", lambda *args, **kwargs: calls.append((args, kwargs))
    )
    monkeypatch.setenv("CAREER_AGENT_PORT", "abc")
    with pytest.raises(SystemExit) as excinfo:
        run()
    assert excinfo.value.code == 2
    assert calls == []
    assert "CAREER_AGENT_PORT" in capsys.readouterr().err


def test_run_serves_with_valid_server_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple] = []
    monkeypatch.setattr(
        "uvicorn.run", lambda *args, **kwargs: calls.append((args, kwargs))
    )
    monkeypatch.setenv("CAREER_AGENT_PORT", "8082")
    run()
    assert len(calls) == 1
    (_, kwargs) = calls[0]
    assert kwargs["host"] == "127.0.0.1"
    assert kwargs["port"] == 8082
