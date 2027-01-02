"""Provider wire format for the audio endpoints.

The pieces of the OpenAI audio calls that are about the HTTP shape,
not the audio domain: multipart encoding for transcription, the
response parser, the error types, and the mapping from provider HTTP
failures onto them. ``audio.py`` owns the transcription client and
``speech.py`` the synthesis client and its request builder; this
module owns the transcription bytes on the wire and the shared
provider error mapping.

Request format (verified against the OpenAI API reference,
2026-11-16): ``POST {base_url}/v1/audio/transcriptions`` as
``multipart/form-data`` with the fields ``file`` (fixed
extension-bearing filename, content type), ``model``, optional
``language`` (ISO-639-1 hint), and ``response_format`` (``json`` here:
the provider rejected ``verbose_json`` for the default model in
production on 2026-11-17, returning 400 for every request. The plain
shape returns a ``languages`` array instead of ``language`` and
``duration``, and the parser accepts both). The docs restrict
``verbose_json`` only for ``gpt-4o-transcribe`` and
``gpt-4o-mini-transcribe`` (``json`` only), so support for the default
model ``gpt-transcribe`` was inferred, not stated, and wrong.
"""

from __future__ import annotations

import json
import logging
import urllib.error
import urllib.request
import uuid
from typing import Mapping

from .config import ConfigurationError
from .helpers.language import normalize_language

logger = logging.getLogger("career_agent.audio")

_TRANSCRIBE_MODEL_ENV_VAR = "CAREER_AGENT_AUDIO_TRANSCRIBE_MODEL"
_TRANSCRIBE_RESPONSE_FORMAT = "json"


class AudioValidationError(Exception):
    """The audio itself is unusable: unsupported format, empty, over the
    byte cap, or rejected by the provider (4xx)."""


class AudioNotConfiguredError(Exception):
    """No OpenAI key, or credentials the provider rejected (401/403)."""


class AudioProviderError(Exception):
    """A transient provider failure: network error, timeout, 5xx, or an
    unreadable provider response."""


def transcription_request(
    *,
    base_url: str,
    api_key: str,
    body: bytes,
    boundary: str,
    timeout_seconds: float,
) -> urllib.request.Request:
    """The provider request for one transcription call."""
    return urllib.request.Request(
        f"{base_url}/v1/audio/transcriptions",
        data=body,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": f"multipart/form-data; boundary={boundary}",
        },
        method="POST",
    )


def transcription_body(
    *,
    fields: Mapping[str, str],
    filename: str,
    content_type: str,
    data: bytes,
) -> tuple[bytes, str]:
    """One multipart/form-data body: the file part plus the text fields."""
    boundary = uuid.uuid4().hex
    parts: list[bytes] = []
    file_headers = (
        f'Content-Disposition: form-data; name="file"; filename="{filename}"\r\n'
        f"Content-Type: {content_type}\r\n"
    )
    parts.append(_multipart_part(boundary, file_headers, data))
    for name, value in fields.items():
        parts.append(
            _multipart_part(
                boundary,
                f'Content-Disposition: form-data; name="{name}"\r\n',
                value.encode("utf-8"),
            )
        )
    parts.append(f"--{boundary}--\r\n".encode("ascii"))
    return b"".join(parts), boundary


def _multipart_part(boundary: str, headers: str, data: bytes) -> bytes:
    return (
        f"--{boundary}\r\n".encode("ascii")
        + headers.encode("ascii")
        + b"\r\n"
        + data
        + b"\r\n"
    )


def audio_filename(extension: str) -> str:
    """A fixed extension-bearing filename for the provider file part.

    The provider needs enough format metadata to identify the file,
    so the extension always matches the validated content type. The
    uploaded name is never used: it is untrusted input that lands in
    a multipart ``Content-Disposition`` header, where a quote or a
    CR/LF could alter the constructed header. A fixed name removes
    that surface entirely.
    """
    return f"audio.{extension}"


def parse_transcription(
    payload: object, hint: str | None
) -> tuple[str, str, float | None]:
    """Text, language, and duration from a provider response.

    Accepts the verbose_json shape (``language``, ``duration``) and
    the plain json shape (``languages`` array of detected codes).
    The provider is trusted over the hint, the hint over the English
    fallback. A missing or non-string ``text`` is an unreadable
    provider response.
    """
    if not isinstance(payload, dict):
        raise AudioProviderError("audio provider returned an unreadable response")
    text = payload.get("text")
    if not isinstance(text, str):
        raise AudioProviderError("audio provider returned an unreadable response")
    detected = payload.get("language")
    if not isinstance(detected, str) or not detected.strip():
        languages = payload.get("languages")
        if isinstance(languages, list) and languages:
            first = languages[0]
            detected = first.get("code") if isinstance(first, dict) else None
        if not isinstance(detected, str) or not detected.strip():
            detected = None
    language = normalize_language(detected) or normalize_language(hint) or "en"
    duration = payload.get("duration")
    duration_seconds = duration if isinstance(duration, (int, float)) else None
    return text, language, duration_seconds


def raise_provider_error(
    exc: urllib.error.HTTPError,
    *,
    model_env_var: str = _TRANSCRIBE_MODEL_ENV_VAR,
) -> None:
    """Maps a provider HTTP failure onto the audio error types.

    The status code is logged; the error body is read only to tell a
    bad model name apart from bad audio, and only its ``code`` and
    ``param`` fields are used. ``model_env_var`` names the setting
    whose value the provider rejected, so a ``model_not_found`` error
    points at the right variable (the transcribe model for a
    transcription call, the TTS model for a synthesis call). Always
    raises: the caller never gets a return from this function.
    """
    logger.warning("audio provider rejected the request status=%d", exc.code)
    if exc.code in (401, 403):
        raise AudioNotConfiguredError(
            "audio provider rejected the credentials"
        ) from exc
    if 400 <= exc.code < 500:
        if _is_unknown_model_error(exc):
            raise ConfigurationError(
                f"{model_env_var} names a model the provider "
                "does not support"
            ) from exc
        raise AudioValidationError(
            f"audio provider rejected the audio (HTTP {exc.code})"
        ) from exc
    raise AudioProviderError(
        f"audio provider request failed (HTTP {exc.code})"
    ) from exc


def _is_unknown_model_error(exc: urllib.error.HTTPError) -> bool:
    """True when the provider error body names the model as the problem."""
    try:
        body = json.loads(exc.read().decode("utf-8"))
    except (ValueError, UnicodeDecodeError):
        return False
    error = body.get("error") if isinstance(body, dict) else None
    if not isinstance(error, dict):
        return False
    return error.get("code") == "model_not_found" or error.get("param") == "model"
