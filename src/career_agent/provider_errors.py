"""Classifies HTTP errors returned by the LLM provider.

``urllib.error.HTTPError`` is a ``URLError``, so without this step a
rejected key, an unknown model, or an unsupported parameter looks like
a network failure and is retried. Only failures that can succeed on an
identical retry are transient.

Privacy: the provider body can echo request content, so only its
``code`` and ``param`` fields are ever used, and only when they look
like identifiers. The message text is never read into logs or errors.
"""

from __future__ import annotations

import json
import re
import urllib.error
from dataclasses import dataclass

#: Request timeout and rate limit: worth an identical retry. Any 5xx is too.
_TRANSIENT_CLIENT_STATUSES: frozenset[int] = frozenset({408, 429})

#: A 429 that no retry can fix: the account is out of quota.
_PERMANENT_ERROR_CODES: frozenset[str] = frozenset({"insufficient_quota"})

_SAFE_IDENTIFIER = re.compile(r"[A-Za-z0-9_.\-\[\]]{1,64}")


@dataclass(frozen=True)
class ProviderHttpError:
    """The loggable facts about a provider HTTP error."""

    status: int
    code: str
    param: str
    transient: bool


def classify_http_error(exc: urllib.error.HTTPError) -> ProviderHttpError:
    """Status, safe error identifiers, and whether a retry can help."""
    error = _error_object(exc)
    code = _safe_identifier(error.get("code"))
    transient = (
        exc.code in _TRANSIENT_CLIENT_STATUSES or exc.code >= 500
    ) and code not in _PERMANENT_ERROR_CODES
    return ProviderHttpError(
        status=exc.code,
        code=code,
        param=_safe_identifier(error.get("param")),
        transient=transient,
    )


def _error_object(exc: urllib.error.HTTPError) -> dict:
    """The body's ``error`` object, or an empty dict when unreadable."""
    try:
        body = json.loads(exc.read().decode("utf-8"))
    except Exception:  # the status alone is enough; never mask it
        return {}
    error = body.get("error") if isinstance(body, dict) else None
    return error if isinstance(error, dict) else {}


def _safe_identifier(value: object) -> str:
    if isinstance(value, str) and _SAFE_IDENTIFIER.fullmatch(value):
        return value
    return "none"
