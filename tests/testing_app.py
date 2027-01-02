"""Test support: scripted extractors and a test-only app factory.

This module lives under ``tests/`` on purpose: nothing in ``src/``
imports it, and the production app factory (``career_agent.api``)
never reads test configuration. The scripted extractor lets the
Java ↔ Python boundary be proven end to end deterministically, with
no provider calls and no cost: a JSON object is returned on every
turn; a JSON array is consumed one fact set per turn, repeating the
last set. The resume endpoint always answers with the first fact
set: a resume extraction is a single call, not a sequence of turns.

``create_test_app`` is the interface: it takes the scripted JSON and
the invalid-response flag as explicit parameters. When a parameter
is not given, it falls back to the ``CAREER_AGENT_SCRIPTED_*``
environment variables as a convenience for the test-only runner
(``run_test_server.py``); the production app factory itself reads no
environment variable for these. Never set these variables in
production configuration.
"""

from __future__ import annotations

import json
import os
import threading
from typing import Mapping

from fastapi import Depends, FastAPI
from fastapi.routing import APIRoute

from career_agent.api import (
    CONTRACT_VERSION,
    RESUME_PATH,
    TURN_PATH,
    ResumeExtractRequest,
    TurnRequest,
    _ApiError,
    _require_internal_credential,
    create_app,
)
from career_agent.helpers.facts import ALLOWED_FACT_FIELDS
from career_agent.interview import InterviewFlow, NullFactExtractor
from career_agent.state import InterviewTopic

SCRIPTED_FACTS_ENV_VAR = "CAREER_AGENT_SCRIPTED_FACTS_JSON"
SCRIPTED_INVALID_ENV_VAR = "CAREER_AGENT_SCRIPTED_INVALID_RESPONSE"

#: The contract-invalid body the test-only invalid-response routes
#: answer, identical on both endpoints.
_INVALID_RESPONSE_BODY = {
    "type": "bogus_type",
    "text": "scripted invalid response",
    "facts": {},
    "contractVersion": CONTRACT_VERSION,
}


#: What the scripted app extracts for the topics beyond jobs. Fixed, so
#: any test can rely on it whatever the scripted job facts are.
SCRIPTED_TOPIC_FACTS: dict[InterviewTopic, dict[str, str]] = {
    InterviewTopic.EDUCATION: {
        "title": "Diploma in Nursing",
        "institution": "Example College",
        "period": "2016 - 2019",
    },
    InterviewTopic.TRAINING: {
        "title": "First Aid Course",
        "institution": "Example Red Cross",
        "period": "2021",
    },
    InterviewTopic.LANGUAGE: {"entry": "English - fluent\nPortuguese - native"},
    InterviewTopic.SKILL: {"entry": "First aid\nStock control"},
}


class _ScriptedExtractor:
    """Returns scripted facts, one set per turn, repeating the last.

    Lets the end-to-end test drive a multi-turn interview (partial
    facts, then the remaining facts) without an LLM call.
    """

    def __init__(self, fact_sets: list[dict[str, str]]) -> None:
        self._fact_sets = fact_sets
        self._index = 0
        self._lock = threading.Lock()

    def extract(self, message: str) -> dict[str, str]:
        with self._lock:
            facts = self._fact_sets[min(self._index, len(self._fact_sets) - 1)]
            self._index += 1
        return dict(facts)

    def extract_topic(
        self,
        topic: InterviewTopic,
        message: str,
        asked: str | None,
        collected: Mapping[str, str],
    ) -> dict[str, str]:
        """The scripted value of the fact just asked for, nothing else.

        Keeps no position, unlike ``extract``, so topic interviews can
        run in any order next to job interviews and be repeated.
        Education and training take three turns, the others one. A
        period needs its years in the user message, as in production.
        """
        facts = SCRIPTED_TOPIC_FACTS[topic]
        return {asked: facts[asked]} if asked else {}


class _ScriptedResumeExtractor:
    """Returns the first scripted fact set for every resume extraction.

    The turn endpoint consumes a scripted sequence one set per turn,
    but a resume extraction is a single call, so it always answers
    with the first set.
    """

    def __init__(self, fact_sets: list[dict[str, str]]) -> None:
        self._facts = dict(fact_sets[0])
        self._all_facts = [dict(facts) for facts in fact_sets]

    def extract_resume(self, resume_text: str) -> dict[str, str]:
        return dict(self._facts)

    def extract_experiences(
        self, resume_text: str, language: str | None = None
    ) -> tuple[list[dict[str, str]], dict[str, list[str]], str | None]:
        # Quick Build returns every scripted fact set as one batch, in
        # order, so the Java batch flow can be proven end to end.
        sections = {"education": [], "training": [], "languages": [], "skills": []}
        return [dict(facts) for facts in self._all_facts], sections, language


class NullResumeExtractor:
    """Resume extractor that must never be called; guards wiring mistakes."""

    def extract_resume(self, resume_text: str) -> dict[str, str]:
        raise AssertionError("no resume extractor wired for this test app")

    def extract_experiences(
        self, resume_text: str, language: str | None = None
    ) -> tuple[list[dict[str, str]], dict[str, list[str]], str | None]:
        raise AssertionError("no resume extractor wired for this test app")


class NullAudioTranscriber:
    """Audio transcriber that must never be called; guards wiring mistakes."""

    def transcribe(
        self,
        audio: bytes,
        content_type: str,
        language: str | None,
    ):
        raise AssertionError("no audio transcriber wired for this test app")


class NullAudioSynthesizer:
    """Audio synthesizer that must never be called; guards wiring mistakes."""

    def synthesize(
        self,
        text: str,
        language: str,
        voice: str | None,
    ) -> bytes:
        raise AssertionError("no audio synthesizer wired for this test app")


def _parse_scripted_fact_sets(raw: str) -> list[dict[str, str]]:
    """Parses scripted-facts JSON; fails fast on anything invalid.

    Accepts one fact set (a JSON object, repeated every turn) or a
    sequence of sets (a JSON array, consumed in order). Anything else
    fails fast: a misconfigured test server must never answer turns
    with silently wrong facts. Error messages name fields only, never
    values.
    """
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"{SCRIPTED_FACTS_ENV_VAR} is not valid JSON ({exc.msg})"
        ) from exc
    sets = [payload] if isinstance(payload, dict) else payload
    if not isinstance(sets, list) or not sets or any(not isinstance(s, dict) for s in sets):
        raise ValueError(
            f"{SCRIPTED_FACTS_ENV_VAR} must be a JSON object or a non-empty array of objects"
        )
    cleaned: list[dict[str, str]] = []
    for fact_set in sets:
        unknown = sorted(set(fact_set) - ALLOWED_FACT_FIELDS)
        if unknown:
            raise ValueError(
                f"{SCRIPTED_FACTS_ENV_VAR} uses fact fields outside the contract: {unknown}"
            )
        non_strings = sorted(
            name for name, value in fact_set.items() if not isinstance(value, str)
        )
        if non_strings:
            raise ValueError(
                f"{SCRIPTED_FACTS_ENV_VAR} has non-string values for fields: {non_strings}"
            )
        cleaned.append(
            {name: value.strip() for name, value in fact_set.items() if value.strip()}
        )
    return cleaned


def _scripted_fact_sets_from_env() -> list[dict[str, str]] | None:
    """Parses the scripted-facts env var; None when it is unset."""
    raw = os.environ.get(SCRIPTED_FACTS_ENV_VAR)
    if raw is None:
        return None
    return _parse_scripted_fact_sets(raw)


def _install_invalid_response_routes(app: FastAPI) -> None:
    """Replaces both endpoints with test-only routes answering a malformed body.

    This is where the invalid-response scenario lives now that
    ``career_agent.api`` has no test switch: the production routes are
    removed from the test app and re-registered here, in test support
    only. The replacement routes reuse the production credential
    dependency and request models, so the credential check still runs
    first and malformed requests still get a 400; only a well-formed,
    authenticated request gets the bogus body.
    """
    app.router.routes = [
        route
        for route in app.router.routes
        if not (
            isinstance(route, APIRoute)
            and route.path in (TURN_PATH, RESUME_PATH)
            and "POST" in route.methods
        )
    ]

    @app.post(TURN_PATH, dependencies=[Depends(_require_internal_credential)])
    async def run_turn_invalid(payload: TurnRequest) -> dict:
        if payload.contract_version != CONTRACT_VERSION:
            raise _ApiError(400, "UNSUPPORTED_CONTRACT_VERSION", retryable=False)
        return dict(_INVALID_RESPONSE_BODY)

    @app.post(RESUME_PATH, dependencies=[Depends(_require_internal_credential)])
    async def extract_resume_invalid(payload: ResumeExtractRequest) -> dict:
        if payload.contract_version != CONTRACT_VERSION:
            raise _ApiError(400, "UNSUPPORTED_CONTRACT_VERSION", retryable=False)
        return dict(_INVALID_RESPONSE_BODY)


def create_test_app(
    scripted_facts_json: str | None = None,
    scripted_invalid_response: bool = False,
):
    """Builds the internal API with scripted extractors, for tests.

    ``scripted_facts_json`` is the same JSON the scripted env var
    used to carry: one fact set, or an array consumed one set per
    turn. When it is not given, the ``CAREER_AGENT_SCRIPTED_FACTS_JSON``
    env var is read instead. ``scripted_invalid_response`` (or the
    ``CAREER_AGENT_SCRIPTED_INVALID_RESPONSE`` env var) makes both
    endpoints answer a contract-invalid body, so the Java side's
    rejection path can be proven across the boundary. With no scripted
    facts, the flow extracts nothing and the resume extractor refuses
    to run: the wiring stays explicit and a test that needs real
    extraction must say so.
    """
    if scripted_facts_json is not None:
        scripted = _parse_scripted_fact_sets(scripted_facts_json)
    else:
        scripted = _scripted_fact_sets_from_env()
    invalid = scripted_invalid_response or bool(
        os.environ.get(SCRIPTED_INVALID_ENV_VAR)
    )
    if scripted is not None:
        flow = InterviewFlow(_ScriptedExtractor(scripted))
        resume_extraction = _ScriptedResumeExtractor(scripted)
    else:
        flow = InterviewFlow(NullFactExtractor())
        resume_extraction = NullResumeExtractor()
    app = create_app(
        flow, resume_extraction, NullAudioTranscriber(), NullAudioSynthesizer()
    )
    if invalid:
        _install_invalid_response_routes(app)
    return app
