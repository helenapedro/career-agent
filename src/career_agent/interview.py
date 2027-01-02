"""Deterministic interview flow for the Career Profile Agent.

This module owns the interview control logic in Python code, never in
the LLM: the model only extracts candidate facts from a user message,
while the criteria for asking a follow-up or proposing a fact live in
the turn helpers (``career_agent.helpers.language``,
``career_agent.helpers.facts``, ``career_agent.helpers.present``,
``career_agent.helpers.bare_date``,
``career_agent.helpers.bare_employer``, and
``career_agent.helpers.responses``) and the interview state types live
in ``career_agent.state``.

Fact extraction is injected through the ``FactExtractor`` protocol so the
flow stays testable and provider-independent: the default wiring is the
LLM-backed extractor (``llm_extractor.py``, built lazily so importing this
module needs no provider configuration), while tests inject fakes and
``NullFactExtractor`` stays available for deterministic runs. Extraction
failures surface as ``ExtractionError`` and become recoverable turns.

Nothing here calls an LLM, executes tools, or persists anything.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Mapping, Protocol

from .helpers import (
    bare_date,
    bare_employer,
    facts,
    language,
    present,
    responses,
    topic_turn,
)
from .state import InterviewTopic

if TYPE_CHECKING:
    from .models import AgentResponse
    from .state import InterviewState


class FactExtractor(Protocol):
    """Extracts candidate facts from one user message.

    Implementations return a mapping of fact field -> candidate value,
    plus a reserved ``language`` key carrying the BCP-47 primary subtag
    of the message (``pt``, ``en``, ...) when the extractor detected
    one. ``language`` is metadata, not a fact: the flow reads it before
    merging and the fact allowlist keeps it out of stored facts.
    Candidates are never confirmed facts. Production backs this with an LLM
    extractor (``llm_extractor.LlmFactExtractor``); tests back it with
    fakes. The flow does not care which.

    Implementations raise ``ExtractionError`` when extraction fails (e.g.
    the provider is down or returned unusable output); the flow converts
    that into a recoverable turn failure.
    """

    def extract(self, message: str) -> Mapping[str, str]: ...

    def extract_topic(
        self,
        topic: InterviewTopic,
        message: str,
        asked: str | None,
        collected: Mapping[str, str],
    ) -> Mapping[str, str]:
        """Candidates for a topic beyond jobs.

        ``asked`` is the fact the last question was about, or None once
        everything is collected. For list topics ``entry`` holds the
        lines to add and the reserved ``remove`` key the lines to take
        off, both separated by newlines.
        """
        ...


class ExtractionError(RuntimeError):
    """Fact extraction failed; the turn can be retried without side effects."""


class NullFactExtractor:
    """Extracts nothing; used where no real extractor is wired (tests)."""

    def extract(self, message: str) -> Mapping[str, str]:
        return {}

    def extract_topic(
        self,
        topic: InterviewTopic,
        message: str,
        asked: str | None,
        collected: Mapping[str, str],
    ) -> Mapping[str, str]:
        return {}


class _LazyLlmExtractor:
    """Builds the real LLM extractor on first use (needs provider config)."""

    def __init__(self) -> None:
        self._inner: FactExtractor | None = None

    def _extractor(self) -> FactExtractor:
        if self._inner is None:
            from .llm_extractor import LlmFactExtractor

            self._inner = LlmFactExtractor.from_env()
        return self._inner

    def extract(self, message: str) -> Mapping[str, str]:
        return self._extractor().extract(message)

    def extract_topic(
        self,
        topic: InterviewTopic,
        message: str,
        asked: str | None,
        collected: Mapping[str, str],
    ) -> Mapping[str, str]:
        return self._extractor().extract_topic(topic, message, asked, collected)


class InterviewFlow:
    """Runs one interview turn deterministically against the current state."""

    def __init__(self, extractor: FactExtractor | None = None) -> None:
        # Default wiring is the LLM extractor (built lazily, on first use);
        # tests inject fakes or NullFactExtractor to stay deterministic.
        self._extractor: FactExtractor = (
            extractor if extractor is not None else _LazyLlmExtractor()
        )

    def handle_turn(self, state: InterviewState, user_message: str) -> AgentResponse:
        """Process one user message and answer per the decision criteria."""
        closed_or_pending = responses.closed_or_pending_response(state)
        if closed_or_pending is not None:
            return closed_or_pending
        if state.topic is not InterviewTopic.WORK_EXPERIENCE:
            return self._handle_topic_turn(state, user_message)

        # Extraction failure (provider down, unusable output) is a
        # recoverable turn failure: nothing is merged, nothing is proposed.
        try:
            extracted = self._extractor.extract(user_message)
        except ExtractionError:
            return responses.extraction_failure_response(state)

        language.lock_language(state, extracted)
        # The deterministic answer rules key off the question the flow
        # asked, which is the first missing field before this turn.
        # Keying off the post-merge missing fields let one bare date
        # satisfy two fields: when the extractor assigned "april 2021"
        # to start_date, end_date became first missing and the
        # bare-date rule recorded the same message as the end date
        # too, so the end-date question was never asked (2026-12-28).
        asked = state.missing_required_fields()
        facts.merge_facts(state, extracted, user_message)

        present.apply_present_end_date_answer(state, user_message, asked)
        bare_date.apply_bare_date_answer(state, user_message, asked)
        bare_employer.apply_bare_employer_answer(state, user_message, asked)
        # Stored guided dates use one canonical form in the session
        # language, whatever style was typed or extracted, and an end
        # date before the start date is never proposed: drop it and
        # re-ask the end date (the owner's live test, 2026-12-28).
        bare_date.normalize_stored_dates(state)
        start_date = state.facts.get("start_date", "")
        end_date = state.facts.get("end_date", "")
        if start_date and end_date and bare_date.end_before_start(
            start_date, end_date, state.language
        ):
            del state.facts["end_date"]
            return responses.invalid_end_date_response(state)
        missing = state.missing_required_fields()
        if missing:
            return responses.follow_up_response(state, missing)
        return responses.proposal_response(state)

    def _handle_topic_turn(
        self, state: InterviewState, user_message: str
    ) -> AgentResponse:
        """The same turn for a topic beyond jobs (see ``topic_turn``)."""
        topic_turn.drop_composed_entry(state)
        missing = state.missing_required_fields()
        try:
            extracted = self._extractor.extract_topic(
                state.topic,
                user_message,
                missing[0] if missing else None,
                dict(state.facts),
            )
        except ExtractionError:
            return responses.extraction_failure_response(state)
        language.lock_language(state, extracted)
        return topic_turn.topic_response(state, extracted, user_message)
