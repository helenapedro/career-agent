"""One interview turn for a topic beyond jobs.

``InterviewFlow`` owns what every topic shares: the closed and pending
checks, the extraction call and its failure, and the language lock.
This module takes the extracted candidates from there: merge them, then
ask for the first missing fact or propose. A turn that changes nothing
once everything is collected asks what to change, so a rejected
proposal is not simply offered again.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Mapping

from ..models import (
    AgentResponse,
    ProfileChangeProposal,
    ProposalCategory,
    ProposalSource,
    ProposalSourceType,
    ResponseType,
)
from ..state import ENTRY_FIELD, InterviewStatus
from .topic_facts import (
    EntryTooLongError,
    compose_entry,
    merge_details,
    merge_lines,
)
from .topic_text import (
    correction_text,
    too_long_text,
    topic_proposal_text,
    topic_question,
)

if TYPE_CHECKING:
    from ..state import InterviewState


def _follow_up(state: InterviewState, text: str) -> AgentResponse:
    state.status = InterviewStatus.IN_PROGRESS
    return AgentResponse(type=ResponseType.FOLLOW_UP, text=text)


def drop_composed_entry(state: InterviewState) -> None:
    """Forget the entry composed for an earlier proposal; it is rebuilt."""
    if not state.collects_list():
        state.facts.pop(ENTRY_FIELD, None)


def topic_response(
    state: InterviewState, extracted: Mapping[str, str], message: str
) -> AgentResponse:
    """Merge the candidates and answer; the caller locked the language."""
    asked = state.missing_required_fields()
    before = dict(state.facts)
    try:
        if state.collects_list():
            merge_lines(state, extracted)
        else:
            merge_details(state, extracted, message, asked[0] if asked else None)
    except EntryTooLongError:
        return _follow_up(state, too_long_text(state.language))

    missing = state.missing_required_fields()
    if missing:
        return _follow_up(
            state, topic_question(state.topic, missing[0], state.language)
        )
    if not asked and state.facts == before:
        return _follow_up(state, correction_text(state.language))
    return _proposal(state)


def _proposal(state: InterviewState) -> AgentResponse:
    """Create the one PENDING proposal; confirmation is not ours to decide."""
    if not state.collects_list():
        state.facts[ENTRY_FIELD] = compose_entry(state.facts)
    state.status = InterviewStatus.AWAITING_CONFIRMATION
    proposal = ProfileChangeProposal(
        category=ProposalCategory(state.topic.value),
        field=ENTRY_FIELD,
        value=state.facts[ENTRY_FIELD],
        source=ProposalSource(type=ProposalSourceType.USER_MESSAGE),
    )
    state.pending_proposal = proposal
    return AgentResponse(
        type=ResponseType.PROPOSAL,
        text=topic_proposal_text(state.topic, state.language),
        proposal=proposal,
    )
