"""Response builders for the interview flow.

Each function builds one turn response and, where the flow requires it,
makes the corresponding status transition on the state. A closed
interview is never reopened by a turn, a pending proposal blocks new
turns, and exactly one proposal exists for an experience until the user
confirms, edits, or rejects it through the confirmation path.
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
from ..state import InterviewStatus
from .language import (
    flow_text,
    follow_up_question,
    invalid_end_date_text,
    strings_language,
)

if TYPE_CHECKING:
    from ..state import InterviewState


def closed_or_pending_response(state: InterviewState) -> AgentResponse | None:
    """The early return for a closed interview or a pending proposal.

    Returns None when the turn may proceed. A closed interview is
    never reopened by a turn, and a pending proposal blocks new
    turns: exactly one proposal exists for this experience until
    the user confirms, edits, or rejects it through the
    confirmation path. Never create a duplicate.
    """
    if state.status in (InterviewStatus.COMPLETED, InterviewStatus.CANCELLED):
        return AgentResponse(
            type=ResponseType.MESSAGE,
            text=flow_text("closed", state.language),
        )
    if state.status is InterviewStatus.AWAITING_CONFIRMATION:
        return AgentResponse(
            type=ResponseType.MESSAGE,
            text=flow_text("awaiting_confirmation", state.language),
        )
    return None


def extraction_failure_response(state: InterviewState) -> AgentResponse:
    """The recoverable turn failure: nothing is merged, nothing is proposed."""
    return AgentResponse(
        type=ResponseType.MESSAGE,
        text=flow_text("extraction_failure", state.language),
    )


def invalid_end_date_response(state: InterviewState) -> AgentResponse:
    """Re-ask the end date; the invalid range is never proposed.

    The caller has already dropped the end date that fell before the
    start date, so the next turn answers the end-date question again
    and a corrected date (or "present") completes the experience.
    """
    state.status = InterviewStatus.IN_PROGRESS
    return AgentResponse(
        type=ResponseType.FOLLOW_UP,
        text=invalid_end_date_text(state.facts["start_date"], state.language),
    )


def follow_up_response(state: InterviewState, missing: list[str]) -> AgentResponse:
    """Ask for the first missing fact; never propose on incomplete data."""
    state.status = InterviewStatus.IN_PROGRESS
    return AgentResponse(
        type=ResponseType.FOLLOW_UP,
        text=follow_up_question(missing[0], state.language),
    )


def experience_summary(facts: Mapping[str, str], language: str | None) -> str:
    """Display text for a complete experience, in the session language.

    Employer, title, and dates keep the user's own wording;
    responsibilities arrive as bullet points rewritten by the
    extractor (prompt v8). Only the connective words are localized.
    The stored end-date sentinel is the literal
    "present" in every language;
    a Portuguese summary therefore reads "... - present", and
    translating the sentinel for display is a frontend follow-up.
    """
    if strings_language(language) == "pt":
        return (
            f"{facts['job_title']} na {facts['employer']} "
            f"({facts['start_date']} - {facts['end_date']}): {facts['responsibilities']}"
        )
    return (
        f"{facts['job_title']} at {facts['employer']} "
        f"({facts['start_date']} - {facts['end_date']}): {facts['responsibilities']}"
    )


def proposal_response(state: InterviewState) -> AgentResponse:
    """Create the one PENDING proposal; confirmation is not ours to decide."""
    state.status = InterviewStatus.AWAITING_CONFIRMATION
    proposal = ProfileChangeProposal(
        category=ProposalCategory.WORK_EXPERIENCE,
        field="work_experience",
        value=experience_summary(state.facts, state.language),
        source=ProposalSource(type=ProposalSourceType.USER_MESSAGE),
    )
    state.pending_proposal = proposal
    return AgentResponse(
        type=ResponseType.PROPOSAL,
        text=flow_text("proposal", state.language),
        proposal=proposal,
    )
