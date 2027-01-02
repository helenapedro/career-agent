"""Typed response contract for the Career Profile Agent.

The agent's structured output distinguishes three response types:

- ``message``: the agent answers or explains something to the user.
- ``follow_up``: the agent needs to ask a question to get more information.
- ``proposal``: the agent identified candidate information for the profile.

Core rule: a proposal produced by the agent is never a confirmed fact.
Proposals are created in a ``PENDING`` state and only become profile facts
after explicit user confirmation handled by the application backend —
never by the LLM. These models enforce that distinction at the boundary:
a proposal cannot be created in any state other than ``PENDING``.

These models contain no LLM calls, tool execution, or persistence. They are
the typed contract the agent runtime, tools, and the Java backend validate
against.
"""

from __future__ import annotations

from enum import Enum
from typing import Optional
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class ResponseType(str, Enum):
    """The three kinds of response the agent may produce in one turn."""

    MESSAGE = "message"
    FOLLOW_UP = "follow_up"
    PROPOSAL = "proposal"


class ProposalCategory(str, Enum):
    """Career profile categories understood by the first implementation."""

    WORK_EXPERIENCE = "WORK_EXPERIENCE"
    EDUCATION = "EDUCATION"
    TRAINING = "TRAINING"
    SKILL = "SKILL"
    CERTIFICATION = "CERTIFICATION"
    PROJECT = "PROJECT"
    LANGUAGE = "LANGUAGE"
    OTHER = "OTHER"


class ProposalSourceType(str, Enum):
    """Where a proposed fact came from."""

    USER_MESSAGE = "USER_MESSAGE"
    RESUME_EXTRACTION = "RESUME_EXTRACTION"


class ConfirmationStatus(str, Enum):
    """Lifecycle of a proposal. Only the backend/user may move past PENDING."""

    PENDING = "PENDING"
    ACCEPTED = "ACCEPTED"
    EDITED = "EDITED"
    REJECTED = "REJECTED"


def _require_non_blank(value: str) -> str:
    if not value.strip():
        raise ValueError("must not be blank")
    return value


class ProposalSource(BaseModel):
    """Provenance of a proposed fact, so its origin is never lost."""

    model_config = ConfigDict(populate_by_name=True, extra="forbid")

    type: ProposalSourceType = Field(..., description="Origin type of the fact.")
    message_id: Optional[UUID] = Field(
        default=None,
        alias="messageId",
        description="User message the fact was extracted from, when applicable.",
    )


class ProfileChangeProposal(BaseModel):
    """A candidate career fact proposed by the agent.

    A proposal is not a confirmed fact. It is created as ``PENDING`` and only
    the user (via the Java backend) may accept, edit, or reject it.
    """

    model_config = ConfigDict(populate_by_name=True, extra="forbid")

    proposal_id: UUID = Field(
        default_factory=uuid4,
        alias="proposalId",
        description="Stable identifier so confirmation/edit/reject refer to this exact proposal.",
    )
    category: ProposalCategory = Field(..., description="Profile category of the fact.")
    field: str = Field(..., description="Field within the category, e.g. 'job_title'.")
    value: str = Field(..., description="Proposed value of the field.")
    source: ProposalSource = Field(..., description="Where the fact came from.")
    confirmation_status: ConfirmationStatus = Field(
        default=ConfirmationStatus.PENDING,
        alias="confirmationStatus",
        description="Always PENDING at creation; only user confirmation may change it.",
    )

    @field_validator("field", "value")
    @classmethod
    def _non_blank(cls, value: str) -> str:
        return _require_non_blank(value)

    @field_validator("confirmation_status")
    @classmethod
    def _must_start_pending(cls, status: ConfirmationStatus) -> ConfirmationStatus:
        if status is not ConfirmationStatus.PENDING:
            raise ValueError(
                "a proposal must be created as PENDING; confirmation is the user's decision, not the model's"
            )
        return status


class AgentResponse(BaseModel):
    """One structured agent turn.

    - ``message``: conversational answer/explanation; requires ``text``.
    - ``follow_up``: the agent needs more information; requires ``text`` (the question).
    - ``proposal``: candidate profile information; requires ``text`` (the
      explanation shown to the user) and a ``proposal``.
    """

    model_config = ConfigDict(populate_by_name=True, extra="forbid")

    type: ResponseType = Field(..., description="Which of the three response types this is.")
    text: str = Field(..., description="User-facing conversational text for this turn.")
    proposal: Optional[ProfileChangeProposal] = Field(
        default=None,
        description="The proposed profile change; required for 'proposal' turns, absent otherwise.",
    )

    @field_validator("text")
    @classmethod
    def _non_blank(cls, value: str) -> str:
        return _require_non_blank(value)

    @model_validator(mode="after")
    def _proposal_matches_type(self) -> "AgentResponse":
        if self.type is ResponseType.PROPOSAL and self.proposal is None:
            raise ValueError("a 'proposal' response must include a proposal")
        if self.type is not ResponseType.PROPOSAL and self.proposal is not None:
            raise ValueError("only a 'proposal' response may include a proposal")
        return self
