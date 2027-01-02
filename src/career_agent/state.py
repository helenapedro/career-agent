"""Interview state for the Career Profile Agent.

This module is the leaf of the interview package: it holds only the
session state types and the required-field contract, and imports nothing
from the rest of the package. ``career_agent.helpers`` and
``career_agent.interview`` both import from here, which is what lets the
helpers live in their own modules without an import cycle back into
``interview.py``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

from .models import ProfileChangeProposal


#: Facts a work experience must have before it may be proposed (contract §12).
REQUIRED_EXPERIENCE_FIELDS: tuple[str, ...] = (
    "employer",
    "job_title",
    "start_date",
    "end_date",
    "responsibilities",
)


class InterviewTopic(str, Enum):
    """What one interview collects; fixed when the session is created."""

    WORK_EXPERIENCE = "WORK_EXPERIENCE"
    EDUCATION = "EDUCATION"
    TRAINING = "TRAINING"
    LANGUAGE = "LANGUAGE"
    SKILL = "SKILL"


#: The text a new topic saves, one profile entry per line.
ENTRY_FIELD = "entry"

#: Contract value for a fact the user says does not exist or is unknown.
NOT_AVAILABLE = "-"

#: Topics that collect a list of lines instead of one described entry.
LIST_TOPICS: frozenset[InterviewTopic] = frozenset(
    {InterviewTopic.LANGUAGE, InterviewTopic.SKILL}
)

_DETAIL_FIELDS = ("title", "institution", "period")

#: Facts to collect before proposing, per topic, in question order.
REQUIRED_FIELDS: dict[InterviewTopic, tuple[str, ...]] = {
    InterviewTopic.WORK_EXPERIENCE: REQUIRED_EXPERIENCE_FIELDS,
    InterviewTopic.EDUCATION: _DETAIL_FIELDS,
    InterviewTopic.TRAINING: _DETAIL_FIELDS,
    InterviewTopic.LANGUAGE: (ENTRY_FIELD,),
    InterviewTopic.SKILL: (ENTRY_FIELD,),
}


def allowed_fields(topic: InterviewTopic) -> frozenset[str]:
    """Every fact key the contract accepts for the topic."""
    if topic is InterviewTopic.WORK_EXPERIENCE:
        return frozenset(REQUIRED_EXPERIENCE_FIELDS)
    return frozenset(REQUIRED_FIELDS[topic]) | {ENTRY_FIELD}


class InterviewStatus(str, Enum):
    """Interview stages; mirrors the session states in the contract (§5)."""

    NOT_STARTED = "NOT_STARTED"
    IN_PROGRESS = "IN_PROGRESS"
    AWAITING_CONFIRMATION = "AWAITING_CONFIRMATION"
    COMPLETED = "COMPLETED"
    CANCELLED = "CANCELLED"


@dataclass
class InterviewState:
    """Minimal resumable state for one interview on one topic."""

    facts: dict[str, str] = field(default_factory=dict)
    status: InterviewStatus = InterviewStatus.NOT_STARTED
    pending_proposal: ProfileChangeProposal | None = None
    #: BCP-47 primary subtag detected from the first processed user
    #: message (``pt``, ``en``, ...); None until the first processed
    #: turn. Locked for the session: later turns never re-detect, so a
    #: message in another language still gets an answer in the starting
    #: language. The Java backend persists this value (it is the
    #: durable side of the lock); the Python runtime stays stateless.
    language: str | None = None
    topic: InterviewTopic = InterviewTopic.WORK_EXPERIENCE

    def collects_list(self) -> bool:
        """True for topics that save a list of lines."""
        return self.topic in LIST_TOPICS

    def missing_required_fields(self) -> list[str]:
        """Required facts not yet present (or blank), in priority order."""
        return [
            name
            for name in REQUIRED_FIELDS[self.topic]
            if not self.facts.get(name, "").strip()
        ]

    def is_sufficient(self) -> bool:
        """True only when every required fact has been collected."""
        return not self.missing_required_fields()
