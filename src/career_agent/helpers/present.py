"""The "present" end-date rule for the interview flow.

The extractor sees only the current message with no question context,
so "present" as an answer to the end-date question extracts to nothing
and the flow would ask the same question forever. When the end date is
the fact the flow just asked for and the message is one of the narrow
still-in-role phrases, the flow records it deterministically.
"""

from __future__ import annotations

import string
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..state import InterviewState

#: Answers that mean "I still work in this role", matched only when the
#: flow just asked for the end date (see ``_is_present_answer``).
#: Normalised the same way as the user message: lowercased, ends stripped
#: of whitespace and punctuation, internal whitespace collapsed. The set
#: is deliberately narrow: a longer sentence that happens to contain one
#: of these phrases is not a "present" answer, and the phrases only count
#: when end_date is the fact the flow asked for. English and Portuguese
#: (PT-PT) phrases share one set: the match is on the message, not on
#: the session language, so a Portuguese answer counts in a Portuguese
#: interview and an English one in an English interview.
PRESENT_END_DATE_PHRASES: frozenset[str] = frozenset(
    {
        "present",
        "still working there",
        "i still work there",
        "im still working there",
        "i'm still working there",
        "still in it",
        "currently working there",
        "presente",
        "atual",
        "ainda trabalho lá",
        "ainda lá estou",
        "ainda estou lá",
        "continuo lá",
        "atualmente trabalho lá",
    }
)


def _normalize_present_answer(message: str) -> str:
    """Lowercase, strip ends of whitespace/punctuation, collapse spaces."""
    stripped = message.lower().strip(string.whitespace + string.punctuation)
    return " ".join(stripped.split())


def _is_present_answer(message: str) -> bool:
    """True when the whole message is a still-in-role answer."""
    return _normalize_present_answer(message) in PRESENT_END_DATE_PHRASES


def apply_present_end_date_answer(
    state: InterviewState, message: str, missing: list[str]
) -> list[str]:
    """Record a "present" end date and return the missing fields.

    ``missing`` is the missing-field list from before this turn, so
    its first entry is the question the flow asked. When that field
    is end_date and the message is one of the narrow still-in-role
    phrases, record it deterministically and recompute the missing
    fields. Otherwise the missing list is returned unchanged.
    """
    if missing and missing[0] == "end_date" and _is_present_answer(message):
        state.facts["end_date"] = "present"
        return state.missing_required_fields()
    return missing
