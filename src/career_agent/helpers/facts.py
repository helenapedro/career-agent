"""Fact merging for the interview flow.

The extractor is untrusted input: only contract-defined fields with
string, non-blank values are merged into the state. Unknown keys,
non-string values, and blank values are discarded, and a missing value
never erases a fact an earlier turn collected. An employer that names
nobody ("the company") counts as missing.

Two date guards keep one stated date from becoming two facts
(2026-12-28: a start date of "april 2021" reached the proposal as the
end date too, without the end-date question ever being asked):

- A whole-message bare date is owned by the bare-date rule, which
  knows which date the flow asked for. Extractor start/end values for
  such a message are discarded: the extractor has no question
  context, so its assignment of an ambiguous bare date to either
  field, or to both, is a guess.
- In a longer message, when the extractor returns the same value for
  start_date and end_date but the message states that date only once,
  the end_date copy is discarded. A role that started and ended in
  the same month stays possible when the user states the date twice.
"""

from __future__ import annotations

import string
from typing import TYPE_CHECKING, Mapping

from ..state import REQUIRED_EXPERIENCE_FIELDS
from .bare_date import canonical_date, parse_bare_date
from .generic_employer import is_generic_employer

if TYPE_CHECKING:
    from ..state import InterviewState

#: The only fact fields the flow accepts from an extractor. Anything else
#: (unknown keys, non-string or blank values) is discarded: the extractor
#: is untrusted input, and silent acceptance would hide its errors.
ALLOWED_FACT_FIELDS: frozenset[str] = frozenset(REQUIRED_EXPERIENCE_FIELDS)


def _normalize_date_value(value: str) -> str:
    """Lowercase, strip end punctuation, collapse internal whitespace."""
    stripped = value.lower().strip(string.whitespace + string.punctuation)
    return " ".join(stripped.split())


def _drop_invented_end_date(cleaned: dict[str, str], message: str) -> None:
    """Discard an end_date copied from a single stated start date."""
    start = cleaned.get("start_date")
    end = cleaned.get("end_date")
    if not start or not end:
        return
    same_wording = _normalize_date_value(start) == _normalize_date_value(end)
    canonical_start = canonical_date(start)
    same_month = (
        canonical_start is not None
        and canonical_start == canonical_date(end)
    )
    if not same_wording and not same_month:
        return
    normalized_message = _normalize_date_value(message)
    stated = normalized_message.count(_normalize_date_value(end))
    if not same_wording:
        # The same month stated in two styles ("04/2021 to April
        # 2021") states the date twice, once per style.
        stated += normalized_message.count(_normalize_date_value(start))
    if stated < 2:
        del cleaned["end_date"]


def merge_facts(
    state: InterviewState, extracted: Mapping[str, str], message: str = ""
) -> None:
    """Merge newly extracted candidate facts (contract fields only).

    Later turns may refine facts; a missing value never erases an
    earlier one. ``message`` is the user message the facts were
    extracted from; it backs the date guards in the module docstring.
    """
    cleaned: dict[str, str] = {}
    for name, value in extracted.items():
        if name not in ALLOWED_FACT_FIELDS or not isinstance(value, str):
            continue
        stripped = value.strip()
        if stripped:
            cleaned[name] = stripped
    if is_generic_employer(cleaned.get("employer", "")):
        del cleaned["employer"]
    if message and parse_bare_date(message) is not None:
        cleaned.pop("start_date", None)
        cleaned.pop("end_date", None)
    else:
        _drop_invented_end_date(cleaned, message)
    state.facts.update(cleaned)
