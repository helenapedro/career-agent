"""Date answers for the interview flow: bare dates, canonical form, range.

The extractor sees only the current message with no question context,
so a bare date answer such as "December 2022." or "12/2022" extracts
to nothing: the date is ambiguous between start_date and end_date,
and the extraction prompt forbids guessing, so the model returns null
for both. When the date is the fact the flow just asked for and the
whole message is a bare date, the flow records it deterministically.

Stored guided dates use one canonical form in the session language
("April 2021", "Abril de 2021"), whatever style the user typed:
the owner's 2026-12-28 live test saved "04/2021" as typed beside a
month-name date. The same parsing backs the range guard: an end date
before the start date is never proposed, the flow re-asks instead.
"""

from __future__ import annotations

import re
import string
import unicodedata
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..state import InterviewState

#: Month names to month numbers, matched on the accent-folded text.
#: English and Portuguese (PT-PT) share one map: full names and common
#: abbreviations, so a date counts in either interview language.
MONTHS: dict[str, int] = {
    "january": 1, "jan": 1, "janeiro": 1,
    "february": 2, "feb": 2, "fevereiro": 2, "fev": 2,
    "march": 3, "mar": 3, "marco": 3,
    "april": 4, "apr": 4, "abril": 4, "abr": 4,
    "may": 5, "maio": 5, "mai": 5,
    "june": 6, "jun": 6, "junho": 6,
    "july": 7, "jul": 7, "julho": 7,
    "august": 8, "aug": 8, "agosto": 8, "ago": 8,
    "september": 9, "sep": 9, "sept": 9, "setembro": 9, "set": 9,
    "october": 10, "oct": 10, "outubro": 10, "out": 10,
    "november": 11, "nov": 11, "novembro": 11,
    "december": 12, "dec": 12, "dezembro": 12, "dez": 12,
}

#: Canonical month names per session language, January first.
_CANONICAL_MONTHS: dict[str, tuple[str, ...]] = {
    "en": (
        "January", "February", "March", "April", "May", "June", "July",
        "August", "September", "October", "November", "December",
    ),
    "pt": (
        "Janeiro", "Fevereiro", "Março", "Abril", "Maio", "Junho",
        "Julho", "Agosto", "Setembro", "Outubro", "Novembro", "Dezembro",
    ),
}

_MONTH_ALTERNATION = "|".join(sorted(MONTHS, key=len, reverse=True))

#: Whole-value date shapes, nothing else. A longer message that happens
#: to contain a date is not a bare-date answer; the extractor owns it.
_DATE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(\d{4})-(\d{1,2})-(\d{1,2})"),  # 2022-12-15
    re.compile(r"(\d{1,2})[/-](\d{1,2})[/-](\d{4})"),  # 15/12/2022
    re.compile(r"(\d{1,2})[/-](\d{4})"),  # 12/2022
    re.compile(r"(\d{4})[/-](\d{1,2})"),  # 2022/12
    re.compile(rf"({_MONTH_ALTERNATION})(?: de)? (\d{{4}})"),  # Dec 2022
    re.compile(rf"({_MONTH_ALTERNATION}) (\d{{1,2}}), (\d{{4}})"),
    re.compile(rf"(\d{{1,2}})(?: de)? ({_MONTH_ALTERNATION})(?: de)? (\d{{4}})"),
)

#: End-date values that mean the role is ongoing, stored as "present".
PRESENT_VALUES: frozenset[str] = frozenset(
    {"present", "current", "presente", "atual"}
)


def _fold_accents(text: str) -> str:
    """Strip accents so "março" matches the "marco" month key."""
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def _normalize(message: str) -> str:
    """Lowercase, strip ends of whitespace/punctuation, collapse spaces."""
    stripped = message.lower().strip(string.whitespace + string.punctuation)
    return " ".join(stripped.split())


def _valid(year: int, month: int, day: int | None = None) -> bool:
    if not 1900 <= year <= 2100 or not 1 <= month <= 12:
        return False
    return day is None or 1 <= day <= 31


def parse_date_value(
    value: str, language: str | None = None
) -> tuple[int, int] | None:
    """(year, month) for a whole-value date in any accepted style.

    Numeric, abbreviated, and full month-name shapes all parse. A
    full numeric date with both parts at most 12 is read in the
    session language's order (Portuguese day first, English month
    first); a part over 12 is the day in either language. A bare
    year, a "present" value, and anything unparseable return None:
    the flow never guesses a month the user did not state.
    """
    folded = _fold_accents(_normalize(value))
    if not folded:
        return None
    for index, pattern in enumerate(_DATE_PATTERNS):
        match = pattern.fullmatch(folded)
        if match is None:
            continue
        groups = match.groups()
        if index == 0:  # YYYY-MM-DD
            year, month, day = (int(g) for g in groups)
        elif index == 1:  # D/M/YYYY or M/D/YYYY
            first, second, year = (int(g) for g in groups)
            if first > 12:
                day, month = first, second
            elif second > 12 or language != "pt":
                month, day = first, second
            else:
                day, month = first, second
        elif index == 2:  # MM/YYYY
            month, year = (int(g) for g in groups)
            day = None
        elif index == 3:  # YYYY/MM
            year, month = (int(g) for g in groups)
            day = None
        elif index == 4:  # Month YYYY
            month_name, year_text = groups
            month, year, day = MONTHS[month_name], int(year_text), None
        elif index == 5:  # Month D, YYYY
            month_name, day_text, year_text = groups
            month, day, year = MONTHS[month_name], int(day_text), int(year_text)
        else:  # D Month YYYY
            day_text, month_name, year_text = groups
            day, month, year = int(day_text), MONTHS[month_name], int(year_text)
        return (year, month) if _valid(year, month, day) else None
    return None


def canonical_date(value: str, language: str | None = None) -> str | None:
    """Canonical "Month YYYY" for a parseable date, else None.

    Portuguese keeps the existing convention ("Abril de 2021");
    English is "April 2021". The day, when stated, is dropped: the
    guided interview collects month and year.
    """
    parsed = parse_date_value(value, language)
    if parsed is None:
        return None
    year, month = parsed
    if language == "pt":
        return f"{_CANONICAL_MONTHS['pt'][month - 1]} de {year}"
    return f"{_CANONICAL_MONTHS['en'][month - 1]} {year}"


def is_present_value(value: str) -> bool:
    """True when an end-date value means the role is ongoing."""
    return _fold_accents(_normalize(value)) in PRESENT_VALUES


def end_before_start(
    start: str, end: str, language: str | None = None
) -> bool:
    """True only when both dates parse and the end is before the start.

    "present" is always valid. An unparseable date (a bare year, free
    text) never blocks: the guard rejects only a range it can prove
    invalid, and the same month for both dates is valid.
    """
    if is_present_value(end):
        return False
    start_parsed = parse_date_value(start, language)
    end_parsed = parse_date_value(end, language)
    if start_parsed is None or end_parsed is None:
        return False
    return end_parsed < start_parsed


def normalize_stored_dates(state: InterviewState) -> None:
    """Canonicalize stored start/end dates in the session language.

    Covers dates extracted from longer messages and dates stored by
    earlier turns or sessions in another style. Unparseable values
    and the "present" sentinel stay as they are; a present variant
    ("Presente", "Current") becomes the sentinel.
    """
    for field in ("start_date", "end_date"):
        value = state.facts.get(field)
        if not value:
            continue
        if field == "end_date" and is_present_value(value):
            state.facts[field] = "present"
            continue
        canonical = canonical_date(value, state.language)
        if canonical is not None:
            state.facts[field] = canonical


def parse_bare_date(
    message: str, language: str | None = None
) -> str | None:
    """Canonical date when the whole message is a bare date, else None."""
    return canonical_date(message, language)


def apply_bare_date_answer(
    state: InterviewState, message: str, missing: list[str]
) -> list[str]:
    """Record a bare-date answer and return the missing fields.

    ``missing`` is the missing-field list from before this turn, so
    its first entry is the question the flow asked. When that field
    is a date field and the whole message is a bare date, record it
    canonically for that field only. Anchoring to the asked question
    stops one bare start date from also satisfying end_date
    (2026-12-28). The "present" rule runs first in handle_turn.
    """
    if missing and missing[0] in ("start_date", "end_date"):
        date = parse_bare_date(message, state.language)
        if date is not None:
            state.facts[missing[0]] = date
            return state.missing_required_fields()
    return missing
