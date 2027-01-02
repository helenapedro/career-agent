"""Fact merging for the interview topics beyond jobs.

The extractor is untrusted input, as in ``facts``: unknown keys,
non-string values, and blanks are discarded, and a missing value never
erases a fact. Two topics (education, training) collect ``title``,
``institution`` and ``period`` for one entry; the other two (languages,
skills) collect a list of lines in ``entry``.

``-`` is the contract value for "there is none, or the user does not
know". It is accepted only for institution and period, and only when
the flow had just asked for that fact or the fact already had a value:
anywhere else it would skip a question the user was never asked.
"""

from __future__ import annotations

import re
import string
from typing import TYPE_CHECKING, Mapping

from ..state import ENTRY_FIELD, NOT_AVAILABLE
from .no_answer import is_no_answer

if TYPE_CHECKING:
    from ..state import InterviewState

#: Reserved extractor key: lines to take off the list. Never stored.
REMOVE_KEY = "remove"

#: The whole saved text, over all lines (contract limit).
MAX_ENTRY_CHARS = 1000
_MAX_VALUE_CHARS: Mapping[str, int] = {"title": 400, "institution": 400, "period": 100}

_OPTIONAL_FIELDS = ("institution", "period")


class EntryTooLongError(ValueError):
    """The merged text would not fit; nothing was merged."""


def _one_line(value: object) -> str:
    return " ".join(value.split()) if isinstance(value, str) else ""


def _lines(value: object) -> list[str]:
    """Clean entry lines: no bullets, blanks, or repeats."""
    if not isinstance(value, str):
        return []
    unique: dict[str, str] = {}
    for raw in value.splitlines():
        line = " ".join(re.sub(r"^\s*[-•*–]\s+", "", raw).split())
        if line.strip(string.punctuation + string.whitespace):
            unique.setdefault(line.casefold(), line)
    return list(unique.values())


def _capitalized(line: str) -> str:
    """The line with a capital first letter, as on a resume.

    A first word with a capital further in ("iPhone", "eBay") is a name
    written that way, so it is kept.
    """
    first_word = line.split(" ", 1)[0]
    if any(char.isupper() for char in first_word[1:]):
        return line
    first = line[:1].upper()
    return first + line[1:] if len(first) == 1 else line


def _states_its_numbers(value: str, message: str) -> bool:
    """False when a period holds a number the message does not."""
    stated = set(re.findall(r"\d+", message))
    return all(number in stated for number in re.findall(r"\d+", value))


def merge_details(
    state: InterviewState,
    extracted: Mapping[str, str],
    message: str,
    asked: str | None,
) -> None:
    """Merge title, institution and period for one entry."""
    if asked in _OPTIONAL_FIELDS and is_no_answer(message):
        state.facts[asked] = NOT_AVAILABLE
        return
    merged: dict[str, str] = {}
    for name, limit in _MAX_VALUE_CHARS.items():
        value = _one_line(extracted.get(name))
        if not value:
            continue
        if is_no_answer(value):
            # "-", or wording such as "nobody really": never a real value.
            if name in _OPTIONAL_FIELDS and (name == asked or name in state.facts):
                merged[name] = NOT_AVAILABLE
            continue
        if name == "period" and not _states_its_numbers(value, message):
            continue
        if len(value) > limit:
            raise EntryTooLongError(name)
        merged[name] = _capitalized(value) if name == "title" else value
    state.facts.update(merged)


def merge_lines(state: InterviewState, extracted: Mapping[str, str]) -> None:
    """Take removed lines off the list, then add the new ones."""
    removed = {line.casefold() for line in _lines(extracted.get(REMOVE_KEY))}
    kept = [
        line
        for line in _lines(state.facts.get(ENTRY_FIELD))
        if line.casefold() not in removed
    ]
    added = [_capitalized(line) for line in _lines(extracted.get(ENTRY_FIELD))]
    entry = "\n".join(_lines("\n".join(kept + added)))
    if len(entry) > MAX_ENTRY_CHARS:
        raise EntryTooLongError(ENTRY_FIELD)
    if entry:
        state.facts[ENTRY_FIELD] = entry
    else:
        state.facts.pop(ENTRY_FIELD, None)


def compose_entry(facts: Mapping[str, str]) -> str:
    """One line: title, institution, period, without the missing parts."""
    parts = (facts.get(name, "") for name in ("title", "institution", "period"))
    return ", ".join(part for part in parts if part and part != NOT_AVAILABLE)
