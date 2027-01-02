"""Evaluation scoring for the two resume prompts.

``extraction_eval`` scores the interview prompt. This module scores the
other two: resume import (most recent experience) and Quick Build (every
experience plus the profile sections), against the annotated resumes in
``tests/resume_eval_cases.py``.

Both prompts must copy the text's wording, so values are compared by
their words: bullet markers, line breaks, and separators do not count,
but any changed word does. Dates are compared exactly.

Outcomes reuse ``FieldOutcome``. A section entry that is not annotated is
``INVENTED`` when it has words the resume does not contain, and
``WRONG_VALUE`` otherwise (for example one entry split in two).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Mapping, Optional, Sequence

from .experience_extraction import SECTION_KINDS
from .extraction_eval import FieldOutcome
from .llm_extractor import EXTRACTABLE_FIELDS

_DATE_FIELDS = frozenset({"start_date", "end_date"})
#: Everything except letters, digits, and the symbols in "C++", "C#",
#: ".NET", "CI/CD", and "30%".
_SEPARATORS = re.compile(r"[^\w+#./%]+")

Facts = Mapping[str, str]


@dataclass(frozen=True)
class ResumeCase:
    """One annotated resume. Absent facts are left out, never blank."""

    name: str
    text: str
    #: Quick Build: every experience in document order, canonical dates.
    experiences: Sequence[Facts]
    #: Resume import: the most recent experience, dates as written.
    most_recent: Facts
    sections: Mapping[str, Sequence[str]] = field(default_factory=dict)
    language: str = "en"
    notes: str = ""


@dataclass(frozen=True)
class ScoredValue:
    label: str
    outcome: FieldOutcome
    expected: Optional[str]
    extracted: Optional[str]


@dataclass
class ResumeScore:
    case: ResumeCase
    values: list[ScoredValue] = field(default_factory=list)
    missing_experiences: int = 0
    extra_experiences: int = 0
    out_of_order: bool = False
    language_matches: bool = True

    def count(self, outcome: FieldOutcome) -> int:
        return sum(1 for value in self.values if value.outcome is outcome)

    @property
    def expected_present(self) -> int:
        return sum(1 for value in self.values if value.expected)

    @property
    def expected_correct(self) -> int:
        return sum(
            1
            for value in self.values
            if value.expected and value.outcome is FieldOutcome.CORRECT
        )

    @property
    def reworded(self) -> int:
        """Extracted non-date values with words the resume does not contain."""
        return sum(
            1
            for value in self.values
            if value.extracted
            and value.label.split(".")[-1] not in _DATE_FIELDS
            and not is_grounded(value.extracted, self.case.text)
        )


def words(value: str) -> list[str]:
    """Comparable words: case-folded, without bullets or separators."""
    tokens = (token.strip("./") for token in _SEPARATORS.split(value.casefold()))
    return [token for token in tokens if token]


def is_grounded(value: str, text: str) -> bool:
    """True when every word of ``value`` appears in ``text``."""
    return set(words(value)) <= set(words(text))


def _same(name: str, expected: str, extracted: str) -> bool:
    if name in _DATE_FIELDS:
        return " ".join(expected.split()).casefold() == (
            " ".join(extracted.split()).casefold()
        )
    return words(expected) == words(extracted)


def _score_facts(prefix: str, expected: Facts, extracted: Facts) -> list[ScoredValue]:
    scored = []
    for name in EXTRACTABLE_FIELDS:
        want, got = expected.get(name), extracted.get(name)
        if want and got:
            same = _same(name, want, got)
            outcome = FieldOutcome.CORRECT if same else FieldOutcome.WRONG_VALUE
        elif want:
            outcome = FieldOutcome.OMISSION
        elif got:
            outcome = FieldOutcome.INVENTED
        else:
            outcome = FieldOutcome.CORRECT
        scored.append(ScoredValue(f"{prefix}.{name}", outcome, want, got))
    return scored


def _match_experiences(
    expected: Sequence[Facts], extracted: Sequence[Facts]
) -> dict[int, int]:
    """Pair experiences by content, so one missing job does not shift the rest.

    A pair must share the employer or the job title. The pairs with the
    most matching facts are taken first, then the closest positions.
    """
    candidates = []
    for i, want in enumerate(expected):
        for j, got in enumerate(extracted):
            matching = {
                name
                for name in EXTRACTABLE_FIELDS
                if want.get(name) and got.get(name) and _same(name, want[name], got[name])
            }
            if matching & {"employer", "job_title"}:
                candidates.append((-len(matching), abs(i - j), i, j))
    pairs: dict[int, int] = {}
    for _, _, i, j in sorted(candidates):
        if i not in pairs and j not in pairs.values():
            pairs[i] = j
    return pairs


def _score_section(
    kind: str, expected: Sequence[str], extracted: Sequence[str], text: str
) -> list[ScoredValue]:
    remaining = list(extracted)
    scored = []
    for want in expected:
        got = next((entry for entry in remaining if words(entry) == words(want)), None)
        if got is not None:
            remaining.remove(got)
        outcome = FieldOutcome.OMISSION if got is None else FieldOutcome.CORRECT
        scored.append(ScoredValue(kind, outcome, want, got))
    for got in remaining:
        grounded = is_grounded(got, text)
        outcome = FieldOutcome.WRONG_VALUE if grounded else FieldOutcome.INVENTED
        scored.append(ScoredValue(kind, outcome, None, got))
    return scored


def score_resume_import(case: ResumeCase, facts: Facts) -> ResumeScore:
    """Score ``extract_resume`` output against the most recent experience."""
    return ResumeScore(case, _score_facts("most_recent", case.most_recent, facts))


def score_quick_build(
    case: ResumeCase,
    experiences: Sequence[Facts],
    sections: Mapping[str, Sequence[str]],
    language: str | None,
) -> ResumeScore:
    """Score ``extract_experiences`` output: every job, section, and language."""
    pairs = _match_experiences(case.experiences, experiences)
    score = ResumeScore(case, language_matches=language == case.language)
    for i, want in enumerate(case.experiences):
        got = experiences[pairs[i]] if i in pairs else {}
        score.values += _score_facts(f"experience[{i}]", want, got)
    order = [pairs[i] for i in sorted(pairs)]
    score.out_of_order = order != sorted(order)
    score.missing_experiences = len(case.experiences) - len(pairs)
    score.extra_experiences = len(experiences) - len(pairs)
    for kind in SECTION_KINDS:
        score.values += _score_section(
            kind, case.sections.get(kind, ()), sections.get(kind, ()), case.text
        )
    return score
