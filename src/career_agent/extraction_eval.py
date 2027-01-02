"""Small evaluation harness for LLM fact extraction.

Scores an extractor against manually annotated cases (see
``tests/extraction_eval_cases.py``). Per field, the outcome is one of:

- ``CORRECT``: the field was expected and extracted with the same value.
- ``OMISSION``: the field was expected but not extracted.
- ``INVENTED``: a value was extracted for a field the annotation says is
  absent — the failure mode the no-invention rule exists to prevent.
- ``WRONG_VALUE``: both present, but the values differ.

The harness is extractor-agnostic: deterministic tests drive it with
scripted model outputs; the opt-in live gate drives it with the real
provider. It measures extraction quality only — it proves nothing about
whether a claim is true (user confirmation remains authoritative).

Decision-level eval (``evaluate_decisions``) answers the prompt-eval
decision question: "Is this extraction turn accurate enough to propose
profile changes directly to the candidate, or does it require a
clarification question first?" It runs each case through the real
``InterviewFlow`` from an empty state and checks the flow's decision —
``proposal`` when all five required facts are present, otherwise a
``follow_up`` asking for the first missing fact in fixed priority order.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Mapping, Optional, Sequence

from .helpers.language import follow_up_question
from .interview import FactExtractor, InterviewFlow
from .state import REQUIRED_EXPERIENCE_FIELDS, InterviewState
from .llm_extractor import EXTRACTABLE_FIELDS, EXTRACTION_PROMPT_VERSION
from .models import ResponseType


class FieldOutcome(str, Enum):
    CORRECT = "correct"
    OMISSION = "omission"
    INVENTED = "invented"
    WRONG_VALUE = "wrong_value"


@dataclass(frozen=True)
class EvalCase:
    """One annotated message. ``expected`` maps field -> value or None."""

    message: str
    expected: Mapping[str, Optional[str]]
    model_output: Optional[str] = None  # canned LLM output (deterministic runs)
    notes: str = ""


@dataclass
class CaseResult:
    case: EvalCase
    outcomes: dict[str, FieldOutcome]


@dataclass
class EvalReport:
    results: list[CaseResult] = field(default_factory=list)

    def count(self, outcome: FieldOutcome) -> int:
        return sum(
            1
            for result in self.results
            for value in result.outcomes.values()
            if value is outcome
        )

    @property
    def expected_present(self) -> int:
        return sum(
            1
            for result in self.results
            for name in EXTRACTABLE_FIELDS
            if result.case.expected.get(name)
        )

    @property
    def expected_correct(self) -> int:
        """Expected-present fields extracted correctly.

        Both-absent fields count as CORRECT in ``count()`` (nothing to
        extract, nothing invented), so they must not enter this numerator.
        """
        return sum(
            1
            for result in self.results
            for name in EXTRACTABLE_FIELDS
            if result.case.expected.get(name)
            and result.outcomes.get(name) is FieldOutcome.CORRECT
        )

    @property
    def correct_ratio(self) -> float:
        """Share of expected facts extracted correctly (1.0 if none expected).

        Fixed 2026-11-13: the old formula divided total CORRECT (which
        includes both-absent fields) by expected_present, so it could
        exceed 1.0 — the 9-case canned set gave 42 / 22 = 1.91, and a
        live run gave 41 / 22 = 1.86. The numerator is now only
        expected-present fields extracted correctly, so the ratio is
        always in [0, 1].
        """
        expected = self.expected_present
        if expected == 0:
            return 1.0
        return self.expected_correct / expected

    def summary(self) -> str:
        return (
            f"prompt_version={EXTRACTION_PROMPT_VERSION} "
            f"cases={len(self.results)} "
            f"correct={self.count(FieldOutcome.CORRECT)} "
            f"omissions={self.count(FieldOutcome.OMISSION)} "
            f"invented={self.count(FieldOutcome.INVENTED)} "
            f"wrong_value={self.count(FieldOutcome.WRONG_VALUE)}"
        )


def _normalize(value: str) -> str:
    return " ".join(value.split()).casefold()


def _outcome(expected: Optional[str], extracted: Optional[str]) -> FieldOutcome:
    if expected and extracted:
        if _normalize(expected) == _normalize(extracted):
            return FieldOutcome.CORRECT
        return FieldOutcome.WRONG_VALUE
    if expected and not extracted:
        return FieldOutcome.OMISSION
    if extracted and not expected:
        return FieldOutcome.INVENTED
    return FieldOutcome.CORRECT  # both absent: nothing to extract, nothing invented


def evaluate_cases(
    extractor: FactExtractor, cases: Sequence[EvalCase]
) -> EvalReport:
    report = EvalReport()
    for case in cases:
        extracted = extractor.extract(case.message)
        outcomes = {
            name: _outcome(case.expected.get(name), extracted.get(name))
            for name in EXTRACTABLE_FIELDS
        }
        report.results.append(CaseResult(case=case, outcomes=outcomes))
    return report


@dataclass
class DecisionResult:
    """One case's flow decision against the decision derived from its annotation."""

    case: EvalCase
    expected_type: ResponseType
    actual_type: ResponseType
    expected_text: str | None
    actual_text: str
    facts: dict[str, str]

    @property
    def matches(self) -> bool:
        """Type matches, and for a follow-up the question is the exact one
        for the first missing field. A proposal needs no exact text check:
        the type plus the merged facts are the decision."""
        if self.actual_type is not self.expected_type:
            return False
        if self.expected_text is not None:
            return self.actual_text == self.expected_text
        return bool(self.actual_text.strip())


@dataclass
class DecisionReport:
    results: list[DecisionResult] = field(default_factory=list)

    def count_matches(self) -> int:
        return sum(1 for result in self.results if result.matches)

    def summary(self) -> str:
        return (
            f"prompt_version={EXTRACTION_PROMPT_VERSION} "
            f"cases={len(self.results)} "
            f"decisions_match={self.count_matches()}"
        )


def evaluate_decisions(
    extractor: FactExtractor, cases: Sequence[EvalCase]
) -> DecisionReport:
    """Run each case through the real InterviewFlow from an empty state.

    The expected decision is derived from the case's annotated facts
    only, never from the extractor's output: all five required facts
    present -> ``proposal``; otherwise ``follow_up`` for the first
    missing field in ``REQUIRED_EXPERIENCE_FIELDS`` priority order.
    A mismatch therefore means the turn was either proposed too early
    (facts invented or a missing field overlooked) or asked the wrong
    follow-up question. ``facts`` is the flow's merged state after the
    turn, so a decision test can also assert that no fact was invented
    (for example, no ``job_title`` for "I led the payments team").
    """
    report = DecisionReport()
    for case in cases:
        flow = InterviewFlow(extractor)
        state = InterviewState()
        response = flow.handle_turn(state, case.message)
        missing = [
            name
            for name in REQUIRED_EXPERIENCE_FIELDS
            if not (case.expected.get(name) or "").strip()
        ]
        if not missing:
            expected_type = ResponseType.PROPOSAL
            expected_text = None
        else:
            expected_type = ResponseType.FOLLOW_UP
            # The expected question is in the language the flow locked
            # for this turn (English when the canned output carries no
            # detection, as in the existing cases).
            expected_text = follow_up_question(missing[0], state.language)
        report.results.append(
            DecisionResult(
                case=case,
                expected_type=expected_type,
                actual_type=response.type,
                expected_text=expected_text,
                actual_text=response.text,
                facts=dict(state.facts),
            )
        )
    return report
