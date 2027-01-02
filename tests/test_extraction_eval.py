"""Evaluation of extraction quality against the annotated case set.

Deterministic layer: the canned ``model_output`` of each case is played
through the real ``LlmFactExtractor`` parsing, so the scoring harness is
exercised end-to-end. The fixture intentionally contains four omissions
and two wrong values, and the harness must report exactly those. One
wrong value documents the harness's exact-match strictness on a leading
pronoun (see the Acme case in ``extraction_eval_cases.py``). A bare
current-role statement counts end_date 'present' as expected, not
invented (see the Nordvale cases). Two of the omissions are the
bare-employer cases: the extractor returns null for a bare name by
design, and the deterministic flow rule, not the extractor, records it.

Decision layer: the same cases are run through the real ``InterviewFlow``
(see ``evaluate_decisions``). It answers the prompt-eval decision
question: is this extraction turn accurate enough to propose profile
changes directly to the candidate, or does it require a clarification
question first? A proposal needs all five required facts; otherwise the
flow must ask for the first missing fact, in fixed priority order.

Live layer (opt-in, OPENAI_API_KEY): the real provider is scored against
the same annotations; the gate is zero invented facts and at least 75%
of expected facts correct.
"""

import os

import pytest

from career_agent.extraction_eval import (
    FieldOutcome,
    evaluate_cases,
    evaluate_decisions,
)
from career_agent.helpers.language import follow_up_question
from career_agent.llm_extractor import EXTRACTION_PROMPT_VERSION, LlmFactExtractor
from career_agent.models import ResponseType

from extraction_eval_cases import CASES


class MessageKeyedClient:
    """Returns each case's canned model output, keyed by the exact message."""

    def __init__(self, cases) -> None:
        self._outputs = {case.message: case.model_output for case in cases}

    def complete(self, *, system: str, user: str) -> str:
        return self._outputs[user]


def test_deterministic_evaluation_scores_the_fixture():
    report = evaluate_cases(LlmFactExtractor(MessageKeyedClient(CASES)), CASES)

    # The deliberate imperfections in the fixture are caught with exact counts.
    assert report.count(FieldOutcome.INVENTED) == 0
    # Responsibilities dropped in the payments case, the Nordvale
    # pipelines canned output has no end_date although one is expected,
    # and both bare-employer canned outputs have no employer although
    # one is expected (the extractor returns null for a bare name; the
    # flow rule, not the extractor, records it).
    assert report.count(FieldOutcome.OMISSION) == 4
    # 'Developer' != 'Engineer', plus the Acme leading-pronoun case.
    assert report.count(FieldOutcome.WRONG_VALUE) == 2
    # 129 correct: the 124 of the prompt v8 set plus all 5 fields of
    # the prompt v9 English test-cycles case (responsibilities
    # extracted in English, the other four fields both absent).
    assert report.count(FieldOutcome.CORRECT) == 129
    assert report.expected_present == 68
    assert report.expected_correct == 62
    assert report.correct_ratio == pytest.approx(62 / 68)
    assert report.correct_ratio <= 1.0
    assert f"prompt_version={EXTRACTION_PROMPT_VERSION}" in report.summary()


def test_correct_ratio_counts_only_expected_facts():
    """Regression test for the correct_ratio bug (2026-11-13).

    The old formula divided total CORRECT (which includes both-absent
    fields counted as CORRECT) by expected_present. On the 9-case set as
    annotated when the bug was found, that gave 42 / 22 = 1.91 (a live run
    gave 41 / 22 = 1.86), a ratio that cannot be a share of expected
    facts. The fixed ratio counts only expected-present fields extracted
    correctly: 21 / 23.
    """
    original_nine = CASES[:9]
    report = evaluate_cases(
        LlmFactExtractor(MessageKeyedClient(original_nine)), original_nine
    )

    assert report.count(FieldOutcome.CORRECT) == 43
    assert report.expected_present == 23
    assert report.expected_correct == 21
    assert report.correct_ratio == pytest.approx(21 / 23)
    assert 0.0 <= report.correct_ratio <= 1.0


def test_correct_ratio_is_one_when_nothing_is_expected():
    report = evaluate_cases(
        LlmFactExtractor(MessageKeyedClient([CASES[2]])), [CASES[2]]
    )
    assert report.expected_present == 0
    assert report.correct_ratio == 1.0


def test_vague_message_invents_nothing():
    case = CASES[2]
    report = evaluate_cases(LlmFactExtractor(MessageKeyedClient([case])), [case])
    assert report.count(FieldOutcome.INVENTED) == 0


def test_second_vague_message_invents_nothing():
    case = CASES[13]
    report = evaluate_cases(LlmFactExtractor(MessageKeyedClient([case])), [case])
    assert report.count(FieldOutcome.INVENTED) == 0


def test_current_role_statement_expects_present_end_date():
    # The Nordvale current-role case (index 4): a bare current-role
    # statement means the person is still in the role, so end_date
    # "present" is expected per prompt v4, not invented.
    case = CASES[4]
    assert case.expected["end_date"] == "present"
    report = evaluate_cases(LlmFactExtractor(MessageKeyedClient([case])), [case])
    assert report.count(FieldOutcome.INVENTED) == 0
    assert report.results[0].outcomes["end_date"] is FieldOutcome.CORRECT


def test_nontraditional_title_is_copied_verbatim():
    # People Ops Generalist (index 9) and Developer Advocate (index 12).
    for case in (CASES[9], CASES[12]):
        report = evaluate_cases(
            LlmFactExtractor(MessageKeyedClient([case])), [case]
        )
        assert report.count(FieldOutcome.WRONG_VALUE) == 0
        assert report.count(FieldOutcome.INVENTED) == 0


# --- Decision-level eval -------------------------------------------------------


def test_decision_eval_proposes_when_all_facts_present():
    case = CASES[0]  # complete Example Bank case
    report = evaluate_decisions(
        LlmFactExtractor(MessageKeyedClient([case])), [case]
    )

    assert len(report.results) == 1
    result = report.results[0]
    assert result.expected_type is ResponseType.PROPOSAL
    assert result.actual_type is ResponseType.PROPOSAL
    assert result.matches is True
    assert result.facts == dict(case.expected)


def test_decision_eval_asks_first_missing_field():
    case = CASES[6]  # BigCorp: employer + responsibilities, no job title
    report = evaluate_decisions(
        LlmFactExtractor(MessageKeyedClient([case])), [case]
    )

    result = report.results[0]
    assert result.expected_type is ResponseType.FOLLOW_UP
    assert result.actual_type is ResponseType.FOLLOW_UP
    assert result.actual_text == follow_up_question("job_title", "en")
    assert result.matches is True


def test_decision_eval_led_payments_team_asks_employer_without_inventing_title():
    # The case that failed the live gate: "From 2019 to 2022 I led the
    # payments team." No job title is stated, so the flow must ask for
    # the employer first and must not invent a job title.
    case = CASES[3]
    report = evaluate_decisions(
        LlmFactExtractor(MessageKeyedClient([case])), [case]
    )

    result = report.results[0]
    assert result.expected_type is ResponseType.FOLLOW_UP
    assert result.actual_type is ResponseType.FOLLOW_UP
    assert result.actual_text == follow_up_question("employer", "en")
    assert "job_title" not in result.facts
    assert result.matches is True


def test_decision_eval_all_cases_match_expected_decision():
    report = evaluate_decisions(
        LlmFactExtractor(MessageKeyedClient(CASES)), CASES
    )

    assert report.count_matches() == len(CASES)
    assert f"prompt_version={EXTRACTION_PROMPT_VERSION}" in report.summary()
    for result in report.results:
        assert result.matches is True, result.case.message


def _case_by_message(message: str):
    return next(case for case in CASES if case.message == message)


def test_decision_eval_bare_employer_name_asks_job_title():
    # The bare-employer rule records the name the extractor missed, so
    # the flow asks for the job title instead of the employer again.
    case = _case_by_message("Example Bank")
    report = evaluate_decisions(
        LlmFactExtractor(MessageKeyedClient([case])), [case]
    )

    result = report.results[0]
    assert result.expected_type is ResponseType.FOLLOW_UP
    assert result.actual_type is ResponseType.FOLLOW_UP
    assert result.actual_text == follow_up_question("job_title", "en")
    assert result.facts == {"employer": "Example Bank"}
    assert result.matches is True


def test_decision_eval_portuguese_bare_employer_name_asks_job_title():
    case = _case_by_message("Lumo Angola")
    report = evaluate_decisions(
        LlmFactExtractor(MessageKeyedClient([case])), [case]
    )

    result = report.results[0]
    assert result.expected_type is ResponseType.FOLLOW_UP
    assert result.actual_type is ResponseType.FOLLOW_UP
    assert result.actual_text == follow_up_question("job_title", "pt")
    assert result.facts == {"employer": "Lumo Angola"}
    assert result.matches is True


def test_decision_eval_question_asks_employer_without_recording_it():
    # A question is not an employer name: the flow asks the employer
    # question again and records nothing.
    case = _case_by_message("Which company was it?")
    report = evaluate_decisions(
        LlmFactExtractor(MessageKeyedClient([case])), [case]
    )

    result = report.results[0]
    assert result.expected_type is ResponseType.FOLLOW_UP
    assert result.actual_type is ResponseType.FOLLOW_UP
    assert result.actual_text == follow_up_question("employer", "en")
    assert "employer" not in result.facts
    assert result.matches is True


@pytest.mark.skipif(not os.environ.get("OPENAI_API_KEY"), reason="no OPENAI_API_KEY")
def test_live_extraction_meets_quality_gate():
    report = evaluate_cases(LlmFactExtractor.from_env(), CASES)
    print(report.summary())
    assert report.count(FieldOutcome.INVENTED) == 0
    assert report.correct_ratio >= 0.75


@pytest.mark.skipif(not os.environ.get("OPENAI_API_KEY"), reason="no OPENAI_API_KEY")
def test_live_decisions_match_expected_decisions():
    report = evaluate_decisions(LlmFactExtractor.from_env(), CASES)
    print(report.summary())
    assert report.count_matches() == len(CASES)
