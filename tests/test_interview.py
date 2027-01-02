"""Tests for the deterministic interview flow (interview.py).

Evidence required by the task:
- The flow asks a follow-up question when essential data is missing.
- A proposal is created only when the information is sufficient.

The control logic is Python: a fake extractor stands in for the future LLM
extractor, and the flow's decisions must not depend on it.
"""

import pytest

from career_agent.helpers.language import (
    DEFAULT_LANGUAGE,
    flow_text,
    follow_up_question,
    normalize_language,
)
from career_agent.interview import ExtractionError, InterviewFlow, NullFactExtractor
from career_agent.state import InterviewState, InterviewStatus
from career_agent.models import ConfirmationStatus, ResponseType


class FakeExtractor:
    """Returns canned candidate facts per message, like an LLM would."""

    def __init__(self, *turns: dict[str, str]) -> None:
        self._turns = list(turns)

    def extract(self, message: str) -> dict[str, str]:
        return self._turns.pop(0) if self._turns else {}


class RecordingExtractor:
    """Records every message it is asked to extract, like FakeExtractor."""

    def __init__(self, *turns: dict[str, str]) -> None:
        self._turns = list(turns)
        self.calls: list[str] = []

    def extract(self, message: str) -> dict[str, str]:
        self.calls.append(message)
        return self._turns.pop(0) if self._turns else {}


class FailingExtractor:
    """Always fails, like a provider that is down."""

    def extract(self, message: str) -> dict[str, str]:
        raise ExtractionError("provider unavailable")


COMPLETE = {
    "employer": "Example Bank",
    "job_title": "Software Engineer",
    "start_date": "Jan 2021",
    "end_date": "Dec 2023",
    "responsibilities": "Built a data analytics platform used by 100+ branches.",
}


# --- Follow-up when data is missing -----------------------------------------


def test_asks_follow_up_when_nothing_collected_yet():
    flow = InterviewFlow(NullFactExtractor())
    state = InterviewState()

    response = flow.handle_turn(state, "I worked as a software engineer.")

    assert response.type is ResponseType.FOLLOW_UP
    assert response.proposal is None
    assert response.text == follow_up_question("employer", "en")
    assert state.status is InterviewStatus.IN_PROGRESS


@pytest.mark.parametrize(
    "missing_field",
    ["employer", "job_title", "start_date", "end_date", "responsibilities"],
)
def test_asks_follow_up_for_each_missing_required_field(missing_field):
    facts = {k: v for k, v in COMPLETE.items() if k != missing_field}
    flow = InterviewFlow(FakeExtractor(facts))
    state = InterviewState()

    response = flow.handle_turn(state, "some experience")

    assert response.type is ResponseType.FOLLOW_UP
    assert response.text == follow_up_question(missing_field, "en")
    assert response.proposal is None  # never proposes on incomplete data
    assert state.status is InterviewStatus.IN_PROGRESS


def test_blank_extracted_values_count_as_missing():
    flow = InterviewFlow(FakeExtractor({"employer": "   ", "job_title": "Engineer"}))
    state = InterviewState()

    response = flow.handle_turn(state, "something")

    assert response.type is ResponseType.FOLLOW_UP
    assert response.text == follow_up_question("employer", "en")


# --- "Present" end date: still in the role -----------------------------------

_PARTIAL_FACTS = {
    "employer": "Example Bank",
    "job_title": "Software Engineer",
    "start_date": "Jan 2021",
}


def test_present_answer_records_end_date_and_moves_on():
    state = InterviewState(facts=dict(_PARTIAL_FACTS))
    # The extractor finds nothing in "present" (no question context),
    # exactly like the LLM did in production.
    flow = InterviewFlow(FakeExtractor({}))

    response = flow.handle_turn(state, "present")

    assert state.facts["end_date"] == "present"
    assert response.type is ResponseType.FOLLOW_UP
    assert response.text == follow_up_question("responsibilities", "en")
    assert state.status is InterviewStatus.IN_PROGRESS


@pytest.mark.parametrize(
    "answer",
    [
        "Present.",
        "still working there",
        "i still work there",
        "Im still working there",
        "i'm still working there",
        "still in it",
        "currently working there",
    ],
)
def test_still_in_role_phrase_records_present_end_date(answer):
    state = InterviewState(facts=dict(_PARTIAL_FACTS))
    flow = InterviewFlow(FakeExtractor({}))

    response = flow.handle_turn(state, answer)

    assert state.facts["end_date"] == "present"
    assert response.type is ResponseType.FOLLOW_UP
    assert response.text == follow_up_question("responsibilities", "en")


def test_present_answer_as_last_missing_fact_proposes():
    state = InterviewState(
        facts={
            **_PARTIAL_FACTS,
            "responsibilities": "Built a data analytics platform.",
        }
    )
    flow = InterviewFlow(FakeExtractor({}))

    response = flow.handle_turn(state, "present")

    assert response.type is ResponseType.PROPOSAL
    assert response.proposal is not None
    assert "present" in response.proposal.value
    assert state.status is InterviewStatus.AWAITING_CONFIRMATION


def test_present_answer_ignored_when_end_date_is_not_the_question():
    # "present" as the first message answers nothing the flow asked:
    # the employer is the first missing fact, so end_date must stay empty.
    flow = InterviewFlow(FakeExtractor({}))
    state = InterviewState()

    response = flow.handle_turn(state, "present")

    assert "end_date" not in state.facts
    assert response.type is ResponseType.FOLLOW_UP
    assert response.text == follow_up_question("employer", "en")


# --- Bare date answer: the start/end-date loop -------------------------------
#
# The owner's live test (2026-11-17): the agent asked "When did you start
# in that role?" three times after "December 2022." and then "12/2022".
# The extractor sees no question context, so a bare date is ambiguous
# between start and end date and extracts to nothing.

_START_DATE_FACTS = {
    "employer": "Example Bank",
    "job_title": "Software Engineer",
}

_END_DATE_FACTS = {
    **_START_DATE_FACTS,
    "start_date": "Jan 2021",
}


def test_bare_date_answer_records_start_date_and_moves_on():
    state = InterviewState(facts=dict(_START_DATE_FACTS))
    # The extractor finds nothing in a bare date (no question context),
    # exactly like the LLM did in production.
    flow = InterviewFlow(FakeExtractor({}))

    response = flow.handle_turn(state, "December 2022.")

    assert state.facts["start_date"] == "December 2022"
    assert response.type is ResponseType.FOLLOW_UP
    assert response.text == follow_up_question("end_date", "en")
    assert state.status is InterviewStatus.IN_PROGRESS


@pytest.mark.parametrize(
    "answer",
    [
        "December 2022.",
        "12/2022",
        "2022-12",
        "Dec 2022",
        "2022-12-15",
        "15/12/2022",
        "December 15, 2022",
        "15 December 2022",
    ],
)
def test_bare_date_shapes_record_start_date(answer):
    state = InterviewState(facts=dict(_START_DATE_FACTS))
    flow = InterviewFlow(FakeExtractor({}))

    response = flow.handle_turn(state, answer)

    assert "start_date" in state.facts
    assert response.type is ResponseType.FOLLOW_UP
    assert response.text == follow_up_question("end_date", "en")


def test_bare_date_answer_records_end_date_when_it_is_the_question():
    state = InterviewState(facts=dict(_END_DATE_FACTS))
    flow = InterviewFlow(FakeExtractor({}))

    response = flow.handle_turn(state, "June 2024")

    assert state.facts["end_date"] == "June 2024"
    assert response.type is ResponseType.FOLLOW_UP
    assert response.text == follow_up_question("responsibilities", "en")


def test_bare_date_answer_as_last_missing_fact_proposes():
    state = InterviewState(
        facts={
            **_END_DATE_FACTS,
            "responsibilities": "Built a data analytics platform.",
        }
    )
    flow = InterviewFlow(FakeExtractor({}))

    response = flow.handle_turn(state, "June 2024")

    assert response.type is ResponseType.PROPOSAL
    assert response.proposal is not None
    assert "June 2024" in response.proposal.value
    assert state.status is InterviewStatus.AWAITING_CONFIRMATION


def test_bare_date_answer_ignored_when_a_date_is_not_the_question():
    # A bare date as the first message answers nothing the flow asked:
    # the employer is the first missing fact, so no date is recorded.
    flow = InterviewFlow(FakeExtractor({}))
    state = InterviewState()

    response = flow.handle_turn(state, "December 2022")

    assert "start_date" not in state.facts
    assert "end_date" not in state.facts
    assert response.type is ResponseType.FOLLOW_UP
    assert response.text == follow_up_question("employer", "en")


def test_longer_message_with_a_date_is_not_a_bare_date_answer():
    # "I started in December 2022" is not a whole-message bare date,
    # so the deterministic rule does not fire; the extractor owns it.
    state = InterviewState(facts=dict(_START_DATE_FACTS))
    flow = InterviewFlow(FakeExtractor({}))

    response = flow.handle_turn(state, "I started in December 2022")

    assert "start_date" not in state.facts
    assert response.type is ResponseType.FOLLOW_UP
    assert response.text == follow_up_question("start_date", "en")


@pytest.mark.parametrize(
    "answer",
    [
        "13/2022",  # month 13 does not exist
        "December 22",  # two-digit year, not a full date
        "2022",  # a year alone is not a date answer
        "December",  # a month alone is not a date answer
    ],
)
def test_invalid_or_partial_dates_are_not_recorded(answer):
    state = InterviewState(facts=dict(_START_DATE_FACTS))
    flow = InterviewFlow(FakeExtractor({}))

    response = flow.handle_turn(state, answer)

    assert "start_date" not in state.facts
    assert response.type is ResponseType.FOLLOW_UP
    assert response.text == follow_up_question("start_date", "en")


def test_present_answer_still_records_end_date_after_bare_date_rule():
    # The bare-date rule runs after the present rule and must not
    # swallow a still-in-role answer.
    state = InterviewState(facts=dict(_END_DATE_FACTS))
    flow = InterviewFlow(FakeExtractor({}))

    response = flow.handle_turn(state, "present")

    assert state.facts["end_date"] == "present"
    assert response.type is ResponseType.FOLLOW_UP
    assert response.text == follow_up_question("responsibilities", "en")



# --- Invented end date: one start date must not satisfy end_date ----------
#
# The owner's live test (2026-12-28): guided interview, they gave the start
# date "april 2021", the coach never asked when the role ended, and the
# proposal contained "april 2021" as the end date too. The deterministic
# helpers keyed off the missing fields after the extraction merge, so
# when the extractor assigned the bare date to start_date, the first
# missing field became end_date and the bare-date rule recorded the
# same message again as the end date. One stated date is one fact.

_COMPLETE_EXCEPT_DATES = {
    **_START_DATE_FACTS,
    "responsibilities": "Built a data analytics platform.",
}


def test_bare_start_date_extracted_as_start_still_asks_end_date():
    state = InterviewState(facts=dict(_COMPLETE_EXCEPT_DATES))
    # The extractor assigns the bare date to start_date this time
    # (it has no question context, so either assignment is possible).
    flow = InterviewFlow(FakeExtractor({"start_date": "april 2021"}))

    response = flow.handle_turn(state, "april 2021")

    assert state.facts["start_date"] == "April 2021"
    assert "end_date" not in state.facts
    assert response.type is ResponseType.FOLLOW_UP
    assert response.text == follow_up_question("end_date", "en")
    assert response.proposal is None


def test_bare_start_date_alone_does_not_satisfy_end_date():
    state = InterviewState(facts=dict(_COMPLETE_EXCEPT_DATES))
    flow = InterviewFlow(FakeExtractor({}))

    response = flow.handle_turn(state, "april 2021")

    assert state.facts["start_date"] == "April 2021"
    assert "end_date" not in state.facts
    assert response.type is ResponseType.FOLLOW_UP
    assert response.text == follow_up_question("end_date", "en")
    assert response.proposal is None


def test_single_date_extracted_as_both_dates_does_not_invent_end_date():
    state = InterviewState(facts=dict(_COMPLETE_EXCEPT_DATES))
    # The extractor copies the one stated date into both fields.
    flow = InterviewFlow(
        FakeExtractor({"start_date": "april 2021", "end_date": "april 2021"})
    )

    response = flow.handle_turn(state, "april 2021")

    assert state.facts["start_date"] == "April 2021"
    assert "end_date" not in state.facts
    assert response.type is ResponseType.FOLLOW_UP
    assert response.text == follow_up_question("end_date", "en")
    assert response.proposal is None


def test_stated_start_date_then_present_end_date_proposes():
    state = InterviewState(facts=dict(_COMPLETE_EXCEPT_DATES))
    flow = InterviewFlow(FakeExtractor({"start_date": "april 2021"}, {}))

    first = flow.handle_turn(state, "april 2021")
    assert first.text == follow_up_question("end_date", "en")

    response = flow.handle_turn(state, "present")

    assert state.facts["end_date"] == "present"
    assert response.type is ResponseType.PROPOSAL
    assert response.proposal is not None
    assert "April 2021 - present" in response.proposal.value


def test_same_start_and_end_date_stated_twice_proposes():
    # A role that started and ended in the same month is legitimate
    # when the user states both dates.
    state = InterviewState(facts=dict(_COMPLETE_EXCEPT_DATES))
    flow = InterviewFlow(
        FakeExtractor({"start_date": "April 2021", "end_date": "April 2021"})
    )

    response = flow.handle_turn(state, "April 2021 to April 2021")

    assert state.facts["start_date"] == "April 2021"
    assert state.facts["end_date"] == "April 2021"
    assert response.type is ResponseType.PROPOSAL


# --- Bare date answer in Portuguese -------------------------------------------


@pytest.mark.parametrize(
    "answer",
    [
        "março de 2022",
        "marco de 2022",
        "dezembro de 2022",
        "15 de dezembro de 2022",
        "15 dezembro 2022",
    ],
)
def test_portuguese_bare_date_records_start_date(answer):
    state = InterviewState(facts=dict(_START_DATE_FACTS), language="pt")
    flow = InterviewFlow(FakeExtractor({}))

    response = flow.handle_turn(state, answer)

    assert "start_date" in state.facts
    assert state.language == "pt"
    assert response.type is ResponseType.FOLLOW_UP
    assert response.text == follow_up_question("end_date", "pt")


# --- Bare date casing: stored dates keep a proper-case month ---------------
#
# The owner's live test (2026-12-28): they typed "April 2021" and
# "June 2022" and both were saved lowercase, visible in the resume
# preview. Matching lowercases the message; the stored value must not.


@pytest.mark.parametrize(
    "answer,expected",
    [
        ("April 2021", "April 2021"),
        ("april 2021", "April 2021"),
        ("04/2021", "April 2021"),
    ],
)
def test_bare_start_date_keeps_proper_case_month(answer, expected):
    state = InterviewState(facts=dict(_START_DATE_FACTS))
    flow = InterviewFlow(FakeExtractor({}))

    flow.handle_turn(state, answer)

    assert state.facts["start_date"] == expected


@pytest.mark.parametrize(
    "answer,expected",
    [
        ("June 2022", "June 2022"),
        ("june 2022", "June 2022"),
        ("present", "present"),
    ],
)
def test_bare_end_date_keeps_proper_case_month(answer, expected):
    state = InterviewState(facts=dict(_END_DATE_FACTS))
    flow = InterviewFlow(FakeExtractor({}))

    flow.handle_turn(state, answer)

    assert state.facts["end_date"] == expected


@pytest.mark.parametrize(
    "answer,expected",
    [
        ("abril de 2021", "Abril de 2021"),
        ("junho de 2022", "Junho de 2022"),
        ("março de 2022", "Março de 2022"),
    ],
)
def test_portuguese_bare_date_keeps_proper_case_month(answer, expected):
    state = InterviewState(facts=dict(_START_DATE_FACTS), language="pt")
    flow = InterviewFlow(FakeExtractor({}))

    flow.handle_turn(state, answer)

    assert state.facts["start_date"] == expected


# --- Bare employer answer: the employer loop -------------------------------
#
# The owner's live test (2026-11-17): the agent asked "Which company or
# organisation was this experience at?" six times after "Example Bank";
# the full sentence "This experience was at Example Bank." worked at
# once. The extractor sees no question context, so a bare name extracts
# to nothing and the flow re-asks missing[0] forever.


def test_bare_employer_answer_records_employer_and_moves_on():
    flow = InterviewFlow(FakeExtractor({}))
    state = InterviewState()

    response = flow.handle_turn(state, "Example Bank")

    assert state.facts["employer"] == "Example Bank"
    assert response.type is ResponseType.FOLLOW_UP
    assert response.text == follow_up_question("job_title", "en")
    assert state.status is InterviewStatus.IN_PROGRESS


@pytest.mark.parametrize(
    "answer",
    [
        "Example Bank.",
        "Nordvale",
        "Horizonte Atlântico",
        "Banco Horizonte Atlântico",
        "Lumo Angola",
        "Acme Corp",
        "Lumen Labs",
        "Johnson & Johnson",
        "Banco de Angola",
        "lumo angola",
    ],
)
def test_bare_employer_names_record_employer(answer):
    flow = InterviewFlow(FakeExtractor({}))
    state = InterviewState()

    response = flow.handle_turn(state, answer)

    assert state.facts["employer"] == answer.rstrip(".")
    assert response.type is ResponseType.FOLLOW_UP
    assert response.text == follow_up_question("job_title", "en")


def test_bare_employer_answer_as_last_missing_fact_proposes():
    state = InterviewState(
        facts={
            "job_title": "Software Engineer",
            "start_date": "Jan 2021",
            "end_date": "Dec 2023",
            "responsibilities": "Built a data analytics platform.",
        }
    )
    flow = InterviewFlow(FakeExtractor({}))

    response = flow.handle_turn(state, "Example Bank")

    assert response.type is ResponseType.PROPOSAL
    assert response.proposal is not None
    assert "Example Bank" in response.proposal.value
    assert state.status is InterviewStatus.AWAITING_CONFIRMATION


def test_bare_employer_answer_ignored_when_employer_is_not_the_question():
    # "Example Bank" while the job title is the question answers nothing
    # the flow asked: the recorded employer must stay untouched.
    state = InterviewState(facts={"employer": "Other Corp"})
    flow = InterviewFlow(FakeExtractor({}))

    response = flow.handle_turn(state, "Example Bank")

    assert state.facts["employer"] == "Other Corp"
    assert response.type is ResponseType.FOLLOW_UP
    assert response.text == follow_up_question("job_title", "en")


@pytest.mark.parametrize(
    "answer",
    [
        "This experience was at Example Bank.",
        "I worked at Example Bank",
    ],
)
def test_sentence_is_not_a_bare_employer_answer(answer):
    # A sentence that names the employer is the extractor's job, not
    # the deterministic rule's: with a null extraction nothing is
    # recorded and the flow asks the employer question again once.
    flow = InterviewFlow(FakeExtractor({}))
    state = InterviewState()

    response = flow.handle_turn(state, answer)

    assert "employer" not in state.facts
    assert response.type is ResponseType.FOLLOW_UP
    assert response.text == follow_up_question("employer", "en")


@pytest.mark.parametrize(
    "answer",
    [
        "Which company was it?",
        "Example Bank?",
    ],
)
def test_question_is_not_a_bare_employer_answer(answer):
    flow = InterviewFlow(FakeExtractor({}))
    state = InterviewState()

    response = flow.handle_turn(state, answer)

    assert "employer" not in state.facts
    assert response.type is ResponseType.FOLLOW_UP
    assert response.text == follow_up_question("employer", "en")


@pytest.mark.parametrize(
    "answer",
    [
        "December 2022",
        "12/2022",
        "2022",
        "December",
    ],
)
def test_bare_date_is_not_recorded_as_employer(answer):
    # A bare date as the first message answers nothing the flow asked:
    # the employer is the first missing fact, so no date is recorded
    # as an employer name.
    flow = InterviewFlow(FakeExtractor({}))
    state = InterviewState()

    response = flow.handle_turn(state, answer)

    assert "employer" not in state.facts
    assert response.type is ResponseType.FOLLOW_UP
    assert response.text == follow_up_question("employer", "en")


def test_present_answer_is_not_recorded_as_employer():
    flow = InterviewFlow(FakeExtractor({}))
    state = InterviewState()

    response = flow.handle_turn(state, "present")

    assert "employer" not in state.facts
    assert "end_date" not in state.facts
    assert response.type is ResponseType.FOLLOW_UP
    assert response.text == follow_up_question("employer", "en")


@pytest.mark.parametrize(
    "answer",
    [
        "Software Engineer",
        "Data Engineer",
        "Backend Developer",
    ],
)
def test_job_title_is_not_recorded_as_employer(answer):
    flow = InterviewFlow(FakeExtractor({}))
    state = InterviewState()

    response = flow.handle_turn(state, answer)

    assert "employer" not in state.facts
    assert response.type is ResponseType.FOLLOW_UP
    assert response.text == follow_up_question("employer", "en")


def test_bare_employer_rule_does_not_break_present_rule():
    # The employer rule runs after the present rule and must not
    # swallow a still-in-role answer.
    state = InterviewState(facts=dict(_END_DATE_FACTS))
    flow = InterviewFlow(FakeExtractor({}))

    response = flow.handle_turn(state, "present")

    assert state.facts["end_date"] == "present"
    assert state.facts["employer"] == "Example Bank"
    assert response.type is ResponseType.FOLLOW_UP
    assert response.text == follow_up_question("responsibilities", "en")


def test_bare_employer_rule_does_not_break_bare_date_rule():
    # The employer rule runs after the bare-date rule and must not
    # swallow a bare-date answer when a date is the question.
    state = InterviewState(facts=dict(_START_DATE_FACTS))
    flow = InterviewFlow(FakeExtractor({}))

    response = flow.handle_turn(state, "December 2022")

    assert state.facts["start_date"] == "December 2022"
    assert response.type is ResponseType.FOLLOW_UP
    assert response.text == follow_up_question("end_date", "en")


# --- Bare employer answer in Portuguese --------------------------------------


@pytest.mark.parametrize(
    "answer",
    [
        "Lumo Angola",
        "Banco Horizonte Atlântico",
        "Banco de Angola",
    ],
)
def test_portuguese_bare_employer_records_employer(answer):
    state = InterviewState(language="pt")
    flow = InterviewFlow(FakeExtractor({}))

    response = flow.handle_turn(state, answer)

    assert state.facts["employer"] == answer
    assert state.language == "pt"
    assert response.type is ResponseType.FOLLOW_UP
    assert response.text == follow_up_question("job_title", "pt")


@pytest.mark.parametrize(
    "answer",
    [
        "Trabalhei na Example Bank",
        "Em que empresa foi?",
    ],
)
def test_portuguese_sentence_or_question_is_not_a_bare_employer_answer(answer):
    state = InterviewState(language="pt")
    flow = InterviewFlow(FakeExtractor({}))

    response = flow.handle_turn(state, answer)

    assert "employer" not in state.facts
    assert state.language == "pt"
    assert response.type is ResponseType.FOLLOW_UP
    assert response.text == follow_up_question("employer", "pt")


# --- Proposal only when information is sufficient ----------------------------


def test_proposes_only_when_information_is_sufficient():
    flow = InterviewFlow(FakeExtractor(COMPLETE))
    state = InterviewState()

    response = flow.handle_turn(state, "full experience description")

    assert response.type is ResponseType.PROPOSAL
    assert response.proposal is not None
    assert response.proposal.confirmation_status is ConfirmationStatus.PENDING
    assert "Software Engineer at Example Bank" in response.proposal.value
    assert state.status is InterviewStatus.AWAITING_CONFIRMATION


def test_bullet_responsibilities_survive_into_proposal_value():
    # Prompt v5 returns responsibilities as bullet lines; the proposal
    # display string carries them through unchanged, with no rewording
    # or flattening by the flow.
    bullets = (
        "- Built a data analytics platform used by 100+ branches.\n"
        "- Led the payments team."
    )
    flow = InterviewFlow(FakeExtractor({**COMPLETE, "responsibilities": bullets}))
    state = InterviewState()

    response = flow.handle_turn(state, "full experience description")

    assert response.type is ResponseType.PROPOSAL
    assert response.proposal is not None
    assert bullets in response.proposal.value
    assert response.proposal.value.endswith(bullets)


def test_facts_accumulate_across_turns_before_proposing():
    flow = InterviewFlow(
        FakeExtractor(
            {"employer": "Example Bank", "job_title": "Software Engineer"},
            {"start_date": "Jan 2021", "end_date": "Dec 2023"},
            {"responsibilities": "Built a data analytics platform."},
        )
    )
    state = InterviewState()

    first = flow.handle_turn(state, "I was a Software Engineer at Example Bank.")
    assert first.type is ResponseType.FOLLOW_UP
    assert first.proposal is None

    second = flow.handle_turn(state, "From Jan 2021 to Dec 2023.")
    assert second.type is ResponseType.FOLLOW_UP
    assert second.proposal is None

    third = flow.handle_turn(state, "I built a data analytics platform.")
    assert third.type is ResponseType.PROPOSAL
    assert third.proposal is not None
    assert third.proposal.confirmation_status is ConfirmationStatus.PENDING
    assert state.status is InterviewStatus.AWAITING_CONFIRMATION


# --- Lifecycle: no duplicate proposals ---------------------------------------


def test_no_duplicate_proposal_while_awaiting_confirmation():
    flow = InterviewFlow(FakeExtractor(COMPLETE, COMPLETE))
    state = InterviewState()

    first = flow.handle_turn(state, "full experience description")
    assert first.type is ResponseType.PROPOSAL
    pending = state.pending_proposal
    assert pending is not None

    second = flow.handle_turn(state, "same experience again")
    assert second.type is ResponseType.MESSAGE
    assert second.proposal is None  # no second proposal is created
    assert state.pending_proposal is pending  # the original one is untouched
    assert state.status is InterviewStatus.AWAITING_CONFIRMATION


def test_turns_after_proposal_do_not_modify_facts():
    flow = InterviewFlow(FakeExtractor(COMPLETE, {"employer": "Other Corp"}))
    state = InterviewState()
    flow.handle_turn(state, "full experience description")
    facts_before = dict(state.facts)

    flow.handle_turn(state, "actually it was Other Corp")

    assert state.facts == facts_before


# --- Closed and awaiting-confirmation states never extract -------------------


@pytest.mark.parametrize(
    "status", [InterviewStatus.COMPLETED, InterviewStatus.CANCELLED]
)
def test_closed_interview_returns_without_extracting(status):
    extractor = RecordingExtractor(COMPLETE)
    flow = InterviewFlow(extractor)
    state = InterviewState(status=status, facts=dict(COMPLETE), language="pt")

    response = flow.handle_turn(state, "more info")

    assert extractor.calls == []  # the extractor is never asked
    assert response.type is ResponseType.MESSAGE
    assert response.text == flow_text("closed", "pt")
    assert response.proposal is None
    assert state.facts == COMPLETE
    assert state.status is status


def test_awaiting_confirmation_returns_without_extracting():
    extractor = RecordingExtractor(COMPLETE, {"employer": "Other Corp"})
    flow = InterviewFlow(extractor)
    state = InterviewState()

    first = flow.handle_turn(state, "full experience description")
    assert first.type is ResponseType.PROPOSAL
    assert len(extractor.calls) == 1

    second = flow.handle_turn(state, "actually it was Other Corp")
    assert len(extractor.calls) == 1  # the extractor is not asked again
    assert second.type is ResponseType.MESSAGE
    assert second.text == flow_text("awaiting_confirmation", "en")
    assert second.proposal is None
    assert state.facts["employer"] == "Example Bank"
    assert state.status is InterviewStatus.AWAITING_CONFIRMATION


# --- Extraction failure merges nothing and changes nothing -------------------


def test_extraction_failure_merges_nothing_and_keeps_the_language():
    flow = InterviewFlow(FailingExtractor())
    state = InterviewState(facts={"employer": "Example Bank"}, language="pt")

    response = flow.handle_turn(state, "I worked at Example Bank.")

    assert response.type is ResponseType.MESSAGE
    assert response.text == flow_text("extraction_failure", "pt")
    assert response.proposal is None
    assert state.facts == {"employer": "Example Bank"}
    assert state.language == "pt"
    assert state.status is InterviewStatus.NOT_STARTED
    assert state.pending_proposal is None


def test_extraction_failure_on_a_fresh_state_locks_no_language():
    flow = InterviewFlow(FailingExtractor())
    state = InterviewState()

    response = flow.handle_turn(state, "something")

    assert response.type is ResponseType.MESSAGE
    assert response.text == flow_text("extraction_failure", "en")
    assert state.language is None
    assert state.facts == {}
    assert state.status is InterviewStatus.NOT_STARTED


# --- Extractor output is validated -------------------------------------------


def test_unknown_extracted_fields_are_not_stored():
    flow = InterviewFlow(
        FakeExtractor({"employer": "Example Bank", "salary": "100k", "secret": "x"})
    )
    state = InterviewState()

    flow.handle_turn(state, "I worked at Example Bank.")

    assert state.facts == {"employer": "Example Bank"}


def test_non_string_extracted_values_are_ignored():
    flow = InterviewFlow(FakeExtractor({"employer": 123, "job_title": None}))
    state = InterviewState()

    response = flow.handle_turn(state, "something")

    assert state.facts == {}
    assert response.type is ResponseType.FOLLOW_UP
    assert response.text == follow_up_question("employer", "en")


# --- Cross-turn context: later nulls never erase earlier facts -----------------


def test_later_turn_nulls_do_not_erase_earlier_facts():
    """Turn 2's extraction finds nothing new; turn 1's facts must survive."""
    flow = InterviewFlow(
        FakeExtractor(
            {"employer": "Example Bank", "job_title": "Software Engineer"},
            {},  # extractor returns nulls -> empty map, like ExtractedFacts does
            {"start_date": "Jan 2021", "end_date": "Dec 2023", "responsibilities": "Built things."},
        )
    )
    state = InterviewState()

    flow.handle_turn(state, "Engineer at Example Bank.")
    assert state.facts["employer"] == "Example Bank"

    flow.handle_turn(state, "Not sure what else to add.")  # no new facts
    assert state.facts["employer"] == "Example Bank"
    assert state.facts["job_title"] == "Software Engineer"

    final = flow.handle_turn(state, "Jan 2021 to Dec 2023, built things.")
    assert final.type is ResponseType.PROPOSAL
    assert "Example Bank" in final.proposal.value


def test_null_and_blank_values_in_extraction_never_erase_facts():
    """Even a raw extractor map with explicit nulls/blanks must not erase."""

    class NullishExtractor:
        def __init__(self) -> None:
            self._turn = 0

        def extract(self, message: str) -> dict:
            self._turn += 1
            if self._turn == 1:
                return {"employer": "Example Bank"}
            return {"employer": None, "job_title": "   "}

    flow = InterviewFlow(NullishExtractor())
    state = InterviewState()

    flow.handle_turn(state, "turn 1")
    flow.handle_turn(state, "turn 2")

    assert state.facts == {"employer": "Example Bank"}


# --- Interview language: detected once, locked for the session ----------------

_PT_TURNS = (
    {"job_title": "Recursos humanos", "language": "pt"},
    {"employer": "Lumo Angola"},
    {"start_date": "novembro de 2025"},
    {},  # "Ainda trabalho lá" extracts to nothing; the flow records it
    {"responsibilities": "Geri o recrutamento e a integração de novos colaboradores."},
)
_PT_MESSAGES = (
    "Sou profissional de Recursos humanos",
    "Lumo Angola",
    "Comecei em novembro de 2025",
    "Ainda trabalho lá",
    "Geri o recrutamento e a integração de novos colaboradores.",
)


def test_portuguese_first_message_gets_portuguese_follow_ups_through_the_interview():
    flow = InterviewFlow(FakeExtractor(*_PT_TURNS))
    state = InterviewState()

    first = flow.handle_turn(state, _PT_MESSAGES[0])
    assert state.language == "pt"
    assert first.type is ResponseType.FOLLOW_UP
    assert first.text == follow_up_question("employer", "pt")

    second = flow.handle_turn(state, _PT_MESSAGES[1])
    assert state.language == "pt"
    assert second.type is ResponseType.FOLLOW_UP
    assert second.text == follow_up_question("start_date", "pt")

    third = flow.handle_turn(state, _PT_MESSAGES[2])
    assert state.language == "pt"
    assert third.type is ResponseType.FOLLOW_UP
    assert third.text == follow_up_question("end_date", "pt")

    fourth = flow.handle_turn(state, _PT_MESSAGES[3])
    assert state.language == "pt"
    assert state.facts["end_date"] == "present"
    assert fourth.type is ResponseType.FOLLOW_UP
    assert fourth.text == follow_up_question("responsibilities", "pt")

    fifth = flow.handle_turn(state, _PT_MESSAGES[4])
    assert state.language == "pt"
    assert fifth.type is ResponseType.PROPOSAL
    assert fifth.text == flow_text("proposal", "pt")
    assert fifth.proposal is not None
    assert "Recursos humanos na Lumo Angola" in fifth.proposal.value
    assert state.status is InterviewStatus.AWAITING_CONFIRMATION


def test_english_first_message_gets_english_follow_ups():
    flow = InterviewFlow(
        FakeExtractor(
            {"job_title": "Software Engineer", "language": "en"},
            {"employer": "Example Bank"},
        )
    )
    state = InterviewState()

    first = flow.handle_turn(state, "I am a Software Engineer.")
    assert state.language == "en"
    assert first.type is ResponseType.FOLLOW_UP
    assert first.text == follow_up_question("employer", "en")

    second = flow.handle_turn(state, "Example Bank")
    assert state.language == "en"
    assert second.type is ResponseType.FOLLOW_UP
    assert second.text == follow_up_question("start_date", "en")


def test_language_stays_locked_when_a_later_message_switches_language():
    flow = InterviewFlow(
        FakeExtractor(
            {"job_title": "Recursos humanos", "language": "pt"},
            # second message is English, and its detection says so
            {"employer": "Example Bank", "language": "en"},
        )
    )
    state = InterviewState()

    flow.handle_turn(state, "Sou profissional de Recursos humanos")
    assert state.language == "pt"

    second = flow.handle_turn(state, "I worked at Example Bank")
    assert state.language == "pt"
    assert second.type is ResponseType.FOLLOW_UP
    assert second.text == follow_up_question("start_date", "pt")


@pytest.mark.parametrize(
    ("detected", "locked"),
    [
        ("xx", "xx"),  # valid code, unsupported: kept, strings fall back
        ("Portuguese", "en"),  # a name, not a code: rejected
        (None, "en"),  # no detection at all
    ],
)
def test_unusable_or_unsupported_detection_falls_back_to_english(detected, locked):
    result = {"employer": "Example Bank"}
    if detected is not None:
        result["language"] = detected
    flow = InterviewFlow(FakeExtractor(result))
    state = InterviewState()

    response = flow.handle_turn(state, "I worked at Example Bank.")

    assert state.language == locked
    assert response.type is ResponseType.FOLLOW_UP
    assert response.text == follow_up_question("job_title", "en")


def test_unsupported_detected_language_answers_in_english_but_keeps_the_code():
    flow = InterviewFlow(FakeExtractor({"employer": "Banco X", "language": "es"}))
    state = InterviewState()

    response = flow.handle_turn(state, "Trabajé en Banco X.")

    assert state.language == "es"
    assert response.type is ResponseType.FOLLOW_UP
    assert response.text == follow_up_question("job_title", "en")


def test_follow_up_question_falls_back_to_english():
    assert follow_up_question("employer", "pt").startswith("Em que empresa")
    assert follow_up_question("employer", "en").startswith("Which company")
    assert follow_up_question("employer", "es") == follow_up_question("employer", "en")
    assert follow_up_question("employer", None) == follow_up_question("employer", "en")
    assert flow_text("proposal", "pt").startswith("Aqui está")
    assert flow_text("proposal", None) == flow_text("proposal", "en")


@pytest.mark.parametrize(
    "value, expected",
    [
        ("pt", "pt"),
        ("PT", "pt"),
        ("pt-BR", "pt"),
        ("pt_BR", "pt"),
        ("eng", "eng"),
        ("Portuguese", None),
        ("", None),
        (None, None),
        (123, None),
        ("e", None),
    ],
)
def test_normalize_language_accepts_only_bcp47_primary_subtags(value, expected):
    assert normalize_language(value) == expected


def test_reconstructed_state_with_a_language_is_never_re_detected():
    # A state rebuilt from the Java side with a locked language keeps it
    # even when the next extraction detects another one.
    flow = InterviewFlow(FakeExtractor({"employer": "Example Bank", "language": "en"}))
    state = InterviewState(language="pt")

    response = flow.handle_turn(state, "I worked at Example Bank.")

    assert state.language == "pt"
    assert response.type is ResponseType.FOLLOW_UP
    assert response.text == follow_up_question("job_title", "pt")


# --- "Present" end date in Portuguese -----------------------------------------

@pytest.mark.parametrize(
    "answer",
    [
        "Presente.",
        "presente",
        "atual",
        "ainda trabalho lá",
        "ainda lá estou",
        "ainda estou lá",
        "continuo lá",
        "atualmente trabalho lá",
    ],
)
def test_portuguese_still_in_role_phrase_records_present_end_date(answer):
    state = InterviewState(facts=dict(_PARTIAL_FACTS), language="pt")
    flow = InterviewFlow(FakeExtractor({}))

    response = flow.handle_turn(state, answer)

    assert state.facts["end_date"] == "present"
    assert state.language == "pt"
    assert response.type is ResponseType.FOLLOW_UP
    assert response.text == follow_up_question("responsibilities", "pt")


def test_presente_answer_ignored_when_end_date_is_not_the_question():
    flow = InterviewFlow(FakeExtractor({}))
    state = InterviewState(language="pt")

    response = flow.handle_turn(state, "presente")

    assert "end_date" not in state.facts
    assert response.type is ResponseType.FOLLOW_UP
    assert response.text == follow_up_question("employer", "pt")


def test_default_language_is_english():
    assert DEFAULT_LANGUAGE == "en"


# --- End date before start date, canonical dates, formal PT (2026-12-28) ---
#
# The owner's live findings: start June 2022 with end April 2021 was
# proposed and saved; "04/2021" was stored as typed beside month-name
# dates; Portuguese coach copy used "tu" forms while the Career Coach
# interface uses the formal "o seu" style.

_COMPLETE_EXCEPT_END = {
    **_START_DATE_FACTS,
    "start_date": "June 2022",
    "responsibilities": "Built a data analytics platform.",
}


@pytest.mark.parametrize(
    "answer",
    ["April 2021", "04/2021", "2021-04", "Apr 2021", "15/04/2021"],
)
def test_end_date_before_start_date_is_reasked_not_proposed(answer):
    state = InterviewState(facts=dict(_COMPLETE_EXCEPT_END))
    flow = InterviewFlow(FakeExtractor({}))

    response = flow.handle_turn(state, answer)

    assert "end_date" not in state.facts
    assert response.type is ResponseType.FOLLOW_UP
    assert response.proposal is None
    assert "before your start date (June 2022)" in response.text
    assert "When did that role end?" in response.text
    assert state.status is InterviewStatus.IN_PROGRESS


def test_end_before_start_from_extractor_is_reasked_not_proposed():
    # Both dates arrive in one longer message via the extractor.
    state = InterviewState(facts=dict(_COMPLETE_EXCEPT_DATES))
    flow = InterviewFlow(
        FakeExtractor({"start_date": "June 2022", "end_date": "04/2021"})
    )

    response = flow.handle_turn(state, "From June 2022 to April 2021.")

    assert state.facts["start_date"] == "June 2022"
    assert "end_date" not in state.facts
    assert response.type is ResponseType.FOLLOW_UP
    assert response.proposal is None
    assert "before your start date (June 2022)" in response.text


def test_invalid_end_date_can_be_corrected_on_the_next_turn():
    state = InterviewState(facts=dict(_COMPLETE_EXCEPT_END))
    flow = InterviewFlow(FakeExtractor({}, {}))

    flow.handle_turn(state, "April 2021")
    response = flow.handle_turn(state, "present")

    assert state.facts["end_date"] == "present"
    assert response.type is ResponseType.PROPOSAL


def test_present_end_date_is_always_valid():
    state = InterviewState(facts=dict(_COMPLETE_EXCEPT_END))
    flow = InterviewFlow(FakeExtractor({}))

    response = flow.handle_turn(state, "present")

    assert state.facts["end_date"] == "present"
    assert response.type is ResponseType.PROPOSAL


def test_same_month_end_date_is_valid():
    state = InterviewState(facts=dict(_COMPLETE_EXCEPT_END))
    flow = InterviewFlow(FakeExtractor({}))

    response = flow.handle_turn(state, "06/2022")

    assert state.facts["end_date"] == "June 2022"
    assert response.type is ResponseType.PROPOSAL
    assert "June 2022 - June 2022" in response.proposal.value


def test_portuguese_end_before_start_reasks_in_formal_portuguese():
    state = InterviewState(
        facts={**_COMPLETE_EXCEPT_END, "start_date": "Junho de 2022"},
        language="pt",
    )
    flow = InterviewFlow(FakeExtractor({}))

    response = flow.handle_turn(state, "04/2021")

    assert "end_date" not in state.facts
    assert response.type is ResponseType.FOLLOW_UP
    assert response.proposal is None
    assert "anterior à data de início (Junho de 2022)" in response.text
    assert "o seu cargo atual" in response.text
    assert "diga apenas" in response.text


@pytest.mark.parametrize(
    "answer,expected",
    [
        ("04/2021", "April 2021"),
        ("2021-04", "April 2021"),
        ("Apr 2021", "April 2021"),
        ("15/04/2021", "April 2021"),
        ("April 15, 2021", "April 2021"),
        ("15 April 2021", "April 2021"),
    ],
)
def test_numeric_and_month_name_start_dates_store_canonical(answer, expected):
    state = InterviewState(facts=dict(_START_DATE_FACTS))
    flow = InterviewFlow(FakeExtractor({}))

    flow.handle_turn(state, answer)

    assert state.facts["start_date"] == expected


@pytest.mark.parametrize(
    "answer,expected",
    [
        ("04/2021", "Abril de 2021"),
        ("2021-04", "Abril de 2021"),
        ("abr de 2021", "Abril de 2021"),
        ("15/04/2021", "Abril de 2021"),
        ("15 de abril de 2021", "Abril de 2021"),
    ],
)
def test_portuguese_dates_store_canonical(answer, expected):
    state = InterviewState(facts=dict(_START_DATE_FACTS), language="pt")
    flow = InterviewFlow(FakeExtractor({}))

    flow.handle_turn(state, answer)

    assert state.facts["start_date"] == expected


def test_extracted_numeric_dates_store_canonical_beside_month_names():
    # The owner's mixed-style case: one date typed numerically, the other
    # as a month name, must not sit side by side in different styles.
    state = InterviewState(facts=dict(_COMPLETE_EXCEPT_DATES))
    flow = InterviewFlow(
        FakeExtractor({"start_date": "04/2021", "end_date": "June 2022"})
    )

    response = flow.handle_turn(state, "From 04/2021 to June 2022.")

    assert state.facts["start_date"] == "April 2021"
    assert state.facts["end_date"] == "June 2022"
    assert response.type is ResponseType.PROPOSAL
    assert "April 2021 - June 2022" in response.proposal.value


def test_previously_stored_numeric_date_is_canonicalized_on_next_turn():
    state = InterviewState(
        facts={**_COMPLETE_EXCEPT_END, "start_date": "06/2022"}
    )
    flow = InterviewFlow(FakeExtractor({}))

    response = flow.handle_turn(state, "present")

    assert state.facts["start_date"] == "June 2022"
    assert response.type is ResponseType.PROPOSAL
    assert "June 2022 - present" in response.proposal.value


def test_portuguese_coach_copy_uses_formal_seu_style():
    # The Career Coach interface PT copy is formal "o seu" style
    # (career-coach-client src/i18n/pt.ts); the coach messages must
    # match it, not the older "tu" forms.
    assert follow_up_question("job_title", "pt") == (
        "Qual era o seu cargo nessa empresa?"
    )
    assert follow_up_question("start_date", "pt").startswith(
        "Quando começou nesse cargo?"
    )
    assert follow_up_question("end_date", "pt") == (
        "Quando terminou esse cargo? Se for o seu cargo atual, "
        "diga apenas 'presente'."
    )
    assert "suas principais responsabilidades" in follow_up_question(
        "responsibilities", "pt"
    )
    assert "Comece uma nova" in flow_text("closed", "pt")
    assert "Já tem uma proposta" in flow_text("awaiting_confirmation", "pt")
    assert "Confirme, edite ou rejeite-a" in flow_text(
        "awaiting_confirmation", "pt"
    )
    assert "Pode dizê-la outra vez?" in flow_text("extraction_failure", "pt")
    assert "Reveja-a: só entra no seu perfil se a confirmar." in flow_text(
        "proposal", "pt"
    )
    for field in (
        "employer",
        "job_title",
        "start_date",
        "end_date",
        "responsibilities",
    ):
        text = follow_up_question(field, "pt")
        for tu_form in (" teu ", " tua ", " tuas ", "começaste", "estás"):
            assert tu_form not in f" {text} "
