"""Interviews about education, training, languages, and skills."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from career_agent.helpers.no_answer import is_no_answer
from career_agent.helpers.topic_text import TOPIC_QUESTIONS
from career_agent.interview import ExtractionError, InterviewFlow
from career_agent.models import ResponseType
from career_agent.state import (
    REQUIRED_FIELDS,
    InterviewState,
    InterviewStatus,
    InterviewTopic,
)
from testing_app import create_test_app

EDUCATION, TRAINING = InterviewTopic.EDUCATION, InterviewTopic.TRAINING
LANGUAGE, SKILL = InterviewTopic.LANGUAGE, InterviewTopic.SKILL
NEW_TOPICS = (EDUCATION, TRAINING, LANGUAGE, SKILL)
DEGREE = {"title": "Law degree", "institution": "Example University", "period": "2016 - 2019"}
EN, PT = TOPIC_QUESTIONS["en"], TOPIC_QUESTIONS["pt"]


class Extractor:
    """Returns one scripted answer per turn and records what it was asked."""

    def __init__(self, *answers: dict[str, str] | Exception) -> None:
        self._answers = list(answers)
        self.calls: list[tuple] = []

    def extract(self, message: str) -> dict[str, str]:
        raise AssertionError("the job prompt must not run for another topic")

    def extract_topic(self, topic, message, asked, collected) -> dict[str, str]:
        self.calls.append((topic, message, asked, collected))
        answer = self._answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer


def state_of(topic: InterviewTopic, language: str | None = "en", **facts: str) -> InterviewState:
    return InterviewState(
        facts=facts, status=InterviewStatus.IN_PROGRESS, language=language, topic=topic
    )


def turn(state: InterviewState, message: str, answer: dict[str, str] | Exception):
    return InterviewFlow(Extractor(answer)).handle_turn(state, message)


@pytest.mark.parametrize("language", ["en", "pt"])
@pytest.mark.parametrize("topic", NEW_TOPICS)
def test_every_required_fact_has_a_question(topic, language):
    assert set(TOPIC_QUESTIONS[language][topic]) == set(REQUIRED_FIELDS[topic])


def test_education_is_collected_over_several_turns():
    state = InterviewState(topic=EDUCATION)
    extractor = Extractor(
        {"title": "Licenciatura em Direito", "language": "pt"},
        {"institution": "Universidade Exemplo", "language": "en"},
        {"period": "2016 - 2019"},
    )
    flow = InterviewFlow(extractor)
    assert flow.handle_turn(state, "Direito").text == PT[EDUCATION]["institution"]
    # The language stays locked although the second answer looked English.
    assert flow.handle_turn(state, "Exemplo").text == PT[EDUCATION]["period"]
    response = flow.handle_turn(state, "de 2016 a 2019")

    assert response.type is ResponseType.PROPOSAL
    assert response.proposal.category.value == "EDUCATION"
    assert response.proposal.field == "entry"
    line = "Licenciatura em Direito, Universidade Exemplo, 2016 - 2019"
    assert response.proposal.value == state.facts["entry"] == line
    assert [call[2] for call in extractor.calls] == ["title", "institution", "period"]


@pytest.mark.parametrize("message", ["None.", "I don’t know", "Não sei", "não me lembro", "-"])
def test_no_answer_becomes_a_dash_and_is_left_out(message):
    state = state_of(TRAINING, title="First aid", institution="Red Cross")
    response = turn(state, message, {})
    assert response.type is ResponseType.PROPOSAL
    assert state.facts["period"] == "-"
    assert response.proposal.value == "First aid, Red Cross"


@pytest.mark.parametrize("text", [
    "nobody really", "No one", "I taught myself, so nobody really", "myself",
    "Self-taught.", "by myself", "on my own", "I did it on my own", "There was none",
    "there wasn't one", "I didn't have one", "no school", "There was no institution",
    "Not sure, sorry", "I honestly don't remember when it was", "no idea", "unknown",
    "I can’t recall exactly", "N/A",
    "ninguém", "Ninguém, aprendi sozinha", "eu próprio", "por conta própria",
    "autodidata", "Não foi em nenhuma escola", "sem instituição", "não faço ideia",
    "Já não me lembro", "não tenho a certeza", "Sinceramente não sei quando foi",
])
def test_natural_ways_of_saying_none_or_unknown(text):
    assert is_no_answer(text)


@pytest.mark.parametrize("text", [
    "None of them, it was Example College", "Nobody Fitness Academy",
    "No One Left Behind Centre", "Self Help Institute", "Escola Própria do Porto",
    "Own It Training", "the company", "No, the company", "my own company",
    "Not sure, maybe 2019", "I haven't finished yet", "still there", "2016",
    "Universidade do Porto", "Open University", "Unknown Arts School",
])
def test_real_answers_are_kept(text):
    assert not is_no_answer(text)


@pytest.mark.parametrize("fact, value", [
    ("institution", "nobody really"), ("institution", "Eu próprio"), ("period", "unknown"),
])
def test_model_wording_for_nobody_never_reaches_the_entry(fact, value):
    facts = {name: known for name, known in DEGREE.items() if name != fact}
    state = state_of(TRAINING, **facts)
    # The message itself is not a plain "none", so only the value shows it.
    response = turn(state, "My friends and I worked it out from videos", {fact: value})
    assert state.facts[fact] == "-"
    assert value not in response.proposal.value


def test_nobody_is_dropped_when_the_question_was_not_asked():
    state = state_of(TRAINING)
    turn(state, "Bookkeeping, nobody really", {"title": "Bookkeeping", "institution": "nobody really"})
    assert state.facts == {"title": "Bookkeeping"}


def test_a_dash_never_skips_a_question_that_was_not_asked():
    state = state_of(EDUCATION)
    turn(state, "Law degree", {"title": "Law degree", "institution": "-", "period": "-"})
    assert state.facts == {"title": "Law degree"}


def test_a_dash_is_never_a_title():
    state = state_of(EDUCATION)
    assert turn(state, "I don't know", {"title": "-"}).text == EN[EDUCATION]["title"]
    assert state.facts == {}


def test_a_period_with_an_unstated_year_is_dropped():
    state = state_of(EDUCATION, title="Law degree", institution="Example University")
    response = turn(state, "I finished in 2019", {"period": "2016 - 2019"})
    assert response.text == EN[EDUCATION]["period"]
    assert "period" not in state.facts


@pytest.mark.parametrize("fact, value", [
    ("title", "Economics degree"), ("institution", "Other University"), ("period", "2017 - 2020"),
])
def test_any_fact_can_be_corrected_after_a_rejection(fact, value):
    state = state_of(EDUCATION, **DEGREE, entry="old line")
    response = turn(state, f"It was {value}", {fact: value})
    assert response.type is ResponseType.PROPOSAL
    assert value in response.proposal.value
    assert "old line" not in response.proposal.value


@pytest.mark.parametrize("topic, facts", [
    (EDUCATION, DEGREE), (SKILL, {"entry": "First aid"}),
])
def test_a_correction_without_the_right_value_asks_for_it(topic, facts):
    state = state_of(topic, "pt", **facts)
    response = turn(state, "Está errado", {})
    assert response.type is ResponseType.FOLLOW_UP
    assert response.text.startswith("O que devo corrigir?")
    assert state.facts == facts


def test_lists_are_cleaned_and_proposed_at_once():
    state = state_of(SKILL)
    response = turn(state, "...", {"entry": "- First aid\n\n• first  AID\nStock control\n-"})
    assert response.proposal.value == "First aid\nStock control"


@pytest.mark.parametrize(
    ("line", "saved"),
    [
        ("driving a forklift", "Driving a forklift"),
        ("inglês - fluente", "Inglês - fluente"),
        ("élagage", "Élagage"),
        ("iPhone repair", "iPhone repair"),
        ("eBay", "eBay"),
        ("3D printing", "3D printing"),
    ],
)
def test_entries_start_with_a_capital_except_names_written_otherwise(line, saved):
    state = state_of(InterviewTopic.SKILL)
    assert turn(state, "message", {"entry": line}).proposal.value == saved


def test_a_title_starts_with_a_capital_and_the_rest_is_kept():
    state = state_of(InterviewTopic.TRAINING, institution="-", period="2021")
    response = turn(state, "message", {"title": "barista skills course"})
    assert response.proposal.value == "Barista skills course, 2021"


def test_a_capital_letter_does_not_repeat_an_entry():
    state = state_of(InterviewTopic.SKILL, entry="first aid")
    assert turn(state, "message", {"entry": "First aid\nExcel"}).proposal.value == "first aid\nExcel"


def test_a_list_line_can_be_replaced_or_removed():
    state = state_of(LANGUAGE, entry="English - fluent\nFrench")
    turn(state, "...", {"entry": "English - good", "remove": "english - fluent\nFrench"})
    assert state.facts == {"entry": "English - good"}

    state = state_of(LANGUAGE, entry="French")
    assert turn(state, "...", {"remove": "French"}).text == EN[LANGUAGE]["entry"]
    assert state.facts == {}


@pytest.mark.parametrize("topic, answer", [
    (SKILL, {"entry": "x" * 1001}), (EDUCATION, {"title": "x" * 401}),
])
def test_text_that_cannot_be_saved_is_refused(topic, answer):
    state = state_of(topic)
    response = turn(state, "...", answer)
    assert response.type is ResponseType.FOLLOW_UP
    assert "too long" in response.text
    assert state.facts == {}


def test_the_longest_details_fit_the_contract():
    state = state_of(EDUCATION, title="t" * 400, institution="i" * 400)
    response = turn(state, "...", {"period": "p" * 100})
    assert len(response.proposal.value) <= 1000


@pytest.mark.parametrize("topic", NEW_TOPICS)
def test_a_failed_extraction_changes_nothing(topic):
    state = InterviewState(topic=topic)
    response = turn(state, "...", ExtractionError("down"))
    assert response.type is ResponseType.MESSAGE
    assert "Nothing was saved" in response.text
    assert (state.facts, state.language) == ({}, None)


@pytest.mark.parametrize("topic", NEW_TOPICS)
def test_a_pending_proposal_blocks_the_turn(topic):
    state = InterviewState(topic=topic, status=InterviewStatus.AWAITING_CONFIRMATION)
    extractor = Extractor()
    response = InterviewFlow(extractor).handle_turn(state, "more")
    assert response.type is ResponseType.MESSAGE
    assert extractor.calls == []


# --- Turn endpoint, through the scripted test app ------------------------------


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setenv("CAREER_AGENT_INTERNAL_CREDENTIAL", "secret")
    return TestClient(create_test_app('{"employer": "Example Bank"}'))


def post(client: TestClient, message: str = "2016 - 2019, 2021", **overrides: object):
    payload = {
        "contractVersion": "1",
        "sessionId": "44444444-4444-4444-4444-444444444444",
        "sessionVersion": 0,
        "status": "IN_PROGRESS",
        "facts": {},
        "userMessage": message,
        "correlationId": "c",
        **overrides,
    }
    return client.post(
        "/internal/v1/interview/turn",
        json=payload,
        headers={"X-Internal-Credential": "secret"},
    )


@pytest.mark.parametrize("topic", NEW_TOPICS)
def test_the_scripted_app_completes_every_topic(client, topic):
    facts: dict[str, str] = {}
    for _ in REQUIRED_FIELDS[topic]:
        body = post(client, topic=topic.value, facts=facts).json()
        facts = body["facts"]
    assert body["type"] == "proposal"
    assert body["proposal"]["category"] == topic.value
    assert body["proposal"]["field"] == "entry"
    assert body["proposal"]["value"] == facts["entry"]
    assert body["contractVersion"] == "1"


def test_entry_is_only_returned_with_a_proposal(client):
    facts = {"title": "Law degree", "entry": "stale"}
    body = post(client, topic="EDUCATION", facts=facts).json()
    assert body["type"] == "follow_up"
    assert "entry" not in body["facts"]


@pytest.mark.parametrize("topic", [None, "WORK_EXPERIENCE"])
def test_a_job_interview_is_the_default(client, topic):
    plain, explicit = post(client), post(client, topic=topic)
    assert explicit.json() == plain.json()
    assert plain.json()["facts"] == {"employer": "Example Bank"}


@pytest.mark.parametrize("overrides", [
    {"topic": "HOBBY"},
    {"topic": "EDUCATION", "facts": {"employer": "x"}},
    {"topic": "SKILL", "facts": {"title": "x"}},
    {"facts": {"entry": "x"}},
    {"topic": "SKILL", "pendingProposal": {"category": "SKILL", "facts": {"title": "x"}}},
    {"topic": "SKILL", "pendingProposal": {"category": "LANGUAGE", "facts": {"entry": "x"}}},
])
def test_requests_outside_the_contract_are_rejected(client, overrides):
    response = post(client, **overrides)
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "INVALID_REQUEST"


def test_a_pending_topic_proposal_is_accepted_in_the_request(client):
    response = post(
        client,
        topic="SKILL",
        status="AWAITING_CONFIRMATION",
        facts={"entry": "First aid"},
        pendingProposal={"category": "SKILL", "facts": {"entry": "First aid"}},
    )
    assert response.status_code == 200
    assert response.json()["type"] == "message"
