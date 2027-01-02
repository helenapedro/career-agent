"""Prompts, output parsing, and eval cases for the topics beyond jobs."""

from __future__ import annotations

import hashlib
import json

import pytest

import run_topic_eval as runner
from career_agent.interview import ExtractionError
from career_agent.llm_extractor import EXTRACTION_PROMPT_VERSION, LlmFactExtractor
from career_agent.state import InterviewTopic
from career_agent.topic_extraction import (
    TOPIC_PROMPTS,
    parse_topic_facts,
    topic_json_schema,
)
from topic_eval_cases import TOPIC_CASES

EDUCATION, SKILL = InterviewTopic.EDUCATION, InterviewTopic.SKILL


class AnnotatedClient:
    """Answers each case as annotated, with an optional extra value."""

    def __init__(self, extra: dict | None = None) -> None:
        self._extra = extra or {}
        self.inputs: list[dict] = []

    def complete(self, *, system, user, output_schema=None, schema_name=""):
        data = json.loads(user)
        self.inputs.append(data)
        case = next(c for c in TOPIC_CASES if c.message == data["message"])
        assert system == TOPIC_PROMPTS[case.topic]
        assert output_schema == topic_json_schema(case.topic)
        answer: dict = {name: None for name in output_schema["properties"]}
        if "add" in answer:
            answer["add"] = case.expected.get("entry", "").splitlines()
            answer["remove"] = case.expected.get("remove", "").splitlines()
        else:
            answer.update(case.expected, **self._extra)
        return json.dumps({**answer, "language": case.language})


def test_the_question_and_collected_facts_reach_the_model():
    client = AnnotatedClient()
    case = next(c for c in TOPIC_CASES if c.name == "pt-education-short-answer")
    facts = LlmFactExtractor(client).extract_topic(
        case.topic, case.message, case.asked, case.collected
    )
    assert facts == {"institution": "Escola Exemplo de Braga", "language": "pt"}
    assert client.inputs == [
        {"asked": "institution", "collected": case.collected, "message": case.message}
    ]


@pytest.mark.parametrize("topic", TOPIC_PROMPTS)
def test_the_schema_is_strict(topic):
    schema = topic_json_schema(topic)
    assert schema["additionalProperties"] is False
    assert schema["required"] == list(schema["properties"])


@pytest.mark.parametrize("topic, raw", [
    (EDUCATION, "not json"),
    (EDUCATION, "[]"),
    (EDUCATION, '{"employer": "secret value"}'),
    (SKILL, '{"add": "secret value"}'),
])
def test_unusable_output_is_an_error_without_values(topic, raw):
    with pytest.raises(ExtractionError) as error:
        parse_topic_facts(topic, raw)
    assert "secret value" not in str(error.value)


def test_the_eval_accepts_annotated_answers_and_rejects_invented_ones(capsys):
    assert runner.run(LlmFactExtractor(AnnotatedClient()))
    assert not runner.run(LlmFactExtractor(AnnotatedClient({"period": "1999"})))
    assert "not stated" in capsys.readouterr().out


def test_an_accepted_wording_replaces_one_expected_line_only():
    case = next(c for c in TOPIC_CASES if c.name == "en-skill-sentence")
    assert runner.score(case, {"entry": "QuickBooks\nDrive a forklift"}) == (2, 2, set())
    assert runner.score(case, {"entry": "drive a forklift"})[:2] == (2, 1)
    assert runner.score(case, {"entry": "QuickBooks\nWord"})[2] == {("entry", "word")}


def test_filler_before_a_skill_fails_the_eval():
    case = next(c for c in TOPIC_CASES if c.name == "pt-skill-sentence")
    assert runner.score(case, {"entry": "atendimento ao cliente\nusar Excel"})[2] == {
        ("entry", "usar excel")
    }


def test_accepted_wordings_point_at_expected_lines():
    for case in TOPIC_CASES:
        lines = case.expected.get("entry", "").splitlines()
        assert set(case.also_accepted.values()) <= set(lines), case.name


def test_the_eval_plan_makes_no_calls(monkeypatch, capsys):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert runner.main([]) == 0
    assert f"{len(TOPIC_CASES) * 3} provider calls" in capsys.readouterr().out
    assert len({case.name for case in TOPIC_CASES}) == len(TOPIC_CASES)


def test_the_job_prompt_is_still_version_10():
    # Topics must not touch job interviews. Update both values together.
    from career_agent.llm_extractor import EXTRACTION_SYSTEM_PROMPT

    digest = hashlib.sha256(EXTRACTION_SYSTEM_PROMPT.encode()).hexdigest()[:12]
    assert (EXTRACTION_PROMPT_VERSION, digest) == ("10", "2af0d4457a8f")
