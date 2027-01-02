"""An employer that names nobody is not an employer."""

import pytest

from career_agent.helpers.facts import merge_facts
from career_agent.helpers.generic_employer import is_generic_employer
from career_agent.interview import InterviewFlow
from career_agent.llm_extractor import EXTRACTION_SYSTEM_PROMPT
from career_agent.state import InterviewState


@pytest.mark.parametrize(
    "value",
    ["the company", "The Company.", "a empresa", "A minha empresa atual",
     "our firm", "my previous employer", "Esta organização", "company"],
)
def test_general_words_are_not_names(value):
    assert is_generic_employer(value)


@pytest.mark.parametrize(
    "value",
    ["The Company Store", "Nordvale", "Nova", "Empresa Nacional de Pontes",
     "Business Insider", "A Firma do Sol", "Last Mile Company", ""],
)
def test_names_are_kept(value):
    assert not is_generic_employer(value)


def test_the_flow_still_asks_for_the_employer():
    class Extractor:
        def extract(self, message):
            return {
                "employer": "the company",
                "job_title": "Developer",
                "responsibilities": "- Built software for the company",
                "language": "en",
            }

    state = InterviewState()
    response = InterviewFlow(Extractor()).handle_turn(state, "I build software")
    assert "employer" not in state.facts
    assert state.facts["responsibilities"] == "- Built software for the company"
    assert state.missing_required_fields()[0] == "employer"
    assert response.text


def test_a_general_word_does_not_replace_a_known_employer():
    state = InterviewState()
    merge_facts(state, {"employer": "Nordvale"})
    merge_facts(state, {"employer": "the company"})
    assert state.facts["employer"] == "Nordvale"


def test_the_prompt_has_the_rule():
    assert "names nobody: employer is null" in EXTRACTION_SYSTEM_PROMPT
