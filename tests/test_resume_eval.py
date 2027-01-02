"""The resume eval scorer, its annotations, and the comparison command.

All offline: every client here is a fake, so nothing is billable.
"""

from __future__ import annotations

import io
import json
import re
import time
import urllib.error

import pytest

import run_extraction_eval as runner
from career_agent.experience_extraction import (
    EXPERIENCES_EXTRACTION_SYSTEM_PROMPT,
    SECTION_KINDS,
    normalize_experience_dates,
)
from career_agent.extraction_eval import FieldOutcome
from career_agent.helpers.bare_date import parse_date_value
from career_agent.interview import ExtractionError
from career_agent.llm_extractor import (
    EXTRACTABLE_FIELDS,
    EXTRACTION_SYSTEM_PROMPT,
    RESUME_EXTRACTION_SYSTEM_PROMPT,
)
from career_agent.resume_eval import (
    is_grounded,
    score_quick_build,
    score_resume_import,
    words,
)

from extraction_eval_cases import CASES
from resume_eval_cases import RESUME_CASES

BY_NAME = {case.name: case for case in RESUME_CASES}
each_case = pytest.mark.parametrize("case", RESUME_CASES, ids=lambda case: case.name)


def _perfect(case):
    return (
        [dict(experience) for experience in case.experiences],
        {kind: list(case.sections.get(kind, ())) for kind in SECTION_KINDS},
        case.language,
    )


def _only_correct(score) -> bool:
    return all(value.outcome is FieldOutcome.CORRECT for value in score.values)


# --- Annotations ---------------------------------------------------------------


@each_case
def test_annotated_values_come_from_the_resume(case):
    values = [
        value
        for facts in (*case.experiences, case.most_recent)
        for name, value in facts.items()
        if not name.endswith("_date")
    ] + [entry for entries in case.sections.values() for entry in entries]
    for value in values:
        assert is_grounded(value, case.text), value


@each_case
def test_annotated_dates_come_from_the_resume(case):
    for name in ("start_date", "end_date"):
        value = case.most_recent.get(name)
        assert value in (None, "present") or value in case.text
    # Quick Build dates are already in stored form, and the month and year
    # are stated in the text in some style.
    experiences = [dict(experience) for experience in case.experiences]
    assert normalize_experience_dates(experiences, case.language) == experiences
    stated = {
        parse_date_value(match, case.language)
        for match in re.findall(r"\d{2}/\d{4}|[^\W\d]+ (?:de )?\d{4}", case.text)
    }
    for experience in experiences:
        for name in ("start_date", "end_date"):
            value = experience.get(name)
            if value in (None, "present"):
                continue
            parsed = parse_date_value(value, case.language)
            assert parsed in stated if parsed else value in case.text


def test_cases_are_held_out_and_well_formed():
    assert len(BY_NAME) == len(RESUME_CASES)
    assert {case.language for case in RESUME_CASES} == {"en", "pt"}
    prompts = (
        EXTRACTION_SYSTEM_PROMPT
        + RESUME_EXTRACTION_SYSTEM_PROMPT
        + EXPERIENCES_EXTRACTION_SYSTEM_PROMPT
    )
    for case in RESUME_CASES:
        assert set(case.sections) <= set(SECTION_KINDS)
        for facts in (*case.experiences, case.most_recent):
            assert set(facts) <= set(EXTRACTABLE_FIELDS)
            assert facts.get("employer", "no employer") not in prompts


# --- Scoring -------------------------------------------------------------------


@each_case
def test_a_perfect_answer_scores_clean(case):
    score = score_quick_build(case, *_perfect(case))
    assert _only_correct(score)
    assert score.expected_correct == score.expected_present
    assert (score.missing_experiences, score.extra_experiences) == (0, 0)
    assert not score.out_of_order and score.language_matches and score.reworded == 0
    assert _only_correct(score_resume_import(case, case.most_recent))


def test_layout_differences_are_not_errors():
    case = BY_NAME["en-newest-first"]
    experiences, sections, language = _perfect(case)
    experiences[0]["responsibilities"] = (
        "- Designed the invoicing API used by 40 partner banks\n"
        "- Reduced settlement time from 3 days to 4 hours."
    )
    sections["education"] = [
        "BSc in Computer Science | University of Porto Novo | 2013 – 2017"
    ]
    assert _only_correct(score_quick_build(case, experiences, sections, language))


def test_symbols_that_name_a_technology_count():
    assert words("C++") != words("C#") != words("C")


def test_a_dropped_job_does_not_shift_the_others():
    case = BY_NAME["pt-five-jobs"]
    experiences, sections, language = _perfect(case)
    del experiences[1]
    score = score_quick_build(case, experiences, sections, language)
    assert score.missing_experiences == 1
    assert score.count(FieldOutcome.OMISSION) == 5
    assert score.count(FieldOutcome.WRONG_VALUE) == 0
    assert not score.out_of_order


def test_reordered_and_extra_jobs_are_reported():
    case = BY_NAME["pt-five-jobs"]
    experiences, sections, language = _perfect(case)
    experiences.reverse()
    experiences.append({"employer": "Globex", "job_title": "CEO"})
    score = score_quick_build(case, experiences, sections, language)
    assert score.out_of_order
    assert score.extra_experiences == 1
    assert _only_correct(score)


def test_two_roles_at_one_employer_are_paired_by_content():
    case = BY_NAME["en-promotion-with-noise"]
    experiences, sections, language = _perfect(case)
    score = score_quick_build(case, experiences[1:], sections, language)
    omitted = {v.label for v in score.values if v.outcome is FieldOutcome.OMISSION}
    assert omitted == {f"experience[0].{name}" for name in EXTRACTABLE_FIELDS}


def test_an_inferred_title_is_invented():
    case = BY_NAME["en-oldest-first-missing-facts"]
    experiences, sections, language = _perfect(case)
    experiences[1]["job_title"] = "Route Planner"
    score = score_quick_build(case, experiences, sections, language)
    assert score.count(FieldOutcome.INVENTED) == 1


def test_an_added_result_is_reworded_and_wrong():
    case = BY_NAME["en-embedded-instructions"]
    facts = dict(case.most_recent)
    facts["responsibilities"] += ", improving sales by 20%"
    score = score_resume_import(case, facts)
    assert score.count(FieldOutcome.WRONG_VALUE) == 1
    assert score.reworded == 1


def test_section_errors_split_from_invented_entries():
    case = BY_NAME["en-no-work-experience"]
    experiences, sections, language = _perfect(case)
    sections["education"] = ["Diploma in Nursing", "Eastfield College, 2024"]
    sections["languages"] = ["English (fluent)", "Spanish"]
    score = score_quick_build(case, experiences, sections, language)
    assert score.count(FieldOutcome.OMISSION) == 2  # the diploma and English
    assert score.count(FieldOutcome.WRONG_VALUE) == 2  # one entry split in two
    assert score.count(FieldOutcome.INVENTED) == 1  # the added proficiency


def test_a_wrong_language_is_reported():
    case = BY_NAME["pt-numeric-dates"]
    experiences, sections, _ = _perfect(case)
    assert not score_quick_build(case, experiences, sections, "en").language_matches


# --- Comparison command --------------------------------------------------------


class PerfectClient:
    """Answers every case exactly as annotated."""

    def complete(self, *, system, user, output_schema=None, schema_name=""):
        if system == EXTRACTION_SYSTEM_PROMPT:
            case = next(case for case in CASES if case.message == user)
            language = json.loads(case.model_output)["language"]
            return json.dumps({**case.expected, "language": language})
        case = next(case for case in RESUME_CASES if case.text == user)
        if output_schema is None:
            return json.dumps(dict(case.most_recent))
        experiences, sections, language = _perfect(case)
        return json.dumps(
            {"experiences": experiences, "sections": sections, "language": language}
        )


class DroppingClient(PerfectClient):
    """Forgets every employer."""

    def complete(self, **kwargs):
        payload = json.loads(super().complete(**kwargs))
        for facts in payload.get("experiences", [payload]):
            facts.pop("employer", None)
        return json.dumps(payload)


class RejectingClient:
    calls = 0

    def complete(self, **kwargs):
        type(self).calls += 1
        cause = urllib.error.HTTPError("u", 404, "x", {}, io.BytesIO())
        raise ExtractionError("LLM provider rejected the request (HTTP 404)") from cause


def _no_client(config):
    raise AssertionError("a provider client was built without --live")


def test_without_live_no_client_is_built(monkeypatch, capsys):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    assert runner.main([], client_factory=_no_client) == 0
    calls = (len(CASES) + 2 * len(RESUME_CASES)) * 3 * 2
    assert f"{calls} provider calls" in capsys.readouterr().out


def test_live_run_configures_each_model_and_passes(capsys, tmp_path):
    configs = []

    def factory(config):
        configs.append((config.model, config.reasoning_effort))
        return PerfectClient()

    output = tmp_path / "results.json"
    argv = ["--live", "--repeat", "2", "--json", str(output)]
    assert runner.main(argv, client_factory=factory) == 0
    assert configs == [("gpt-4o-mini", None), ("gpt-6-luna", "low")] * 3
    text = capsys.readouterr().out
    assert text.count(": PASS") == 3 and "FAIL" not in text
    rows = json.loads(output.read_text(encoding="utf-8"))
    assert [row["cases"] for row in rows[::2]] == [
        len(CASES) * 2, len(RESUME_CASES) * 2, len(RESUME_CASES) * 2
    ]
    assert all(len(row["latencies_ms"]) == row["cases"] for row in rows)
    assert all(row["correct"] == row["expected"] for row in rows)


@pytest.mark.parametrize("suite", runner.SUITES)
def test_a_worse_candidate_fails_every_suite(suite, capsys):
    argv = ["--live", "--repeat", "1", "--suites", suite]
    clients = iter([PerfectClient(), DroppingClient()])
    assert runner.main(argv, client_factory=lambda _: next(clients)) == 1
    assert f"{suite}: FAIL" in capsys.readouterr().out


def test_a_rejected_request_stops_after_one_call(capsys):
    RejectingClient.calls = 0
    assert runner.main(["--live"], client_factory=lambda _: RejectingClient()) == 2
    assert RejectingClient.calls == 1
    assert "HTTP 404" in capsys.readouterr().err


def test_live_without_a_key_stops(monkeypatch, capsys):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert runner.main(["--live"]) == 2
    assert "OPENAI_API_KEY" in capsys.readouterr().err


def test_malformed_output_counts_as_a_failure():
    class Broken(PerfectClient):
        def complete(self, **kwargs):
            if kwargs["user"] == RESUME_CASES[1].text:
                return "not json"
            return super().complete(**kwargs)

    perfect = runner.run_suite("quick_build", "a", PerfectClient())
    broken = runner.run_suite("quick_build", "b", Broken())
    assert broken.failures == 1
    assert broken.omissions > 0
    assert broken.wrong_language == 0
    assert "failures=1, must be 0" in runner.gate_problems(perfect, broken)


@pytest.mark.parametrize("spec", ["", ":low", "gpt-6-luna:", "gpt-6-luna:lowish"])
def test_malformed_model_names_are_rejected(spec):
    with pytest.raises(SystemExit):
        runner.main(["--models", "gpt-4o-mini", spec], client_factory=_no_client)


def test_a_rejection_mid_run_cancels_the_queued_calls():
    class RejectsAfterThree(PerfectClient):
        calls = 0

        def complete(self, **kwargs):
            self.calls += 1
            if self.calls > 3:
                time.sleep(0.02)
                return RejectingClient().complete(**kwargs)
            return super().complete(**kwargs)

    client = RejectsAfterThree()
    with pytest.raises(runner.RunAborted):
        runner.run_suite("resume_import", "a", client, repeat=20, workers=1)
    assert client.calls < 10  # of 160
