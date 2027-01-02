"""Score the configured model on the topic prompts.

    uv run python tests/run_topic_eval.py             # plan only, free
    uv run python tests/run_topic_eval.py --live      # BILLABLE

A command, not a test, so ``uv run pytest`` never makes these calls. It
uses the ``CAREER_AGENT_LLM_*`` settings. The exit code is 0 when no fact
was invented, no call failed, every language was right, and at least 90%
of the expected facts were correct; otherwise 1. Only the fictional case
texts are sent.
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor
from typing import Mapping, Sequence

from career_agent.interview import ExtractionError, FactExtractor
from career_agent.llm_extractor import LlmConfig, LlmFactExtractor
from career_agent.topic_extraction import TOPIC_EXTRACTION_PROMPT_VERSION

from topic_eval_cases import TOPIC_CASES, TopicCase

MIN_CORRECT_RATIO = 0.9


def _values(facts: Mapping[str, str]) -> set[tuple[str, str]]:
    """Each fact, and each line of a list, as one comparable value."""
    return {
        (name, " ".join(line.split()).casefold())
        for name, value in facts.items()
        if name != "language"
        for line in value.splitlines()
    }


def score(case: TopicCase, answer: Mapping[str, str]) -> tuple[int, int, set]:
    """Expected values, correct values, and values nobody stated."""
    same = {
        alternative.casefold(): line.casefold()
        for alternative, line in case.also_accepted.items()
    }
    expected = _values(case.expected)
    got = {(name, same.get(line, line)) for name, line in _values(answer)}
    return len(expected), len(expected & got), got - expected


def run(extractor: FactExtractor, repeat: int = 1, workers: int = 4) -> bool:
    def ask(case: TopicCase) -> Mapping[str, str] | None:
        try:
            return extractor.extract_topic(
                case.topic, case.message, case.asked, case.collected
            )
        except ExtractionError:
            return None

    cases = TOPIC_CASES * repeat
    with ThreadPoolExecutor(max_workers=workers) as pool:
        answers = list(pool.map(ask, cases))
    expected = correct = extra = failures = wrong_language = 0
    for case, answer in zip(cases, answers):
        if answer is None:
            failures += 1
        wanted, right, unexpected = score(case, answer or {})
        expected, correct, extra = expected + wanted, correct + right, extra + len(unexpected)
        if answer is not None and answer.get("language", "").lower() != case.language:
            wrong_language += 1
            print(f"  {case.name}: language {answer.get('language')!r}")
        if right < wanted or unexpected:
            print(f"  {case.name}: expected {case.expected}, got {answer}")
    ratio = correct / expected
    print(
        f"prompt v{TOPIC_EXTRACTION_PROMPT_VERSION}: correct {correct}/{expected} "
        f"({ratio:.1%}), not stated or reworded {extra}, failed calls {failures}, "
        f"wrong language {wrong_language}"
    )
    return not (extra or failures or wrong_language) and ratio >= MIN_CORRECT_RATIO


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Score the topic prompts.")
    parser.add_argument("--live", action="store_true", help="make billable calls")
    parser.add_argument("--repeat", type=int, default=3)
    args = parser.parse_args(argv)
    config = LlmConfig.from_env()
    print(
        f"{config.model}:{config.reasoning_effort}; "
        f"{len(TOPIC_CASES) * args.repeat} provider calls before retries"
    )
    if not args.live:
        print("Plan only. Add --live to make these billable calls.")
        return 0
    passed = run(LlmFactExtractor.from_env(), args.repeat)
    print("PASS" if passed else "FAIL")
    return 0 if passed else 1


if __name__ == "__main__":
    # Portuguese values must print on a Windows console.
    sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
