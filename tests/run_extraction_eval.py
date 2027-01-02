"""Compare two extraction models on all three extraction prompts.

    uv run python tests/run_extraction_eval.py             # plan only, free
    uv run python tests/run_extraction_eval.py --live      # BILLABLE

This is a command, not a test, so ``uv run pytest`` never runs it. Without
``--live`` it prints how many calls a run would make and stops. A live run
needs ``OPENAI_API_KEY`` in the environment.

Models are ``name`` or ``name:effort``; the first is the baseline and the
second is the candidate. The exit code is 0 when the candidate passes the
gate, 1 when it does not, and 2 when the run could not be completed. Only
the fictional case texts are sent, and only they appear in the output.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field, replace
from typing import Callable, Sequence

from career_agent.config import REASONING_EFFORTS
from career_agent.experience_extraction import EXPERIENCES_EXTRACTION_PROMPT_VERSION
from career_agent.extraction_eval import (
    FieldOutcome,
    evaluate_cases,
    evaluate_decisions,
)
from career_agent.interview import ExtractionError
from career_agent.llm_extractor import (
    EXTRACTION_PROMPT_VERSION,
    RESUME_EXTRACTION_PROMPT_VERSION,
    LlmClient,
    LlmConfig,
    LlmFactExtractor,
    build_client,
)
from career_agent.resume_eval import (
    ResumeScore,
    score_quick_build,
    score_resume_import,
)

from extraction_eval_cases import CASES
from resume_eval_cases import RESUME_CASES

SUITES = ("interview", "resume_import", "quick_build")
PROMPT_VERSIONS = {
    "interview": EXTRACTION_PROMPT_VERSION,
    "resume_import": RESUME_EXTRACTION_PROMPT_VERSION,
    "quick_build": EXPERIENCES_EXTRACTION_PROMPT_VERSION,
}
DEFAULT_MODELS = ("gpt-4o-mini", "gpt-6-luna:low")

#: Same floor as the live interview gate in test_extraction_eval.py.
MIN_CORRECT_RATIO = 0.75
#: How far below the baseline the candidate may score.
MAX_RATIO_DROP = 0.02


class RunAborted(Exception):
    """The provider rejected the request itself, so no case can succeed."""


@dataclass
class Metrics:
    """Totals for one model on one suite, over every repeat."""

    model: str
    suite: str
    prompt_version: str
    cases: int = 0
    expected: int = 0
    correct: int = 0
    omissions: int = 0
    invented: int = 0
    wrong_values: int = 0
    failures: int = 0
    wrong_decisions: int = 0
    missing_experiences: int = 0
    extra_experiences: int = 0
    out_of_order: int = 0
    wrong_language: int = 0
    reworded: int = 0
    latencies_ms: list[int] = field(default_factory=list)
    mismatches: list[str] = field(default_factory=list)

    @property
    def ratio(self) -> float:
        return self.correct / self.expected if self.expected else 1.0

    def latency(self, share: float) -> int:
        """Nearest-rank percentile of provider call time, in ms."""
        ordered = sorted(self.latencies_ms)
        return ordered[max(0, round(share * len(ordered)) - 1)] if ordered else 0


class TimedClient:
    """Records the duration of every provider attempt."""

    def __init__(self, inner: LlmClient) -> None:
        self._inner = inner
        self.latencies_ms: list[int] = []

    def complete(self, **kwargs) -> str:
        started = time.perf_counter()
        try:
            return self._inner.complete(**kwargs)
        finally:
            self.latencies_ms.append(int((time.perf_counter() - started) * 1000))


class _Replay:
    """Scores recorded answers, so decisions need no second billable call."""

    def __init__(self, answers: dict, *, fail: bool) -> None:
        self._answers, self._fail = answers, fail

    def extract(self, message: str):
        answer = self._answers[message]
        if answer is None and self._fail:
            raise ExtractionError("recorded failure")
        return answer or {}


def parse_model(spec: str) -> tuple[str, str | None]:
    model, _, effort = spec.partition(":")
    if not model or (":" in spec and effort not in REASONING_EFFORTS):
        raise argparse.ArgumentTypeError(
            f"{spec!r} is not name or name:effort ({', '.join(REASONING_EFFORTS)})"
        )
    return model, effort or None


def _call(action: Callable, text: str):
    """The extraction, or None when it failed after retries."""
    try:
        return action(text)
    except ExtractionError as exc:
        if isinstance(exc.__cause__, urllib.error.HTTPError):
            raise RunAborted(str(exc)) from exc
        return None


def run_suite(
    suite: str, model: str, client: LlmClient, *, repeat: int = 1, workers: int = 1
) -> Metrics:
    timed = TimedClient(client)
    extractor = LlmFactExtractor(timed)
    metrics = Metrics(model, suite, PROMPT_VERSIONS[suite])
    action = {
        "interview": extractor.extract,
        "resume_import": extractor.extract_resume,
        "quick_build": extractor.extract_experiences,
    }[suite]
    cases = CASES if suite == "interview" else RESUME_CASES
    texts = [case.message if suite == "interview" else case.text for case in cases]
    # One request first: a bad key or model then stops the run, not every case.
    first = _call(action, texts[0])
    jobs = (texts * repeat)[1:]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_call, action, text) for text in jobs]
        try:
            answers = [first, *(future.result() for future in futures)]
        except BaseException:
            # Queued calls are billable: drop them when the run stops.
            pool.shutdown(wait=False, cancel_futures=True)
            raise
    for start in range(0, len(answers), len(cases)):
        batch = answers[start : start + len(cases)]
        metrics.cases += len(cases)
        metrics.failures += batch.count(None)
        if suite == "interview":
            _add_interview(metrics, dict(zip(texts, batch)))
        else:
            for case, answer in zip(cases, batch):
                _add_resume(metrics, _score(suite, case, answer))
    metrics.latencies_ms = timed.latencies_ms
    return metrics


def _add_interview(metrics: Metrics, answers: dict) -> None:
    report = evaluate_cases(_Replay(answers, fail=False), CASES)
    metrics.expected += report.expected_present
    metrics.correct += report.expected_correct
    metrics.omissions += report.count(FieldOutcome.OMISSION)
    metrics.invented += report.count(FieldOutcome.INVENTED)
    metrics.wrong_values += report.count(FieldOutcome.WRONG_VALUE)
    for result in report.results:
        for name, outcome in result.outcomes.items():
            if outcome is not FieldOutcome.CORRECT:
                got = (answers[result.case.message] or {}).get(name)
                metrics.mismatches.append(
                    f"{result.case.message[:40]!r} {name} {outcome.value}: "
                    f"expected {result.case.expected.get(name)!r}, got {got!r}"
                )
    decisions = evaluate_decisions(_Replay(answers, fail=True), CASES)
    metrics.wrong_decisions += len(CASES) - decisions.count_matches()


def _score(suite: str, case, answer) -> ResumeScore:
    if suite == "resume_import":
        return score_resume_import(case, answer or {})
    # A failed call is scored as empty but not also as a wrong language.
    experiences, sections, language = answer or ([], {}, case.language)
    return score_quick_build(case, experiences, sections, language)


def _add_resume(metrics: Metrics, score: ResumeScore) -> None:
    metrics.expected += score.expected_present
    metrics.correct += score.expected_correct
    metrics.omissions += score.count(FieldOutcome.OMISSION)
    metrics.invented += score.count(FieldOutcome.INVENTED)
    metrics.wrong_values += score.count(FieldOutcome.WRONG_VALUE)
    metrics.missing_experiences += score.missing_experiences
    metrics.extra_experiences += score.extra_experiences
    metrics.out_of_order += score.out_of_order
    metrics.wrong_language += not score.language_matches
    metrics.reworded += score.reworded
    for value in score.values:
        if value.outcome is not FieldOutcome.CORRECT:
            metrics.mismatches.append(
                f"{score.case.name} {value.label} {value.outcome.value}: "
                f"expected {value.expected!r}, got {value.extracted!r}"
            )


def gate_problems(baseline: Metrics, candidate: Metrics) -> list[str]:
    """Why the candidate fails this suite; empty when it passes."""
    problems = [
        f"{name}={getattr(candidate, name)}, must be 0"
        for name in ("failures", "invented", "extra_experiences", "wrong_decisions")
        if getattr(candidate, name)
    ]
    if candidate.ratio < MIN_CORRECT_RATIO:
        problems.append(f"correct ratio {candidate.ratio:.3f} is below {MIN_CORRECT_RATIO}")
    if candidate.ratio < baseline.ratio - MAX_RATIO_DROP:
        problems.append(
            f"correct ratio {candidate.ratio:.3f} is more than {MAX_RATIO_DROP} "
            f"below the baseline {baseline.ratio:.3f}"
        )
    problems += [
        f"{name}={getattr(candidate, name)}, baseline {getattr(baseline, name)}"
        for name in ("missing_experiences", "out_of_order", "wrong_language", "reworded")
        if getattr(candidate, name) > getattr(baseline, name)
    ]
    return problems


def _print_metrics(metrics: Metrics) -> None:
    print(
        f"\n{metrics.suite} | {metrics.model} | prompt v{metrics.prompt_version}\n"
        f"  correct {metrics.correct}/{metrics.expected} ({metrics.ratio:.1%})"
        f"  omitted {metrics.omissions}  invented {metrics.invented}"
        f"  wrong {metrics.wrong_values}  failed calls {metrics.failures}\n"
        f"  latency ms: median {metrics.latency(0.5)}, p95 {metrics.latency(0.95)}, "
        f"max {metrics.latency(1)}"
    )
    if metrics.suite == "interview":
        print(f"  wrong decisions {metrics.wrong_decisions}/{metrics.cases}")
    else:
        print(
            f"  jobs missing {metrics.missing_experiences}, extra "
            f"{metrics.extra_experiences}, out of order {metrics.out_of_order}; "
            f"wrong language {metrics.wrong_language}; reworded {metrics.reworded}"
        )
    for mismatch in dict.fromkeys(metrics.mismatches):
        print(f"    {metrics.mismatches.count(mismatch)}x {mismatch}")


def _positive(raw: str) -> int:
    value = int(raw)
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def main(
    argv: Sequence[str] | None = None,
    client_factory: Callable[[LlmConfig], LlmClient] = build_client,
) -> int:
    parser = argparse.ArgumentParser(description="Compare two extraction models.")
    parser.add_argument("--live", action="store_true", help="make billable calls")
    parser.add_argument(
        "--models", nargs=2, default=DEFAULT_MODELS, metavar=("BASELINE", "CANDIDATE")
    )
    parser.add_argument("--suites", nargs="+", choices=SUITES, default=SUITES)
    parser.add_argument("--repeat", type=_positive, default=3)
    parser.add_argument("--workers", type=_positive, default=4)
    parser.add_argument("--json", metavar="FILE", help="also save the results")
    args = parser.parse_args(argv)
    try:
        models = {spec: parse_model(spec) for spec in args.models}
    except argparse.ArgumentTypeError as exc:
        parser.error(str(exc))
    sizes = {name: len(CASES if name == "interview" else RESUME_CASES) for name in SUITES}
    calls = sum(sizes[suite] for suite in args.suites) * args.repeat * len(args.models)
    print(
        f"{' vs '.join(args.models)}: {', '.join(args.suites)}; "
        f"{args.repeat} repeats; {calls} provider calls before retries"
    )
    if not args.live:
        print("Plan only. Add --live to make these billable calls.")
        return 0

    results: dict[str, list[Metrics]] = {}
    try:
        for suite in args.suites:
            for spec, (model, effort) in ((s, models[s]) for s in args.models):
                config = replace(
                    LlmConfig.from_env(), model=model, reasoning_effort=effort
                )
                metrics = run_suite(
                    suite,
                    spec,
                    client_factory(config),
                    repeat=args.repeat,
                    workers=args.workers,
                )
                results.setdefault(suite, []).append(metrics)
                _print_metrics(metrics)
    except (RunAborted, ExtractionError) as exc:
        print(f"\nStopped: {exc}", file=sys.stderr)
        return 2
    finally:
        if args.json and results:
            with open(args.json, "w", encoding="utf-8") as file:
                rows = [asdict(m) for pair in results.values() for m in pair]
                json.dump(rows, file, ensure_ascii=False, indent=2)

    print("\nGate")
    passed = True
    for suite, (baseline, candidate) in results.items():
        problems = gate_problems(baseline, candidate)
        passed = passed and not problems
        print(f"  {suite}: {'PASS' if not problems else 'FAIL'}")
        for problem in problems:
            print(f"    - {problem}")
    return 0 if passed else 1


if __name__ == "__main__":
    # Portuguese values must print on a Windows console.
    sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
