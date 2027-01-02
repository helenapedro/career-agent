"""Composition root: assembles the production app from its real dependencies.

This module is the only place that decides what the deployed service is
made of: the real interview flow (default lazy LLM extractor), the
real resume extractor (also lazy, from the provider module), and the
real audio transcriber and synthesizer (also lazy), passed explicitly
to ``api.create_app``. The boundary is: production composition selects
providers, the API serves the contract, and test support owns
scripted extractors and deliberately invalid responses
(``tests/testing_app.py``, reachable only through the test-only runner
``tests/run_test_server.py``). Nothing here reads test environment
variables, and ``api.create_app`` has no test-only mode at all, so no
test behavior can leak into the production wiring.

Server settings (host, port) are validated at startup here: a bad
port fails before uvicorn starts, with a clear message naming the
variable, instead of a deployment that cannot serve. LLM and audio
settings are not validated here; they are validated lazily when the
extractor, transcriber, or synthesizer is first built, so the service
still starts without OpenAI configuration (see ``config``).
"""

from __future__ import annotations

import sys

from .api import create_app
from .audio import LazyAudioTranscriber
from .config import server_settings
from .interview import InterviewFlow
from .llm_extractor import LazyResumeExtractor
from .speech import LazyAudioSynthesizer


def create_production_app():
    """The app as deployed: real flow, resume extractor, and audio
    transcriber and synthesizer, wired explicitly."""
    return create_app(
        flow=InterviewFlow(),
        resume_extractor=LazyResumeExtractor(),
        audio_transcriber=LazyAudioTranscriber(),
        audio_synthesizer=LazyAudioSynthesizer(),
    )


def run() -> None:
    """Serves the production app (uvicorn). Internal network only."""
    import uvicorn

    try:
        settings = server_settings()
    except ValueError as exc:
        # Startup failure, not a traceback: a bad port is a deployment
        # configuration error and the message names the variable.
        print(f"career-agent: invalid configuration: {exc}", file=sys.stderr)
        raise SystemExit(2) from None
    uvicorn.run(
        create_production_app(),
        host=settings.host,
        port=settings.port,
    )
