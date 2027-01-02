"""Provider calls must not block the event loop.

The injected dependencies are synchronous and slow (network I/O, retry
backoff), so the routes run them in worker threads. These tests hold a
fake provider call open and prove the app still serves other requests.

They drive the app with ``httpx.ASGITransport`` inside one
``asyncio.run`` loop, as uvicorn does. ``TestClient`` is unsuitable
here: outside a ``with`` block it gives each request its own event
loop, which would hide a blocked one. Every wait is bounded, so a
regression fails instead of hanging. No test calls a live provider.
"""

from __future__ import annotations

import asyncio
import json
import threading

import httpx
import pytest
from fastapi import FastAPI

from career_agent.api import (
    RESUME_PATH,
    SYNTHESIZE_PATH,
    TRANSCRIBE_PATH,
    TURN_PATH,
    create_app,
)
from career_agent.audio import TranscriptionResult
from career_agent.composition import create_production_app
from career_agent.interview import InterviewFlow
from testing_app import (
    NullAudioSynthesizer,
    NullAudioTranscriber,
    NullResumeExtractor,
)

CREDENTIAL = "test-secret"
HEADERS = {"X-Internal-Credential": CREDENTIAL}
SESSION_ID = "44444444-4444-4444-4444-444444444444"
WAIT_SECONDS = 2


@pytest.fixture(autouse=True)
def _credential_configured(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CAREER_AGENT_INTERNAL_CREDENTIAL", CREDENTIAL)


class Gate:
    """Holds a fake provider call open until the test releases it."""

    def __init__(self) -> None:
        self.entered = threading.Event()
        self.release = threading.Event()
        #: True when the test released the call, False when it timed out.
        self.released: bool | None = None

    def hold(self) -> None:
        self.entered.set()
        self.released = self.release.wait(WAIT_SECONDS)


class GatedProvider:
    """Stands in for all four dependencies; each call waits on the gate."""

    def __init__(self, gate: Gate) -> None:
        self._gate = gate

    def extract(self, message: str) -> dict[str, str]:
        self._gate.hold()
        return {"employer": "Example Bank"}

    def extract_resume(self, resume_text: str) -> dict[str, str]:
        self._gate.hold()
        return {"employer": "Example Bank"}

    def transcribe(
        self, audio: bytes, content_type: str, language: str | None
    ) -> TranscriptionResult:
        self._gate.hold()
        return TranscriptionResult(
            transcript="hello", language="en", duration_seconds=None
        )

    def synthesize(self, text: str, language: str, voice: str | None) -> bytes:
        self._gate.hold()
        return b"mp3"


def _turn_json(message: str = "I worked at Example Bank") -> dict:
    return {
        "contractVersion": "1",
        "sessionId": SESSION_ID,
        "sessionVersion": 0,
        "status": "IN_PROGRESS",
        "userMessage": message,
        "correlationId": "corr-123",
    }


#: One valid request per provider-backed route.
REQUESTS = {
    TURN_PATH: {"json": _turn_json()},
    RESUME_PATH: {
        "json": {
            "contractVersion": "1",
            "resumeText": "Engineer at Example Bank",
            "correlationId": SESSION_ID,
        }
    },
    TRANSCRIBE_PATH: {
        "data": {
            "contractVersion": "1",
            "sessionId": SESSION_ID,
            "correlationId": "corr-123",
        },
        "files": {"audio": ("clip.webm", b"audio", "audio/webm")},
    },
    SYNTHESIZE_PATH: {
        "json": {
            "contractVersion": "1",
            "text": "Hello",
            "language": "en",
            "correlationId": "corr-123",
        }
    },
}


def _client(app: FastAPI) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app, raise_app_exceptions=False),
        base_url="http://test",
        headers=HEADERS,
    )


async def _root_during_call(
    app: FastAPI, gate: Gate, path: str
) -> tuple[httpx.Response, httpx.Response]:
    """Calls ``GET /`` while a provider call is held open on ``path``."""
    async with _client(app) as client:
        call = asyncio.create_task(client.post(path, **REQUESTS[path]))
        try:
            async with asyncio.timeout(WAIT_SECONDS * 2):
                while not gate.entered.is_set() and not call.done():
                    await asyncio.sleep(0.005)
            root = await client.get("/")
        finally:
            gate.release.set()
        return root, await call


def _assert_served_during_call(app: FastAPI, gate: Gate, path: str) -> None:
    root, response = asyncio.run(_root_during_call(app, gate, path))

    assert response.status_code == 200
    assert root.status_code == 200
    assert gate.released is True, "GET / was only served after the provider call"


@pytest.mark.parametrize("path", list(REQUESTS))
def test_other_requests_are_served_during_a_provider_call(path: str) -> None:
    gate = Gate()
    provider = GatedProvider(gate)
    app = create_app(InterviewFlow(provider), provider, provider, provider)

    _assert_served_during_call(app, gate, path)


def test_two_provider_calls_overlap_without_mixing_state() -> None:
    barrier = threading.Barrier(2, timeout=WAIT_SECONDS)

    class MeetingExtractor:
        """Returns only once both turns are inside a provider call."""

        def extract(self, message: str) -> dict[str, str]:
            barrier.wait()
            return {"employer": message}

    app = create_app(
        InterviewFlow(MeetingExtractor()),
        NullResumeExtractor(),
        NullAudioTranscriber(),
        NullAudioSynthesizer(),
    )

    async def run() -> list[httpx.Response]:
        async with _client(app) as client:
            return await asyncio.gather(
                *(
                    client.post(TURN_PATH, json=_turn_json(name))
                    for name in ("Bank A", "Bank B")
                )
            )

    responses = asyncio.run(run())

    assert [response.status_code for response in responses] == [200, 200]
    assert [response.json()["facts"] for response in responses] == [
        {"employer": "Bank A"},
        {"employer": "Bank B"},
    ]


def test_production_wiring_serves_requests_during_an_llm_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Same proof through the lazy extractor and the real OpenAI client."""
    gate = Gate()
    facts = {
        "employer": "Example Bank",
        "job_title": None,
        "start_date": None,
        "end_date": None,
        "responsibilities": None,
        "language": "en",
    }
    body = json.dumps(
        {
            "output": [
                {"content": [{"type": "output_text", "text": json.dumps(facts)}]}
            ]
        }
    ).encode("utf-8")

    class FakeResponse:
        def __enter__(self) -> "FakeResponse":
            return self

        def __exit__(self, *_: object) -> None:
            return None

        def read(self) -> bytes:
            return body

    def held_urlopen(request: object, timeout: float | None = None) -> FakeResponse:
        gate.hold()
        return FakeResponse()

    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setattr("urllib.request.urlopen", held_urlopen)

    root, response = asyncio.run(
        _root_during_call(create_production_app(), gate, TURN_PATH)
    )

    assert response.status_code == 200
    # A failed extraction is also a 200, so pin the extracted fact.
    assert response.json()["facts"] == {"employer": "Example Bank"}
    assert root.status_code == 200
    assert gate.released is True, "GET / was only served after the provider call"
