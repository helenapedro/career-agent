"""Runs the test-only scripted app, for Java-Python boundary tests.

This is the only supported way to start a scripted Python runtime:
the production entry (``uv run career-agent``) never selects a
scripted extractor. The Java end-to-end test needs two runtimes; start
one per terminal, from the repo root, on Windows PowerShell or Linux:

Scripted facts on port 8081:

    $env:CAREER_AGENT_INTERNAL_CREDENTIAL = "e2e-test-secret"
    $env:CAREER_AGENT_SCRIPTED_FACTS_JSON = '[{"employer": "Example Bank"}, {"job_title": "Software Engineer", "start_date": "Jan 2021", "end_date": "Dec 2023", "responsibilities": "Built data platforms"}]'
    $env:CAREER_AGENT_PORT = "8081"
    uv run python tests/run_test_server.py

Invalid responses on port 8082:

    $env:CAREER_AGENT_INTERNAL_CREDENTIAL = "e2e-test-secret"
    $env:CAREER_AGENT_SCRIPTED_INVALID_RESPONSE = "1"
    $env:CAREER_AGENT_PORT = "8082"
    uv run python tests/run_test_server.py

The scripted-facts runtime also answers interviews with a ``topic``
beyond jobs, from ``SCRIPTED_TOPIC_FACTS`` in ``testing_app.py``. Each
turn collects the fact just asked for, whatever the message says, except
that the education and training period needs its years in the message
("2016 - 2019" and "2021"), because the flow checks them.

On Linux the same variables are exported (``export VAR=value``).
Host and port use the same ``CAREER_AGENT_HOST`` /
``CAREER_AGENT_PORT`` variables as the production entry (defaults
127.0.0.1:8081). The credential is read per request from the
environment by the app itself.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from testing_app import create_test_app


def main() -> None:
    """Serves the test-only scripted app (uvicorn)."""
    import uvicorn

    uvicorn.run(
        create_test_app(),
        host=os.environ.get("CAREER_AGENT_HOST", "127.0.0.1"),
        port=int(os.environ.get("CAREER_AGENT_PORT", "8081")),
    )


if __name__ == "__main__":
    main()
