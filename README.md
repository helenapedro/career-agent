# career-agent

Stateless Python runtime for the Career Profile Agent interview in the
Resume Feedback Platform. It owns interview reasoning, fact extraction,
and proposal generation; the Java backend owns identity, durable state,
confirmation, and persistence.

It is a separate repository so it can deploy on its own, with the
standard Python buildpack.

## Internal API

| Endpoint | Purpose | Request | Success response |
| --- | --- | --- | --- |
| `POST /internal/v1/interview/turn` | Run one interview turn | JSON | JSON |
| `POST /internal/v1/resume/extract` | Extract facts from resume text | JSON | JSON |
| `POST /internal/v1/resume/extract-experiences` | Extract every work experience and the profile sections from pasted text (Quick Build) | JSON | JSON |
| `POST /internal/v1/audio/transcribe` | Turn one spoken turn into text | Multipart | JSON |
| `POST /internal/v1/audio/synthesize` | Turn one reply text into speech | JSON | `audio/wav` bytes |

### Authentication

Every endpoint above is guarded by a shared internal credential, sent
as the `X-Internal-Credential` header and configured with
`CAREER_AGENT_INTERNAL_CREDENTIAL`. The same value must be set on the
Java app. With the credential unset, the endpoints fail closed. No user
identity or JWT is ever accepted here.

### Errors

Errors use one typed JSON shape, including on the synthesize endpoint:

```json
{"error": {"code": "CONFIGURATION_ERROR", "retryable": false}}
```

A 4xx status means a contract violation; 5xx means a server-side
failure.

| Status | Code | Retryable | Cause |
| --- | --- | --- | --- |
| 400 | `INVALID_REQUEST` | No | Malformed request, a value outside the documented limits, or audio the provider rejects |
| 400 | `UNSUPPORTED_CONTRACT_VERSION` | No | `contractVersion` is not `1` |
| 401 | `UNAUTHORIZED` | No | Missing or wrong `X-Internal-Credential` header |
| 500 | `INTERNAL_AUTH_NOT_CONFIGURED` | No | `CAREER_AGENT_INTERNAL_CREDENTIAL` is not set on this service |
| 500 | `CONFIGURATION_ERROR` | No | A malformed LLM or audio setting |
| 500 | `EXTRACTION_FAILED` | If transient | Resume extraction failed |
| 500 | `AUDIO_NOT_CONFIGURED` | No | Missing or rejected OpenAI key on an audio endpoint (startup still works without a key) |
| 500 | `AUDIO_PROVIDER_FAILED` | Yes | Transient audio provider failure |
| 500 | `INTERNAL_ERROR` | Yes | Any other unexpected failure |

A failed extraction on the interview turn endpoint is not an HTTP
error: it returns a normal 200 message response, and the turn can be
tried again.

### Interview turn

`POST /internal/v1/interview/turn`

Runs one interview turn. The contract is the system of record in the
backend repo,
[`docs/architecture/career-profile-persistence.md` §8](https://github.com/helenapedro/resume-feedback-platform/blob/main/docs/architecture/career-profile-persistence.md).

- **Request:** the reconstructed interview state plus a
  `contractVersion`. The optional `topic` is `WORK_EXPERIENCE` (the
  default), `EDUCATION`, `TRAINING`, `LANGUAGE`, or `SKILL`. Topics,
  their facts, and the `-` value are defined in
  `src/career_agent/topic_extraction.py`.
- **Response:** the agent response, the full merged facts, the
  interview `language` (the Java backend persists it), and the contract
  version.

### Resume extract

`POST /internal/v1/resume/extract`

Runs one resume import. The Java backend downloads the uploaded resume
and extracts its text, then sends:

```json
{
  "contractVersion": "1",
  "resumeText": "<text>",
  "correlationId": "<uuid>"
}
```

The response has null for any field the resume does not state:

```json
{
  "facts": {
    "employer": "Example Bank",
    "job_title": "Software Engineer",
    "start_date": "Jan 2021",
    "end_date": "present",
    "responsibilities": null
  },
  "contractVersion": "1"
}
```

- Resume text must be non-blank and at most 30000 characters.
- Only the most recent work experience is returned; later increments
  can add the rest.
- The LLM only extracts facts; it never writes the profile. Java
  validates everything returned before storing it.

### Resume extract experiences (Quick Build)

`POST /internal/v1/resume/extract-experiences`

Extracts every work experience and the four profile sections
(education, training, languages, skills, as entry lines) from career
text the user pasted into Quick Build, so the client can show the
whole batch for review before anything is confirmed. The single-experience endpoint above is
unchanged; this is a separate endpoint, and it must deploy before a
Java backend that calls it (request models reject unknown fields).

```json
{
  "contractVersion": "1",
  "resumeText": "<pasted text>",
  "language": "pt",
  "correlationId": "<uuid>"
}
```

`language` is optional: the caller's UI language hint, `en` or `pt`
(a region subtag such as `pt-BR` is normalized to `pt`). The response
lists the experiences in document order, with null for any field the
text does not state, plus the detected text language (the hint when
detection is absent, null when there is neither):

```json
{
  "experiences": [
    {
      "employer": "Example Bank",
      "job_title": "Software Engineer",
      "start_date": "Jan 2021",
      "end_date": "present",
      "responsibilities": "Built data platforms"
    },
    {
      "employer": "Example Shop",
      "job_title": "Developer",
      "start_date": "Mar 2018",
      "end_date": null,
      "responsibilities": null
    }
  ],
  "sections": {
    "education": ["M.S. Computer Science, Example University, 2025"],
    "training": [],
    "languages": ["Portuguese (native)", "English (fluent)"],
    "skills": ["Java", "Spring Boot"]
  },
  "language": "en",
  "contractVersion": "1"
}
```

- Text must be non-blank and at most 30000 characters. At most 20
  experiences and 50 entries per section are returned; a larger
  model answer fails extraction.
- Missing fields are null and absent sections are empty lists, never
  invented. Section entries are the text's own lines: the extraction
  does not split an education entry into fields, rate a skill, or
  add a language proficiency the text does not state. Section
  headings are recognized in English and Portuguese.
- An empty `experiences` list is a valid result: the text stated no
  work experience; sections may still be present.
- The LLM only extracts facts; it never writes the profile. Java
  revalidates everything returned, and nothing is confirmed until
  the user reviews and confirms the batch.

### Audio transcribe

`POST /internal/v1/audio/transcribe`

Transcribes one spoken turn: the first voice slice.

| Multipart field | Required | Notes |
| --- | --- | --- |
| `audio` | Yes | The audio file |
| `contractVersion` | Yes | `1` |
| `sessionId` | Yes | UUID |
| `correlationId` | Yes | Non-empty string |
| `language` | No | ISO-639-1 hint |

Response:

```json
{"transcript": "<text>", "language": "pt", "contractVersion": "1"}
```

- **Language:** what the provider detected, or the hint when detection
  is unavailable, or `en` when there is neither.
- **Formats:** `audio/webm`, `audio/mp4`, `audio/mpeg`, `audio/wav`,
  and `audio/x-wav`.
- **Limits:** 10 MB and 120 seconds. The byte cap and the format
  allowlist are enforced here. Duration is not measured (the service
  does not decode audio), so the 120 second cap is enforced by the
  browser stopping the recording there and by the provider.
- **Privacy:** audio is never persisted and never logged. Transcripts
  are message content, so they never appear in logs either.

### Audio synthesize

`POST /internal/v1/audio/synthesize`

Turns one reply text into speech: the second voice slice.

```json
{
  "contractVersion": "1",
  "text": "<reply text>",
  "language": "pt",
  "voice": "marin",
  "correlationId": "<id>"
}
```

The response is audio bytes with `Content-Type: audio/wav`, not JSON.
Synthesis runs on the OpenAI Realtime API (`gpt-realtime-2.1-mini`)
since the `gpt-4o-mini-tts` shutdown on 2027-01-06: one short-lived
WebSocket session with verbatim-reading instructions, PCM16 audio
wrapped as WAV.

- **Text:** at most 4000 characters, read in one Realtime response,
  so no chunking is needed.
- **Language:** `en` or `pt`, validated here and pinned in the
  verbatim instructions so the model reads in the session language.
- **Voice:** optional; defaults to the configured voice.
- **Privacy:** the text is message content, so it is never logged, and
  no audio is stored.

## Configuration

### Credentials

| Variable | Required | When unset |
| --- | --- | --- |
| `CAREER_AGENT_INTERNAL_CREDENTIAL` | Yes | The service starts, but every internal endpoint fails closed |
| `OPENAI_API_KEY` | For real AI calls | The service starts, but extraction and audio calls fail per request |

### Server

| Variable | Default | Validation |
| --- | --- | --- |
| `CAREER_AGENT_HOST` | `127.0.0.1` | None |
| `CAREER_AGENT_PORT` | `8081` | Integer in [1, 65535] |

### LLM

| Variable | Default | Validation |
| --- | --- | --- |
| `CAREER_AGENT_LLM_PROVIDER` | `openai` | Non-blank string; only `openai` is implemented |
| `CAREER_AGENT_LLM_MODEL` | `gpt-4o-mini` | Non-blank string |
| `CAREER_AGENT_LLM_BASE_URL` | `https://api.openai.com` | Valid http(s) URL with a host |
| `CAREER_AGENT_LLM_TEMPERATURE` | `0` | Number in [0, 2] (OpenAI range); not sent when a reasoning effort other than `none` is set |
| `CAREER_AGENT_LLM_REASONING_EFFORT` | Unset (not sent) | One of `none`, `low`, `medium`, `high`, `xhigh`, `max` |
| `CAREER_AGENT_LLM_MAX_ATTEMPTS` | `3` | Integer, at least 1 |
| `CAREER_AGENT_LLM_TIMEOUT_SECONDS` | `45` | Number greater than 0 |

The model and the reasoning effort must change together. `gpt-4o-mini`
needs the effort unset. `gpt-6-luna` needs an effort (`low` is the chosen
one): with it unset, `temperature` is still sent and OpenAI's rules do
not allow that at the model's default effort.

Only network failures and HTTP 408, 429, and 5xx are retried. Any other
provider rejection, and a 429 for exhausted quota, fails on the first
attempt. The log records the HTTP status and the provider's error code.

### Audio

| Variable | Default | Validation |
| --- | --- | --- |
| `CAREER_AGENT_AUDIO_TRANSCRIBE_MODEL` | `gpt-transcribe` | Non-blank string |
| `CAREER_AGENT_AUDIO_TTS_MODEL` | `gpt-realtime-2.1-mini` | Non-blank string |
| `CAREER_AGENT_AUDIO_TTS_VOICE` | `marin` | Non-blank string |
| `CAREER_AGENT_AUDIO_MAX_SECONDS` | `120` | Integer, at least 1 |
| `CAREER_AGENT_AUDIO_MAX_BYTES` | `10485760` (10 MB) | Integer, at least 1 |

### When settings are checked

| Setting | Checked | If malformed |
| --- | --- | --- |
| Server | At startup | The service stops before it serves |
| LLM and audio | On use, never at startup | Non-retryable 500 `CONFIGURATION_ERROR` |
| Internal credential | On every request | Not validated; the header must match it exactly |

Error messages name the variable and the expected format or range. For
LLM and audio settings that message is in the server log, not in the
response. Validation lives in `src/career_agent/config.py`.

## Run locally

```bash
uv sync
export CAREER_AGENT_INTERNAL_CREDENTIAL=<shared secret>
export OPENAI_API_KEY=<key>
uv run career-agent
```

The service listens on `127.0.0.1:8081` by default.

## Tests

```bash
uv run pytest
```

Tests that call the live OpenAI API are skipped unless `OPENAI_API_KEY`
is set.

| File | Covers |
| --- | --- |
| `tests/test_api.py` | Interview turn endpoint: merged facts, pending proposals, credential and contract version checks, malformed requests, and the 500 path |
| `tests/test_topics.py` | Interviews about education, training, languages, and skills: questions, `-` answers, corrections after a rejection, and the turn contract |
| `tests/test_topic_extraction.py` | The prompts and output parsing for those topics, and their eval cases |
| `tests/test_resume_extract.py` | Resume endpoint: the same checks, plus the resume prompt (most recent job, "present" end date, no invented fields) |
| `tests/test_config.py` | Settings: malformed values are rejected by name, and the app starts without OpenAI configuration |
| `tests/test_configuration_error.py` | A malformed LLM setting is a non-retryable error; a missing key is not a configuration error |
| `tests/test_concurrency.py` | The app still serves other requests while a provider call is running, on all four endpoints |

`src/career_agent/extraction_eval.py` scores live extraction against
the cases in `tests/extraction_eval_cases.py`.

### Compare extraction models

`tests/run_extraction_eval.py` compares two models on the interview,
resume import, and Quick Build prompts. The resume cases are in
`tests/resume_eval_cases.py`.

```bash
uv run python tests/run_extraction_eval.py                       # plan only, free
uv run python tests/run_extraction_eval.py --live --json out.json  # billable
```

The defaults compare `gpt-4o-mini` with `gpt-6-luna:low`, three times per
case. A live run needs `OPENAI_API_KEY`. The exit code is 0 when the
second model passes the gate, 1 when it does not, and 2 when the run
stopped early.

### Check the topic prompts

`tests/run_topic_eval.py` scores the configured model on the education,
training, language, and skill prompts, using the cases in
`tests/topic_eval_cases.py`.

```bash
uv run python tests/run_topic_eval.py         # plan only, free
uv run python tests/run_topic_eval.py --live  # billable
```

### Scripted test server

`tests/run_test_server.py` runs the app with scripted extractors
instead of the LLM. Its docstring describes the two-runtime setup the
Java end-to-end test needs.

| Variable | Effect |
| --- | --- |
| `CAREER_AGENT_SCRIPTED_FACTS_JSON` | Returns scripted facts instead of calling the LLM |
| `CAREER_AGENT_SCRIPTED_INVALID_RESPONSE` | Forces a malformed response |

These variables are for tests only. The production entry
(`uv run career-agent`) never reads them. In-process tests build the
same app with `create_test_app` in `tests/testing_app.py`.

## Deploy (Heroku)

The app uses the standard Python buildpack, which supports uv. It reads
`pyproject.toml`, `uv.lock`, and `.python-version` from the repo root,
and `Procfile` defines a single `web` process.

1. Connect this repo to the Heroku app, with GitHub auto-deploy from
   `main`.
2. Set `OPENAI_API_KEY`, `CAREER_AGENT_INTERNAL_CREDENTIAL`, and any LLM
   or audio settings you want to change as config vars.
3. On the Java app, set `CAREER_AGENT_BASE_URL` to this service's URL,
   and use the same internal credential.
