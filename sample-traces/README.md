# AIO sample traces

See what Acceldata AIO shows for an AI agent without building one: this script
sends realistic agent traces to your AIO project. It calls no model and no
database, and needs no API keys besides AIO's.

The real Anthropic and OpenAI SDK clients run against a local stub that returns
scripted replies, so AIO's instrumentation records genuine model spans (model,
tokens, latency, errors) exactly as it would in production.

## Run it

One file, no setup besides [uv](https://docs.astral.sh/uv/):

```bash
uv run aio_sample_traces.py            # menu in the terminal: type 1, "3 6 2", a (all) or q
uv run aio_sample_traces.py --ui       # the same in a browser page
uv run aio_sample_traces.py --run 1,6  # no menu, for scripts and CI
uv run aio_sample_traces.py --list     # list the scenarios
```

uv installs the dependencies listed at the top of the file on the first run.

## Configure it

Set these in your shell, or copy `.env.example` to `.env` next to the script
(or in the folder you run it from) and fill it in. The script checks them at
start and lists anything missing.

| Variable | |
|---|---|
| `AIO_ACCESS_URL` | Your AIO URL, e.g. `https://aio.example.com/aio` (`AIO_ENDPOINT` also works) |
| `AIO_ACCESS_KEY`, `AIO_SECRET_KEY` | Your AIO keys |
| `AIO_TENANT_ID` | Your AIO tenant id |
| `AIO_PROJECT_ID` | Optional. Without it, traces go to the project named by `AIO_PROJECT_NAME` (default `aio-sample-traces`), created if missing |
| `AIO_SAMPLE_NAMESPACE` | Optional. The datasource that table references point to; use one registered in ADOC to see them link to catalog assets |
| `OTEL_EXPORTER_OTLP_CERTIFICATE` | Only for a self-signed AIO certificate: the CA file to trust |

## Scenarios

Run them in any order, as often as you like. Every trace is tagged
`source:aio-sample-traces` and `scenario:<name>`, so you can filter for them in AIO.

| # | Scenario | Shows |
|---|---|---|
| 1 | Happy path | question → model → `run_sql` tool → answer |
| 2 | Multi-turn chat | three turns in one conversation |
| 3 | Tool error + retry | a failed tool call, then the model fixes its query |
| 4 | Model errors | a rate limit that recovers, a server error that fails the turn |
| 5 | Multi-model | the same question on Anthropic and OpenAI |
| 6 | Data access | tables, a view and columns read; a table written |
| 7 | Guardrails | PII redacted before the model call; prompt injection blocked |
| 8 | Scores & feedback | user feedback and quality scores on traces |
| 9 | Tags & attributes | agent version, tags, custom attributes |
| 10 | Traffic burst | 15 quick turns with varied latency and tokens |

## What it does not show

SQL spans from a database driver: those need a real PostgreSQL, Snowflake,
Databricks or BigQuery connection (see the main demo, `demo ask`, in the parent
folder). The tables each query touches are still recorded on the tool spans.
