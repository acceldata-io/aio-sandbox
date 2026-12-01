# aio-demo

A sample setup for Acceldata AIO: load a [BIRD](https://bird-bench.github.io)
database into any SQLAlchemy database, ask a Claude agent BIRD's questions
about it, then make the data bad on purpose and watch the answers go wrong.

Every BIRD question comes with reference SQL, so `ask` scores each answer.

The agent is traced with AIO: each question is one conversation, with the model
calls and the `run_sql` tool as spans in it (see [Tracing with AIO](#tracing-with-aio)).

**Just want to see AIO?** [`sample-traces/`](sample-traces/) sends sample agent
traces to AIO from one standalone script, with no model, database or setup.

## Setup

```bash
python3 -m venv .venv && .venv/bin/pip install -e .   # includes the Postgres, Snowflake, Databricks, BigQuery drivers
source .venv/bin/activate                             # puts `demo` on PATH
cp .env.example .env                                  # then fill in your credentials
```

`.env` holds everything the demo reads: which agent `demo ask` runs
(`AIO_DEMO_AGENT`), that agent's key and model, and the database
(`AIO_DEMO_URL`, the default `--url`). It is git-ignored, and variables already
set in your shell win over it. Every `demo` command reads `.env` from the
current folder or a parent folder.

## Agents

The same agent (one read-only `run_sql` tool, a plain tool loop) on each SDK:

| `--agent` / `AIO_DEMO_AGENT` | SDK | Key | Model variable | Default model |
|---|---|---|---|---|
| `anthropic` (default) | Anthropic | `ANTHROPIC_API_KEY` | `AIO_DEMO_ANTHROPIC_MODEL` | `claude-haiku-5-5` |
| `openai` | OpenAI (Chat Completions) | `OPENAI_API_KEY` | `AIO_DEMO_OPENAI_MODEL` | `gpt-5.4-mini` |
| `openrouter` | OpenAI, at openrouter.ai | `OPENROUTER_API_KEY` | `AIO_DEMO_OPENROUTER_MODEL` | `openai/gpt-5.4-mini` |

`--model` overrides the model variable. The table lives in
`aio_demo/agents/__init__.py`; another OpenAI-compatible service (Groq,
Together, a local Ollama or vLLM) is one more row there with its `base_url`.

## Tracing with AIO

`demo ask` sends traces to Acceldata AIO when `AIO_ENDPOINT` is set: fill in the
AIO block of `.env` (endpoint, tenant, project) and set `AIO_ACCESS_KEY` and
`AIO_SECRET_KEY` in your shell or `.env`. Each question is one conversation;
model calls and the `run_sql` tool are spans in it. Leave `AIO_ENDPOINT` unset
to run without tracing.

## Commands

`--url` defaults to `AIO_DEMO_URL`, else `sqlite:///demo.db`; any SQLAlchemy URL works
(`postgresql+psycopg2://user:pw@localhost/demo`). `demo dialects` shows an
example URL and the driver to install for SQLite, PostgreSQL, Snowflake,
Databricks and BigQuery, and whether each is installed and tested.

```bash
demo dialects                                # where you can load: example URLs, drivers
demo databases                               # what you can load: size and question count
demo load                                    # student_club (2.6 MB)
demo load --db superhero                     # or toxicology, formula_1, financial, ...

demo questions                               # list the loaded database's questions
demo ask --limit 3                           # ask and score
demo ask --id student_club_0
demo ask --model claude-sonnet-5-5           # any model id the agent's provider has
demo ask --question "Which event had the most attendees?"
demo ask --agent openrouter --model anthropic/claude-haiku-5.5

demo break nulls --table member --column link_to_major --percent 20
demo break duplicates --table attendance --percent 10
```

`demo load` records which database it loaded, so later commands only need `--url`.

## Snowflake key pair

Snowflake is phasing out password sign-in, so the demo signs in with a key
pair: no password in the URL, no browser, no network policy.

```bash
mkdir -p ~/.snowflake
openssl genrsa 2048 | openssl pkcs8 -topk8 -nocrypt -out ~/.snowflake/rsa_key.p8
openssl rsa -in ~/.snowflake/rsa_key.p8 -pubout | grep -v -- ----- | tr -d '\n'; echo
```

Register the printed public key on your Snowflake user (in a worksheet; some
accounts let only admins do this):

```sql
ALTER USER <your_user> SET RSA_PUBLIC_KEY='<the printed key>';
```

Then in `.env`:

```bash
SNOWFLAKE_PRIVATE_KEY_FILE=~/.snowflake/rsa_key.p8
AIO_DEMO_URL=snowflake://<your_user>@<account>/<database>/<schema>?warehouse=<warehouse>&role=<role>
```

For an encrypted key, drop `-nocrypt` and set `SNOWFLAKE_PRIVATE_KEY_PASSWORD`.

## Databases

The 11 BIRD dev databases, from a pinned Hugging Face copy
(`prem-research/birdbench`):

| Database | MB | | Database | MB |
|---|---|---|---|---|
| superhero | 0.2 | | formula_1 | 22.4 |
| student_club | 2.6 | | debit_card_specializing | 34.6 |
| toxicology | 2.7 | | financial | 71.3 |
| thrombosis_prediction | 7.3 | | card_games | 261.8 |
| california_schools | 11.1 | | codebase_community | 481.4 |
| | | | european_football_2 | 597.8 |

BIRD is CC BY-SA 4.0.

## Notes

- DQ needs a server database ADOC can reach (Postgres, Snowflake, Databricks,
  BigQuery); a local SQLite file is for the agent only.
- When instrumenting: AIO's SDK has no SQLite driver instrumentation, so on
  SQLite the tables each query reads have to be declared by hand.
- `break` works on SQLite, PostgreSQL and MySQL.
- Only SQLite has been run end to end; the other databases are untested.
- `aio_demo/agents/common.py` holds what every agent shares: the `run_sql`
  tool, the prompt and the scoring.
