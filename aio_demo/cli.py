"""demo load | questions | ask | break — see README.md."""

from __future__ import annotations

import argparse
import os

import acceldata_aio_tracer as aio
from dotenv import find_dotenv, load_dotenv
from sqlalchemy import create_engine
from sqlalchemy.exc import NoSuchModuleError

from . import agents
from .datasets import bird
from .db import dialects, faults
from .db.loader import copy_tables, read_meta, write_meta


def _connect_args(url: str) -> dict:
    """Snowflake key-pair sign-in: the driver will not take a key file from the URL."""
    key = os.environ.get("SNOWFLAKE_PRIVATE_KEY_FILE")
    if not key or not url.startswith("snowflake"):
        return {}
    key = os.path.expanduser(key)
    args = {"authenticator": "SNOWFLAKE_JWT", "private_key_file": key}
    with open(key) as f:
        encrypted = "ENCRYPTED" in f.readline()
    if encrypted:  # an empty passphrase is a valid one; the driver needs it passed explicitly
        args["private_key_file_pwd"] = os.environ.get("SNOWFLAKE_PRIVATE_KEY_PASSWORD", "")
    return args


def _engine(args):
    try:
        return create_engine(args.url, connect_args=_connect_args(args.url))
    except (NoSuchModuleError, ModuleNotFoundError) as e:
        raise SystemExit(f"{e}\n{dialects.missing_driver_hint(args.url)}")


def _questions(engine):
    return bird.questions(read_meta(engine)["db"])


def cmd_load(args):
    source = bird.source(args.db)
    target = _engine(args)
    print(f"Loading into {target.url.render_as_string(hide_password=True)} ...")
    copy_tables(source, target)
    write_meta(target, db=args.db)
    print("Done.")


def cmd_databases(args):
    counts = bird.question_counts()
    print(f"{'database':<26}{'MB':>7}{'questions':>11}")
    for db, mb in bird.DATABASES.items():
        print(f"{db:<26}{mb:>7}{counts.get(db, 0):>11}")


def cmd_dialects(args):
    for scheme, d in dialects.DIALECTS.items():
        status = [
            "driver installed" if dialects.installed(d) else f"pip install {d['package']}",
            "tested" if d["tested"] else "not tested yet",
            "break works" if scheme in faults.SAMPLE else "no break yet",
        ]
        print(f"{d['name']:<12}{' | '.join(status)}\n            {d['url']}")
    print(f"\nOther databases may work with their SQLAlchemy driver: {dialects.DOCS}")


def cmd_questions(args):
    for q in _questions(_engine(args)):
        print(f"{q['id']}: {q['question']}")


def _init_tracing():
    """Send traces to AIO when it is configured; must run before any client or engine exists.
    Settings come from the environment (.env included): AIO_TENANT_ID, AIO_PROJECT_ID,
    AIO_ENDPOINT, AIO_ACCESS_KEY, AIO_SECRET_KEY."""
    if not os.environ.get("AIO_ENDPOINT"):
        return
    if not aio.init(service=os.environ.get("OTEL_SERVICE_NAME", "aio-demo")):
        print("AIO tracing is off: aio.init() failed (see the log above).")


def _run_tags(args, engine, agent) -> list[str]:
    """AIO tags for every question in this run: filter and compare runs by them."""
    tags = [f"agent:{args.agent}", f"model:{agent.model}", f"dialect:{engine.dialect.name}"]
    try:
        tags.append(f"db:{read_meta(engine)['db']}")
    except Exception:  # nothing loaded yet: an ad hoc --question can still run
        pass
    return tags


def cmd_ask(args):
    _init_tracing()

    import anthropic
    import openai

    from .agents.common import ask_and_score

    engine = _engine(args)
    if args.question:
        qs = [{"id": "adhoc", "question": args.question}]
    else:
        qs = _questions(engine)
        if args.id:
            qs = [q for q in qs if q["id"] in args.id]
        qs = qs[: args.limit]
    agent = agents.load(args.agent, engine, args.model)  # also checks a bad AIO_DEMO_AGENT
    try:
        with aio.using_tags(*_run_tags(args, engine, agent)):
            scores = [ask_and_score(agent, q) for q in qs]
    except (anthropic.AuthenticationError, openai.AuthenticationError) as e:
        raise SystemExit(f"{e.message}\nCheck {agents.AGENTS[args.agent]['key']}.")
    except (anthropic.NotFoundError, openai.NotFoundError) as e:
        raise SystemExit(f"{e.message}\nPick another model with --model or {agents.model_var(args.agent)}.")
    except (anthropic.APIConnectionError, openai.APIConnectionError) as e:
        raise SystemExit(f"Cannot reach {agent.client.base_url}: {e.__cause__ or e}\nCheck DNS and VPN/proxy.")
    scored = [s for s in scores if s is not None]
    if scored:
        print(f"\n{sum(scored)}/{len(scored)} answers match the reference.")


def cmd_break(args):
    engine = _engine(args)
    if args.kind == "nulls":
        if not args.column:
            raise SystemExit("nulls needs --column")
        n = faults.nulls(engine, args.table, args.column, args.percent)
    else:
        n = faults.duplicates(engine, args.table, args.percent)
    print(f"{args.kind}: {n} rows changed in {args.table}")


def main(argv=None):
    load_dotenv(find_dotenv(usecwd=True))  # .env in or above the current folder; real env vars win
    default_url = os.environ.get("AIO_DEMO_URL", "sqlite:///demo.db")
    p = argparse.ArgumentParser(prog="demo")
    sub = p.add_subparsers(required=True)

    def command(name, fn, help):
        s = sub.add_parser(name, help=help)
        s.add_argument("--url", default=default_url,
                       help="SQLAlchemy URL (default: AIO_DEMO_URL, else sqlite:///demo.db); `demo dialects` shows examples")
        s.set_defaults(fn=fn)
        return s

    sub.add_parser("dialects", help="databases you can load into: example URLs and drivers").set_defaults(fn=cmd_dialects)
    sub.add_parser("databases", help="list the BIRD databases you can load").set_defaults(fn=cmd_databases)

    s = command("load", cmd_load, "download a BIRD database and load it")
    s.add_argument("--db", choices=bird.DATABASES, default="student_club")

    command("questions", cmd_questions, "list the loaded database's questions")

    s = command("ask", cmd_ask, "ask the agent questions and score the answers")
    s.add_argument("--question", help="ask this instead of the database's questions")
    s.add_argument("--id", nargs="*", help="only these question ids")
    s.add_argument("--limit", type=int, default=5)
    s.add_argument("--agent", choices=agents.AGENTS, default=os.environ.get("AIO_DEMO_AGENT", "anthropic"),
                   help="which agent to run (default: AIO_DEMO_AGENT, else anthropic)")
    s.add_argument("--model", help="model id; overrides AIO_DEMO_<AGENT>_MODEL (defaults: "
                   + ", ".join(f"{n} {a['model']}" for n, a in agents.AGENTS.items()) + ")")

    s = command("break", cmd_break, "make the data bad on purpose")
    s.add_argument("kind", choices=["nulls", "duplicates"])
    s.add_argument("--table", required=True)
    s.add_argument("--column", help="for nulls")
    s.add_argument("--percent", type=int, default=20)

    args = p.parse_args(argv)
    args.fn(args)
