"""What every agent shares: the run_sql tool, the system prompt and scoring.

An agent module provides an `Agent(engine, model)` with an `engine` attribute and
`ask(question, hint) -> (answer, rows of the last successful query)`. Only the
tool loop and the client differ between frameworks.
"""

from __future__ import annotations

import re
from decimal import Decimal

from sqlalchemy import Engine, inspect, text

from ..db.loader import META_TABLE

MAX_ROWS = 50
MAX_TURNS = 10

RUN_SQL_DESCRIPTION = (
    "Run one read-only SQL query (SELECT or WITH) against the database and get "
    f"back at most {MAX_ROWS} rows. Use it to answer the question; the last "
    "query you run should return exactly the answer."
)
RUN_SQL_PARAMETERS = {
    "type": "object",
    "properties": {"query": {"type": "string", "description": "The SQL query."}},
    "required": ["query"],
    "additionalProperties": False,
}


def schema_text(engine: Engine) -> str:
    insp = inspect(engine)
    lines = []
    for table in sorted(insp.get_table_names()):
        if table == META_TABLE:
            continue
        cols = ", ".join(f"{c['name']} {c['type']}" for c in insp.get_columns(table))
        lines.append(f"{table}({cols})")
    return "\n".join(lines)


def system_prompt(engine: Engine) -> str:
    return (
        f"You answer questions about a {engine.dialect.name} database by "
        "querying it with the run_sql tool. Write SQL in that dialect. "
        "Reply with a short answer once you have it.\n\nSchema:\n"
        + schema_text(engine)
    )


def user_prompt(question: str, hint: str = "") -> str:
    return f"{question}\n\nHint: {hint}" if hint else question


def run_query(engine: Engine, query: str) -> list[tuple]:
    with engine.connect() as c:
        return [tuple(r) for r in c.execute(text(query)).fetchmany(MAX_ROWS)]


def run_sql(engine: Engine, query: str) -> tuple[str, list[tuple] | None]:
    """The tool itself: the text the model sees, and the rows (None on error)."""
    if not re.match(r"\s*(select|with)\b", query, re.I):
        return "Error: only SELECT or WITH queries are allowed.", None
    try:
        rows = run_query(engine, query)
    except Exception as e:  # the model should see the database error and retry
        return f"Error: {e}", None
    return repr(rows), rows


def normalise(rows: list[tuple]) -> set[tuple]:
    """Order-insensitive, with numbers rounded, so dialect differences in
    DECIMAL vs float do not count as a wrong answer (BIRD compares sets too)."""
    def cell(v):
        return round(float(v), 2) if isinstance(v, (int, float, Decimal)) else v
    return {tuple(cell(v) for v in row) for row in rows}


def ask_and_score(agent, q: dict) -> bool | None:
    """Ask one question; score it when reference SQL exists."""
    answer, rows = agent.ask(q["question"], q.get("evidence", ""))
    correct = None
    if q.get("sql"):
        expected = run_query(agent.engine, q["sql"])
        correct = rows is not None and normalise(rows) == normalise(expected)
    print(f"\nQ [{q['id']}]: {q['question']}\nA: {answer.strip()}")
    if correct is not None:
        print("✓ matches the reference answer" if correct else "✗ does not match the reference answer")
    return correct
