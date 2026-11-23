"""Make the data bad on purpose, so answers go wrong and DQ has something to find."""

from __future__ import annotations

from sqlalchemy import Engine, MetaData, Table, select, text

# A random `percent`% of rows, per dialect.
SAMPLE = {
    "sqlite": "abs(random()) % 100 < :percent",
    "postgresql": "random() * 100 < :percent",
    "mysql": "rand() * 100 < :percent",
}


def _sample(engine: Engine) -> str:
    try:
        return SAMPLE[engine.dialect.name]
    except KeyError:
        raise SystemExit(f"break is not supported on {engine.dialect.name} yet")


def _table(engine: Engine, name: str) -> Table:
    return Table(name, MetaData(), autoload_with=engine)


def nulls(engine: Engine, table: str, column: str, percent: int) -> int:
    t = _table(engine, table)
    stmt = t.update().where(text(_sample(engine))).values({column: None})
    with engine.begin() as c:
        return c.execute(stmt, {"percent": percent}).rowcount


def duplicates(engine: Engine, table: str, percent: int) -> int:
    t = _table(engine, table)
    stmt = t.insert().from_select(t.columns, select(t).where(text(_sample(engine))))
    with engine.begin() as c:
        return c.execute(stmt, {"percent": percent}).rowcount
