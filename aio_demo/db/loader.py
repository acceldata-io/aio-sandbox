"""Copy every table of one SQLAlchemy database into another.

Types are reduced to SQLAlchemy's generic types so the target dialect picks its
own spelling. Keys and constraints are not copied: BIRD's real-world data does
not always honour its own keys.
"""

from __future__ import annotations

from sqlalchemy import Column, Engine, MetaData, String, Table, select

META_TABLE = "aio_demo_meta"
BATCH = 10_000


def _generic(type_):
    try:
        return type_.as_generic()
    except NotImplementedError:
        return String()


def copy_tables(source: Engine, target: Engine) -> None:
    src_md = MetaData()
    src_md.reflect(source)
    dst_md = MetaData()
    pairs = [
        (t, Table(t.name, dst_md, *[Column(c.name, _generic(c.type)) for c in t.columns]))
        for t in src_md.sorted_tables
    ]
    dst_md.drop_all(target)
    dst_md.create_all(target)
    with source.connect() as s, target.begin() as d:
        for src, dst in pairs:
            rows = s.execution_options(stream_results=True).execute(select(src))
            for batch in rows.partitions(BATCH):
                d.execute(dst.insert(), [dict(r._mapping) for r in batch])
            print(f"  {dst.name}")


def _meta_table(md: MetaData) -> Table:
    return Table(META_TABLE, md, Column("name", String(64)), Column("value", String(512)))


def write_meta(target: Engine, **values) -> None:
    md = MetaData()
    meta = _meta_table(md)
    md.drop_all(target)
    md.create_all(target)
    with target.begin() as c:
        c.execute(meta.insert(), [{"name": k, "value": str(v)} for k, v in values.items()])


def read_meta(target: Engine) -> dict[str, str]:
    meta = _meta_table(MetaData())
    with target.connect() as c:
        return dict(c.execute(select(meta.c.name, meta.c.value)).all())
