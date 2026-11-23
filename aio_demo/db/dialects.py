"""The databases the demo is meant to work with: an example URL and the driver to install.

Any other database SQLAlchemy can reach may work too; these are the ones we list.
"""

from __future__ import annotations

from importlib.util import find_spec

from sqlalchemy.engine import make_url

DOCS = "https://docs.sqlalchemy.org/en/20/dialects/"

# url scheme -> details. `module` is what must be importable for the driver to work.
DIALECTS = {
    "sqlite": {
        "name": "SQLite", "package": None, "module": "sqlite3", "tested": True,
        "url": "sqlite:///demo.db",
    },
    "postgresql": {
        "name": "PostgreSQL", "package": "psycopg2-binary", "module": "psycopg2", "tested": False,
        "url": "postgresql+psycopg2://USER:PASSWORD@HOST:5432/DATABASE",
    },
    "snowflake": {
        "name": "Snowflake", "package": "snowflake-sqlalchemy", "module": "snowflake.sqlalchemy", "tested": False,
        "url": "snowflake://USER@ACCOUNT/DATABASE/SCHEMA?warehouse=WAREHOUSE&role=ROLE   (key: SNOWFLAKE_PRIVATE_KEY_FILE)",
    },
    "databricks": {
        "name": "Databricks", "package": "databricks-sqlalchemy", "module": "databricks.sqlalchemy", "tested": False,
        "url": "databricks://token:TOKEN@HOST?http_path=HTTP_PATH&catalog=CATALOG&schema=SCHEMA",
    },
    "bigquery": {
        "name": "BigQuery", "package": "sqlalchemy-bigquery", "module": "sqlalchemy_bigquery", "tested": False,
        "url": "bigquery://PROJECT/DATASET   (auth: GOOGLE_APPLICATION_CREDENTIALS)",
    },
}


def installed(d: dict) -> bool:
    try:
        return find_spec(d["module"]) is not None
    except ModuleNotFoundError:  # parent package missing
        return False


def missing_driver_hint(url: str) -> str:
    """What to install for this URL, for when create_engine cannot load its driver."""
    d = DIALECTS.get(make_url(url).get_backend_name())
    if d and d["package"]:
        return f"Install the {d['name']} driver: pip install {d['package']}"
    return f"Install the SQLAlchemy driver for this database; see `demo dialects` or {DOCS}"
