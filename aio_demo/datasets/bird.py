"""BIRD dev databases, one at a time, from a Hugging Face mirror.

The official release is a single archive; this mirror keeps each database as
its own file. The revision is pinned so the data (and with it every expected
answer) cannot change under us. BIRD is CC BY-SA 4.0: https://bird-bench.github.io
"""

from __future__ import annotations

import json

from huggingface_hub import hf_hub_download
from sqlalchemy import Engine, create_engine

REPO = "prem-research/birdbench"
REVISION = "4d033eb86e648b20a6cad11fe1c51b46cc0e185d"
DATABASES = {  # size of the .sqlite file in MB
    "superhero": 0.2, "student_club": 2.6, "toxicology": 2.7,
    "thrombosis_prediction": 7.3, "california_schools": 11.1, "formula_1": 22.4,
    "debit_card_specializing": 34.6, "financial": 71.3, "card_games": 261.8,
    "codebase_community": 481.4, "european_football_2": 597.8,
}


def _download(filename: str) -> str:
    return hf_hub_download(REPO, filename, repo_type="dataset", revision=REVISION)


def source(db: str) -> Engine:
    print(f"Downloading BIRD {db} ({DATABASES[db]} MB) ...")
    return create_engine(f"sqlite:///{_download(f'validation/dev_databases/{db}/{db}.sqlite')}")


def _all_questions() -> list[dict]:
    return json.loads(open(_download("validation/validation.json")).read())


def question_counts() -> dict[str, int]:
    counts: dict[str, int] = {}
    for q in _all_questions():
        counts[q["db_id"]] = counts.get(q["db_id"], 0) + 1
    return counts


def questions(db: str) -> list[dict]:
    items = _all_questions()
    return [
        {
            "id": f"{db}_{n}",
            "question": q["question"],
            "evidence": q.get("evidence") or "",
            "sql": q["SQL"],
        }
        for n, q in enumerate(i for i in items if i["db_id"] == db)
    ]
