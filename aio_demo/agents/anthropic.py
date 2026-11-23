"""A question-answering agent on the Anthropic SDK.

A plain tool-use loop on `messages.create` with one tool, `run_sql`.
It carries no observability code on purpose: instrumenting it is left to AIO's
own setup (through its MCP server). Key, endpoint and model come from agents/__init__.py.
"""

from __future__ import annotations

import anthropic
from sqlalchemy import Engine

from .common import (MAX_TURNS, RUN_SQL_DESCRIPTION, RUN_SQL_PARAMETERS, run_sql,
                     system_prompt, user_prompt)

RUN_SQL = {
    "name": "run_sql",
    "description": RUN_SQL_DESCRIPTION,
    "input_schema": RUN_SQL_PARAMETERS,
    "strict": True,
}


class Agent:
    def __init__(self, engine: Engine, model: str, api_key: str, base_url: str | None = None):
        self.engine = engine
        self.model = model
        self.client = anthropic.Anthropic(api_key=api_key, base_url=base_url)
        self.system = [{"type": "text", "text": system_prompt(engine), "cache_control": {"type": "ephemeral"}}]

    def ask(self, question: str, hint: str = "") -> tuple[str, list[tuple] | None]:
        """Returns the answer text and the rows of the last successful query."""
        messages = [{"role": "user", "content": user_prompt(question, hint)}]
        last_rows = None
        for _ in range(MAX_TURNS):
            response = self.client.messages.create(
                model=self.model,
                max_tokens=16000,
                output_config={"effort": "medium"},
                system=self.system,
                tools=[RUN_SQL],
                messages=messages,
            )
            messages.append({"role": "assistant", "content": response.content})
            if response.stop_reason == "refusal":
                return "(the model declined to answer)", last_rows
            if response.stop_reason != "tool_use":
                answer = "".join(b.text for b in response.content if b.type == "text")
                return answer, last_rows
            results = []
            for block in response.content:
                if block.type == "tool_use":
                    out, rows = run_sql(self.engine, block.input["query"])
                    if rows is not None:
                        last_rows = rows
                    results.append({
                        "type": "tool_result", "tool_use_id": block.id, "content": out,
                        "is_error": rows is None,
                    })
            messages.append({"role": "user", "content": results})
        return "(gave up after too many steps)", last_rows
