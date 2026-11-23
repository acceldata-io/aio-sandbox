"""A question-answering agent on the OpenAI SDK (Chat Completions).

The same agent as agents/anthropic.py: a plain tool loop with one tool,
`run_sql`, and no observability code. Chat Completions rather than the
Responses API so one loop serves OpenAI, OpenRouter and other
OpenAI-compatible services. Key, endpoint and model come from agents/__init__.py.
"""

from __future__ import annotations

import json

import openai
from sqlalchemy import Engine

from .common import (MAX_TURNS, RUN_SQL_DESCRIPTION, RUN_SQL_PARAMETERS, run_sql,
                     system_prompt, user_prompt)

RUN_SQL = {
    "type": "function",
    "function": {
        "name": "run_sql",
        "description": RUN_SQL_DESCRIPTION,
        "parameters": RUN_SQL_PARAMETERS,
        "strict": True,
    },
}


class Agent:
    def __init__(self, engine: Engine, model: str, api_key: str, base_url: str | None = None):
        self.engine = engine
        self.model = model
        self.client = openai.OpenAI(api_key=api_key, base_url=base_url)
        self.system = system_prompt(engine)

    def ask(self, question: str, hint: str = "") -> tuple[str, list[tuple] | None]:
        """Returns the answer text and the rows of the last successful query."""
        messages = [
            {"role": "system", "content": self.system},
            {"role": "user", "content": user_prompt(question, hint)},
        ]
        last_rows = None
        for _ in range(MAX_TURNS):
            response = self.client.chat.completions.create(
                model=self.model,
                tools=[RUN_SQL],
                messages=messages,
            )
            message = response.choices[0].message
            messages.append(message)
            if not message.tool_calls:
                return message.content or message.refusal or "(no answer)", last_rows
            for call in message.tool_calls:
                out, rows = run_sql(self.engine, json.loads(call.function.arguments)["query"])
                if rows is not None:
                    last_rows = rows
                messages.append({"role": "tool", "tool_call_id": call.id, "content": out})
        return "(gave up after too many steps)", last_rows
