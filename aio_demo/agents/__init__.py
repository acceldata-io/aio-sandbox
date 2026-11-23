"""The agents `demo ask` can run: which SDK each uses, and its key, endpoint and model.

Keys keep each provider's own variable names. Model ids differ by provider, so
each agent has its own model variable, AIO_DEMO_<NAME>_MODEL. Any other
OpenAI-compatible service (Groq, Together, a local Ollama or vLLM) is one more
row with sdk "openai" and its base_url.
"""

from __future__ import annotations

import importlib
import os

AGENTS = {
    "anthropic": {"sdk": "anthropic", "key": "ANTHROPIC_API_KEY", "base_url": None,
                  "model": "claude-haiku-5-5"},
    "openai": {"sdk": "openai", "key": "OPENAI_API_KEY", "base_url": None,
               "model": "gpt-5.4-mini"},
    "openrouter": {"sdk": "openai", "key": "OPENROUTER_API_KEY", "base_url": "https://openrouter.ai/api/v1",
                   "model": "openai/gpt-5.4-mini"},
}


def model_var(name: str) -> str:
    return f"AIO_DEMO_{name.upper()}_MODEL"


def load(name: str, engine, model: str | None = None):
    """Build agent `name`; the model is `model`, else AIO_DEMO_<NAME>_MODEL, else its default."""
    if name not in AGENTS:
        raise SystemExit(f"Unknown agent {name!r}; pick one of: {', '.join(AGENTS)}")
    a = AGENTS[name]
    api_key = os.environ.get(a["key"])
    if not api_key:
        raise SystemExit(f"Set {a['key']} (in .env or your shell) to use the {name} agent.")
    model = model or os.environ.get(model_var(name)) or a["model"]
    sdk = importlib.import_module(f".{a['sdk']}", __name__)
    agent = sdk.Agent(engine, model, api_key=api_key, base_url=a["base_url"])
    print(f"Using {model} via {name} at {agent.client.base_url}")
    return agent
