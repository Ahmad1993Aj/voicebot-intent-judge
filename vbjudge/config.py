"""Configuration helpers: tiny .env loader and LLM settings.

Any OpenAI-compatible chat-completions API works (Groq, OpenRouter, Cerebras, ...).
The defaults point to Groq's free tier.
"""

from __future__ import annotations

import os
from pathlib import Path

DEFAULT_BASE_URL = "https://api.groq.com/openai/v1"
DEFAULT_MODEL = "openai/gpt-oss-120b"


def load_dotenv(path: str | Path = ".env") -> None:
    """Load KEY=VALUE lines from a .env file into os.environ (existing vars win)."""
    p = Path(path)
    if not p.exists():
        return
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def llm_settings(secrets: dict | None = None) -> dict:
    """Resolve LLM settings from (in order) a secrets mapping, then environment variables."""
    secrets = secrets or {}

    def pick(name: str, default: str | None = None) -> str | None:
        return secrets.get(name) or os.environ.get(name) or default

    return {
        "api_key": pick("LLM_API_KEY"),
        "base_url": pick("LLM_BASE_URL", DEFAULT_BASE_URL),
        "model": pick("LLM_MODEL", DEFAULT_MODEL),
        "reasoning_effort": pick("LLM_REASONING_EFFORT"),
    }