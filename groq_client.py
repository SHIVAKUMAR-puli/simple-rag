"""Shared Groq client. Needs GROQ_API_KEY in the environment or in a .env file next to this file."""

import os
from pathlib import Path

from groq import Groq


def _load_env() -> None:
    env = Path(__file__).parent / ".env"
    if env.exists():
        for line in env.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def get_client() -> Groq:
    _load_env()
    key = os.environ.get("GROQ_API_KEY")
    if not key:
        raise RuntimeError("GROQ_API_KEY is not set. Put GROQ_API_KEY=gsk_... in .env")
    return Groq(api_key=key)
