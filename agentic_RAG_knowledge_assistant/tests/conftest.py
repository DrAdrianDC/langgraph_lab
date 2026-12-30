"""Shared pytest fixtures. Dummy credentials keep imports from requiring real keys."""

from __future__ import annotations

import os

os.environ.setdefault("GROQ_API_KEY", "test-groq-key")
os.environ.setdefault("LLM_MODEL", "groq:openai/gpt-oss-20b")
os.environ.setdefault("LANGSMITH_TRACING", "false")
