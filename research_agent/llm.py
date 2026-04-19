from __future__ import annotations

import os
from typing import Any

from crewai import LLM


PLACEHOLDER_KEYS = {
    "your_openai_key",
    "your_openai_api_key",
    "your_google_key",
    "your_google_api_key",
}


def _is_placeholder(value: str | None) -> bool:
    return not value or value.strip() in PLACEHOLDER_KEYS


def build_llm() -> Any:
    openai_api_key = os.getenv("OPENAI_API_KEY")
    google_api_key = os.getenv("GOOGLE_API_KEY")

    if openai_api_key and not _is_placeholder(openai_api_key):
        return LLM(
            model=os.getenv("OPENAI_MODEL", "gpt-4o"),
            api_key=openai_api_key,
            temperature=0.2,
        )

    if google_api_key and not _is_placeholder(google_api_key):
        return LLM(
            model=os.getenv("GOOGLE_MODEL", "gemini-1.5-pro"),
            api_key=google_api_key,
            temperature=0.2,
        )

    raise RuntimeError(
        "No valid LLM API key configured. Set OPENAI_API_KEY or GOOGLE_API_KEY "
        "to a real value in your environment or .env file."
    )

