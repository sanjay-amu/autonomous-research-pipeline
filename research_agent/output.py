from __future__ import annotations

from typing import Any


def extract_output_text(result: Any) -> str:
    for attr in ("raw", "output", "result"):
        value = getattr(result, attr, None)
        if isinstance(value, str) and value.strip():
            return value
    return str(result)

