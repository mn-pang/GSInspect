"""Robust JSON extraction from model replies.

Commercial VLMs wrap JSON in Markdown fences or add a sentence before/after
it.  We accept the first JSON object found in the reply, with or without
fences, and report a precise error otherwise.
"""

from __future__ import annotations

import json
import re
from typing import Any


class JSONParseError(ValueError):
    def __init__(self, message: str, text: str) -> None:
        super().__init__(message)
        self.text = text


_FENCE_RE = re.compile(r"```(?:json|JSON)?\s*(.*?)```", re.DOTALL)


def _strip_fences(text: str) -> str:
    match = _FENCE_RE.search(text)
    if match:
        return match.group(1).strip()
    return text.strip()


def _balanced_object(text: str) -> str | None:
    """Return the first balanced ``{...}`` block, respecting strings/escapes."""
    start = text.find("{")
    if start < 0:
        return None
    depth = 0
    in_string = False
    escaped = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
        else:
            if ch == '"':
                in_string = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return text[start:i + 1]
    return None


def extract_json(text: str) -> dict[str, Any]:
    """Parse the first JSON object in ``text``.

    Raises ``JSONParseError`` when no object can be parsed or the top-level
    value is not an object.
    """
    if not text or not text.strip():
        raise JSONParseError("empty reply", text)

    stripped = _strip_fences(text)
    candidates: list[str] = [stripped]
    block = _balanced_object(stripped)
    if block is not None and block != stripped:
        candidates.append(block)
    if stripped != text.strip():
        candidates.append(text.strip())
    block = _balanced_object(text)
    if block is not None and block not in candidates:
        candidates.append(block)

    last_error: Exception | None = None
    for candidate in candidates:
        try:
            value = json.loads(candidate)
        except json.JSONDecodeError as exc:
            last_error = exc
            continue
        if not isinstance(value, dict):
            raise JSONParseError(
                f"top-level JSON value is {type(value).__name__}, expected object",
                text,
            )
        return value
    raise JSONParseError(f"no parsable JSON object: {last_error}", text)
