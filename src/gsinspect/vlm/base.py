"""Backend-agnostic types for VLM access."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass
class VLMResponse:
    """Result of one logical VLM call.

    A logical call may consist of several HTTP requests when JSON repair is
    needed; ``n_requests`` records how many were actually issued (or served
    from cache).  ``data`` is the parsed JSON object when ``schema`` was
    given, otherwise ``None``.  ``tool_calls`` is a normalised list of
    ``{id, name, arguments}`` entries when native tool calling was used.
    """

    text: str
    data: dict[str, Any] | None
    model: str
    usage: dict[str, Any]
    latency_s: float
    cached: bool = False
    n_requests: int = 1
    raw: dict[str, Any] = field(default_factory=dict)
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    reasoning: str | None = None


class VLM(Protocol):
    """Minimal backend interface required by the inspection pipeline."""

    def chat(self, messages: list[dict[str, Any]], *,
             schema: dict[str, Any] | None = None,
             meta: str | None = None,
             tools: list[dict[str, Any]] | None = None,
             tool_choice: str | dict[str, Any] | None = None) -> VLMResponse:
        """Send OpenAI-style messages and return text/tool calls plus JSON."""
        ...
