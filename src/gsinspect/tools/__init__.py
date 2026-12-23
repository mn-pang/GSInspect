"""Agent-callable tools, registered by name and schema."""

from __future__ import annotations

import logging
from typing import Any

from .base import ToolContext, tool_error
from .close_target import CLOSE_TARGET_SCHEMA, close_target
from .cross_view_check import CROSS_VIEW_SCHEMA, cross_view_check
from .depth_layers import DEPTH_LAYERS_SCHEMA, depth_layers
from .look_from import LOOK_FROM_SCHEMA, look_from
from .orbit import ORBIT_SCHEMA, orbit
from .planarity import PLANARITY_SCHEMA, planarity
from .primitive_stats import PRIMITIVE_STATS_SCHEMA, primitive_stats
from .record_finding import RECORD_FINDING_SCHEMA, record_finding
from .show_depth import SHOW_DEPTH_SCHEMA, show_depth
from .zoom import ZOOM_SCHEMA, zoom

log = logging.getLogger(__name__)

TOOL_REGISTRY: dict[str, dict[str, Any]] = {
    "orbit": {"function": orbit, "schema": ORBIT_SCHEMA},
    "look_from": {"function": look_from, "schema": LOOK_FROM_SCHEMA},
    "zoom": {"function": zoom, "schema": ZOOM_SCHEMA},
    "show_depth": {"function": show_depth, "schema": SHOW_DEPTH_SCHEMA},
    "depth_layers": {"function": depth_layers,
                     "schema": DEPTH_LAYERS_SCHEMA},
    "cross_view_check": {"function": cross_view_check,
                         "schema": CROSS_VIEW_SCHEMA},
    "planarity": {"function": planarity, "schema": PLANARITY_SCHEMA},
    "primitive_stats": {"function": primitive_stats,
                        "schema": PRIMITIVE_STATS_SCHEMA},
    "record_finding": {"function": record_finding,
                       "schema": RECORD_FINDING_SCHEMA},
    "close_target": {"function": close_target,
                     "schema": CLOSE_TARGET_SCHEMA},
}


def openai_tools() -> list[dict[str, Any]]:
    """Return the tool definitions in OpenAI/DeepSeek function-call format."""
    return [{"type": "function", "function": entry["schema"]}
            for entry in TOOL_REGISTRY.values()]


def dispatch_tool(ctx: ToolContext, name: str,
                  arguments: dict[str, Any] | None) -> dict[str, Any]:
    """Run a registered tool, converting unexpected failures to errors."""
    entry = TOOL_REGISTRY.get(str(name))
    if entry is None:
        return tool_error("unknown_tool", f"no tool named {name!r}",
                          available=sorted(TOOL_REGISTRY))
    if not isinstance(arguments, dict):
        return tool_error("invalid_arguments",
                          "tool arguments must be a JSON object")
    try:
        return entry["function"](ctx, **arguments)
    except TypeError as exc:
        return tool_error("invalid_arguments",
                          f"invalid arguments for tool {name}: {exc}",
                          schema=entry["schema"].get("parameters", {}))
    except Exception as exc:  # fail soft: the loop keeps running
        log.exception("tool %s raised", name)
        return tool_error("tool_error",
                          f"tool {name} failed: {type(exc).__name__}: {exc}")


__all__ = ["ToolContext", "TOOL_REGISTRY", "openai_tools", "dispatch_tool",
           "orbit", "look_from", "zoom", "show_depth", "depth_layers",
           "cross_view_check", "planarity", "primitive_stats",
           "record_finding", "close_target"]
