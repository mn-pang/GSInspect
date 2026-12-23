"""``look_from`` tool: one specified view of a target."""

from __future__ import annotations

from typing import Any

from ..planning.orbit import evaluate_target
from .base import ToolContext, tool_error
from .verify import verify_view_existence
from .views import compact_view, render_accepted_views

LOOK_FROM_SCHEMA = {
    "name": "look_from",
    "description": ("Inspect a target from a specified azimuth and elevation; reachability and occlusion are checked first, then a single view is rendered and marked with whether the target is actually visible."),
    "parameters": {
        "type": "object",
        "properties": {
            "target_id": {"type": "string",
                          "description": "target id from inventory_merged.json"},
            "azimuth": {"type": "number",
                        "description": "azimuth in degrees; 0 points along +x"},
            "elevation": {"type": "number", "description": "elevation in degrees"},
            "radius_factor": {"type": "number",
                              "description": "orbit radius as a multiple of the target bounding-sphere radius"},
        },
        "required": ["target_id", "azimuth", "elevation"],
    },
}


def look_from(ctx: ToolContext, target_id: str, azimuth: float,
              elevation: float,
              radius_factor: float | None = None) -> dict[str, Any]:
    if target_id not in ctx.targets:
        return tool_error("unknown_target",
                          f"no target with id {target_id!r}",
                          available=sorted(ctx.targets)[:20])
    target = ctx.targets[target_id]
    if target.get("center") is None or target.get("extent") is None:
        return tool_error("no_geometry",
                          f"target {target_id} has no 3-D centre/extent")

    if ctx.session is not None and ctx.scene_state is not None:
        if ctx.budget().remaining_views(target_id) < 1:
            return tool_error("budget_exhausted",
                              f"view budget for target {target_id} is exhausted",
                              remaining_views=0,
                              hint="Call close_target to finish inspecting this object")

    accepted, entries, counts = evaluate_target(
        target, ctx.cfg, ctx.freespace, ctx.renderer.render,
        azimuths_deg=[float(azimuth)], elevations_deg=[float(elevation)],
        radius_factor=radius_factor, label_style="angle")
    if not accepted:
        entry = entries[0] if entries else None
        rejection = None
        if entry is not None:
            rejection = {
                "azimuth_deg": entry.azimuth_deg,
                "elevation_deg": entry.elevation_deg,
                "radius_factor": entry.radius_factor,
                "reason": entry.reason,
                "visibility": entry.visibility,
            }
        return {
            "ok": True,
            "target_id": target_id,
            "target_name": target.get("name"),
            "view": None,
            "rejection": rejection,
            "counts": counts,
            "warning": ("This direction is unreachable or occluded; change the direction, increase radius_factor, "
                        "or call close_target(unreachable)."),
            "remaining_views": ctx.budget().remaining_views(target_id)
            if ctx.session is not None and ctx.scene_state is not None else None,
        }

    if ctx.session is not None and ctx.scene_state is not None:
        if not ctx.budget().reserve_views(target_id, 1):
            return tool_error("budget_exhausted",
                              "failed to reserve view budget",
                              remaining_views=0)

    views, arrays = render_accepted_views(
        ctx, accepted, target, target_id, purpose="look_from")
    warning = verify_view_existence(ctx, views, arrays)
    view = compact_view(views[0]) if views else None
    return {
        "ok": True,
        "target_id": target_id,
        "target_name": target.get("name"),
        "view": view,
        "counts": counts,
        "warning": warning,
        "remaining_views": ctx.budget().remaining_views(target_id)
        if ctx.session is not None and ctx.scene_state is not None else None,
    }
