"""``orbit`` tool: plan and render views around a target."""

from __future__ import annotations

from typing import Any

from ..planning.orbit import evaluate_target
from .base import ToolContext, tool_error
from .verify import verify_view_existence
from .views import compact_view, render_accepted_views

ORBIT_SCHEMA = {
    "name": "orbit",
    "description": ("Render an orbit of views around a target; poses are computed by the geometry planner, and unreachable or occluded candidates are rejected with a reason. Every returned view carries a target_visible flag (from geometry or VLM verification)."),
    "parameters": {
        "type": "object",
        "properties": {
            "target_id": {"type": "string",
                          "description": "target id from inventory_merged.json, e.g. o12"},
            "n_azimuth": {"type": "integer", "minimum": 1, "maximum": 16,
                          "description": "number of azimuths; defaults to config"},
            "elevations": {"type": "array", "items": {"type": "number"},
                           "description": "list of elevations in degrees; defaults to config"},
            "radius_factor": {"type": "number",
                              "description": "orbit radius as a multiple of the target bounding-sphere radius"},
        },
        "required": ["target_id"],
    },
}


def orbit(ctx: ToolContext, target_id: str,
          n_azimuth: int | None = None,
          elevations: list[float] | None = None,
          radius_factor: float | None = None) -> dict[str, Any]:
    if target_id not in ctx.targets:
        return tool_error("unknown_target",
                          f"no target with id {target_id!r}",
                          available=sorted(ctx.targets)[:20])
    target = ctx.targets[target_id]
    if target.get("center") is None or target.get("extent") is None:
        return tool_error("no_geometry",
                          f"target {target_id} has no 3-D centre/extent")

    remaining = None
    if ctx.session is not None and ctx.scene_state is not None:
        remaining = ctx.budget().remaining_views(target_id)
        if remaining <= 0:
            return tool_error("budget_exhausted",
                              f"view budget for target {target_id} is exhausted",
                              remaining_views=0,
                              hint="Call close_target to finish inspecting this object")

    planning = ctx.cfg["planning"]
    n = int(n_azimuth if n_azimuth is not None
            else planning["orbit_n_azimuth"])
    elevs = [float(value) for value in (
        elevations if elevations is not None
        else planning["orbit_elevations_deg"])]
    azimuths = [index * 360.0 / n for index in range(n)]
    accepted, entries, counts = evaluate_target(
        target, ctx.cfg, ctx.freespace, ctx.renderer.render,
        azimuths_deg=azimuths, elevations_deg=elevs,
        radius_factor=radius_factor)

    truncated = False
    if remaining is not None and len(accepted) > remaining:
        if remaining <= 1:
            indexes = [0]
        else:
            indexes = sorted({round(index * (len(accepted) - 1)
                                    / (remaining - 1))
                              for index in range(remaining)})
        accepted = [accepted[index] for index in indexes]
        truncated = True

    if accepted and ctx.session is not None and ctx.scene_state is not None:
        if not ctx.budget().reserve_views(target_id, len(accepted)):
            return tool_error("budget_exhausted",
                              "failed to reserve view budget",
                              remaining_views=remaining)

    views, arrays = render_accepted_views(
        ctx, accepted, target, target_id, purpose="orbit")
    warning = verify_view_existence(ctx, views, arrays)
    if truncated:
        warning = ((warning + " ") if warning else "") + (
            "The number of views exceeded the remaining budget; truncated to the remaining allowance.")

    rejections = [{
        "azimuth_deg": entry.azimuth_deg,
        "elevation_deg": entry.elevation_deg,
        "radius_factor": entry.radius_factor,
        "reason": entry.reason,
        "visibility": entry.visibility,
    } for entry in entries if entry.status != "accepted"]

    if not views:
        warning = ((warning + " ") if warning else "") + (
            "No reachable, unoccluded orbit views; try look_from with another direction, "
            "or call close_target(unreachable).")

    return {
        "ok": True,
        "target_id": target_id,
        "target_name": target.get("name"),
        "views": [compact_view(view) for view in views],
        "counts": counts,
        "rejections": rejections,
        "truncated": truncated,
        "warning": warning,
        "remaining_views": (ctx.budget().remaining_views(target_id)
                            if ctx.session is not None and ctx.scene_state is not None
                            else None),
    }
