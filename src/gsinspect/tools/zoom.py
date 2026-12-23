"""``zoom`` tool: re-render a region with a narrower field of view."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from ..render.camera import camera_pose_look_at, intrinsics
from .base import ToolContext, tool_error
from .views import compact_view, render_single_pose

ZOOM_SCHEMA = {
    "name": "zoom",
    "description": ("Re-render a pixel region of a rendered view with a narrower field of view to obtain a higher-detail view (not a crop zoom). The new view gets its own id and counts against the view budget."),
    "parameters": {
        "type": "object",
        "properties": {
            "view_id": {"type": "string",
                        "description": "existing view id, e.g. s01_v03 or o12_v00_e+00"},
            "bbox": {"type": "array", "items": {"type": "number"},
                     "minItems": 4, "maxItems": 4,
                     "description": "pixel box in the original view [x0,y0,x1,y1]"},
        },
        "required": ["view_id", "bbox"],
    },
}


def _load_depth(path: Path) -> np.ndarray:
    with np.load(path) as data:
        return np.asarray(data["depth"], dtype=np.float32)


def _load_alpha(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("L"), dtype=np.float32) / 255.0


def _median_depth(depth: np.ndarray, alpha: np.ndarray,
                  bbox: list[int]) -> float | None:
    x0, y0, x1, y1 = bbox
    d = depth[y0:y1, x0:x1]
    a = alpha[y0:y1, x0:x1]
    valid = (a > 0.5) & np.isfinite(d) & (d > 0)
    if not valid.any():
        return None
    return float(np.median(d[valid]))


def zoom(ctx: ToolContext, view_id: str,
         bbox: list[float]) -> dict[str, Any]:
    if ctx.scene_state is None or ctx.session is None:
        return tool_error("no_session", "zoom requires an active inspection session")
    source = ctx.scene_state.find_view(view_id)
    if source is None:
        return tool_error("unknown_view", f"no view with id {view_id!r}")
    images = source.get("images") or {}
    if "depth" not in images or "alpha" not in images:
        return tool_error("missing_depth",
                          f"view {view_id} has no depth/alpha images; cannot zoom")
    width = int(source.get("width", 640))
    height = int(source.get("height", 480))
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return tool_error("invalid_bbox", "bbox must be [x0,y0,x1,y1]")
    try:
        x0, y0, x1, y1 = (float(value) for value in bbox)
    except (TypeError, ValueError):
        return tool_error("invalid_bbox", "bbox must contain four numbers")
    if x1 < x0:
        x0, x1 = x1, x0
    if y1 < y0:
        y0, y1 = y1, y0
    x0, x1 = max(0.0, x0), min(float(width), x1)
    y0, y1 = max(0.0, y0), min(float(height), y1)
    if (x1 - x0) < 4 or (y1 - y0) < 4:
        return tool_error("invalid_bbox", "bbox is empty or too small inside the image",
                          bbox=[x0, y0, x1, y1])
    pixel_bbox = [int(round(x0)), int(round(y0)),
                  int(round(x1)), int(round(y1))]

    if ctx.budget().remaining_views(ctx.session.target_id) < 1:
        return tool_error("budget_exhausted", "view budget exhausted",
                          remaining_views=0,
                          hint="Call close_target to finish inspecting this object")

    run_dir = Path(ctx.run_dir)
    depth = _load_depth(run_dir / images["depth"])
    alpha = _load_alpha(run_dir / images["alpha"])
    if depth.shape != (height, width) or alpha.shape != (height, width):
        return tool_error("image_size_mismatch",
                          "depth/alpha image size does not match the recorded size")
    d_med = _median_depth(depth, alpha, pixel_bbox)
    if d_med is None or not np.isfinite(d_med) or d_med <= 0:
        return tool_error("no_depth",
                          "no valid depth in this region (possibly transparent or unobserved)")

    fov_src = float(source.get("fov", ctx.cfg["render"]["fov_deg"]))
    K = intrinsics(fov_src, width, height)
    f = float(K[0, 0])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    u = 0.5 * (x0 + x1)
    v = 0.5 * (y0 + y1)
    p_cam = np.array([(u - cx) / f * d_med,
                      (v - cy) / f * d_med,
                      d_med], dtype=np.float64)
    pose_src = np.asarray(source["pose"], dtype=np.float64)
    point = pose_src[:3, :3] @ p_cam + pose_src[:3, 3]
    position = pose_src[:3, 3].copy()
    new_pose = camera_pose_look_at(position, point)

    # Required fov to cover the box, converted to the horizontal fov used by
    # the renderer (pixels are square, fov is horizontal).
    half_w = max(u - x0, x1 - u)
    half_h = max(v - y0, y1 - v)
    margin = float(ctx.cfg.get("tools", {}).get("zoom_margin", 1.15))
    tan_needed = max(half_w / f, half_h / f * width / height) * margin
    required_fov = math.degrees(2.0 * math.atan(max(tan_needed, 1e-6)))
    candidates = sorted(float(value) for value in
                        ctx.cfg.get("tools", {}).get("zoom_fov_deg", [20, 35]))
    chosen = next((value for value in candidates if value >= required_fov),
                  max(candidates))
    min_factor = float(ctx.cfg.get("tools", {}).get("zoom_min_factor", 0.1))
    chosen = max(chosen, fov_src * min_factor)
    chosen = min(chosen, fov_src)

    if not ctx.budget().reserve_views(ctx.session.target_id, 1):
        return tool_error("budget_exhausted", "failed to reserve view budget")

    target = ctx.targets[ctx.session.target_id]
    session = ctx.session
    session._view_seq += 1
    label = f"zoom{session._view_seq:02d}"
    direction = np.asarray(position, dtype=np.float64) - np.asarray(
        target["center"], dtype=np.float64)
    norm = float(np.linalg.norm(direction))
    azimuth = math.degrees(math.atan2(float(direction[1]),
                                      float(direction[0]))) if norm > 0 else None
    elevation = (math.degrees(math.asin(max(-1.0, min(
        1.0, float(direction[2]) / norm)))) if norm > 0 else None)

    view, _arrays = render_single_pose(
        ctx, new_pose, target, session.target_id, label,
        purpose="zoom", fov_deg=float(chosen),
        azimuth_deg=azimuth, elevation_deg=elevation,
        distance=norm, width=width, height=height)
    view["zoom_of"] = str(view_id)
    view["zoom_bbox"] = pixel_bbox
    view["zoom_required_fov_deg"] = float(required_fov)
    view["target_visible"] = None
    view["visible_basis"] = "zoom"
    view["note"] = (f"Re-rendered from region {pixel_bbox} of {view_id}, "
                    f"fov {fov_src:.0f} deg -> {chosen:.0f} deg")

    return {
        "ok": True,
        "view": compact_view(view),
        "view_full": {
            "id": view["id"],
            "fov": view["fov"],
            "zoom_of": view["zoom_of"],
            "zoom_bbox": view["zoom_bbox"],
            "image": view["images"]["rgb"],
        },
        "message": view["note"],
        "remaining_views": ctx.budget().remaining_views(session.target_id),
    }
