"""``show_depth`` tool: pseudo-colour depth and opacity images for a view."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from ..naming import safe_filename_component
from .base import ToolContext, tool_error

SHOW_DEPTH_SCHEMA = {
    "name": "show_depth",
    "description": ("Return pseudo-color depth and opacity images for a rendered view. An optional bbox restricts statistics to that region. Two images are returned, each costing one view budget; also returns a measurement id usable by record_finding."),
    "parameters": {
        "type": "object",
        "properties": {
            "view_id": {"type": "string",
                        "description": "existing view id"},
            "bbox": {"type": "array", "items": {"type": "number"},
                     "minItems": 4, "maxItems": 4,
                     "description": "optional pixel box [x0,y0,x1,y1]"},
        },
        "required": ["view_id"],
    },
}


def _load_depth(path: Path) -> np.ndarray:
    with np.load(path) as data:
        return np.asarray(data["depth"], dtype=np.float32)


def _load_alpha(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("L"), dtype=np.float32) / 255.0


def _depth_stats(depth: np.ndarray) -> dict[str, Any]:
    valid = np.isfinite(depth)
    if not valid.any():
        return {"valid_fraction": 0.0}
    values = depth[valid]
    p10, p50, p90 = np.percentile(values, [10, 50, 90])
    return {
        "valid_fraction": float(valid.mean()),
        "depth_min_h": float(values.min()),
        "depth_p10_h": float(p10),
        "depth_median_h": float(p50),
        "depth_p90_h": float(p90),
        "depth_max_h": float(values.max()),
    }


def _depth_image(depth: np.ndarray) -> np.ndarray:
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import colormaps

    valid = np.isfinite(depth)
    rgb = np.full(depth.shape + (3,), 0.5, dtype=np.float32)
    if not valid.any():
        return (rgb * 255).astype(np.uint8)
    values = depth[valid]
    lo, hi = np.percentile(values, [2, 98])
    if not np.isfinite(lo) or not np.isfinite(hi) or hi - lo < 1e-9:
        hi = lo + 1e-6
    normalised = np.clip((depth - lo) / (hi - lo), 0.0, 1.0)
    cmap = colormaps["turbo"]
    coloured = cmap(normalised)[..., :3].astype(np.float32)
    rgb[valid] = coloured[valid]
    return (np.clip(rgb, 0.0, 1.0) * 255).astype(np.uint8)


def _alpha_image(alpha: np.ndarray) -> np.ndarray:
    values = np.clip(alpha, 0.0, 1.0)
    grey = (values * 255).astype(np.uint8)
    return np.stack([grey, grey, grey], axis=-1)


def _bbox_stats(depth: np.ndarray, alpha: np.ndarray,
                bbox: list[float]) -> dict[str, Any]:
    height, width = depth.shape
    x0, y0, x1, y1 = (float(value) for value in bbox)
    if x1 < x0:
        x0, x1 = x1, x0
    if y1 < y0:
        y0, y1 = y1, y0
    x0 = int(max(0, min(width - 1, round(x0))))
    y0 = int(max(0, min(height - 1, round(y0))))
    x1 = int(max(x0 + 1, min(width, round(x1))))
    y1 = int(max(y0 + 1, min(height, round(y1))))
    d = depth[y0:y1, x0:x1]
    a = alpha[y0:y1, x0:x1]
    valid = np.isfinite(d) & (d > 0)
    values = d[valid]
    return {
        "bbox": [x0, y0, x1, y1],
        "alpha_low_fraction": float(np.mean(a < 0.1)),
        "alpha_mean": float(np.mean(a)),
        "depth_range_h": ([float(values.min()), float(values.max())]
                          if values.size else None),
        "depth_median_h": float(np.median(values)) if values.size else None,
        "valid_fraction": float(valid.mean()),
    }


def show_depth(ctx: ToolContext, view_id: str,
               bbox: list[float] | None = None) -> dict[str, Any]:
    if ctx.scene_state is None or ctx.session is None:
        return tool_error("no_session", "show_depth requires an active inspection session")
    source = ctx.scene_state.find_view(view_id)
    if source is None:
        return tool_error("unknown_view", f"no view with id {view_id!r}")
    images = source.get("images") or {}
    if "depth" not in images or "alpha" not in images:
        return tool_error("missing_depth",
                          f"view {view_id} has no depth/alpha images")

    session = ctx.session
    if ctx.budget().remaining_views(session.target_id) < 2:
        return tool_error("budget_exhausted",
                          "show_depth requires 2 view budget units (depth image + opacity image)",
                          remaining_views=ctx.budget().remaining_views(
                              session.target_id),
                          hint="Call close_target to finish inspecting this object")

    run_dir = Path(ctx.run_dir)
    depth = _load_depth(run_dir / images["depth"])
    alpha = _load_alpha(run_dir / images["alpha"])
    if depth.shape != alpha.shape:
        return tool_error("image_size_mismatch",
                          "depth image and opacity image sizes differ")

    height, width = depth.shape
    session._view_seq += 1
    label = f"depth{session._view_seq:02d}"
    out_dir = Path(ctx.out_dir) / "views" / "depth"
    out_dir.mkdir(parents=True, exist_ok=True)
    safe_view = safe_filename_component(view_id)
    depth_path = out_dir / f"{label}_{safe_view}_depth.png"
    alpha_path = out_dir / f"{label}_{safe_view}_alpha.png"
    Image.fromarray(_depth_image(depth)).save(depth_path)
    Image.fromarray(_alpha_image(alpha)).save(alpha_path)

    if not ctx.budget().reserve_views(session.target_id, 2):
        return tool_error("budget_exhausted", "failed to reserve view budget")

    def _rel(path: Path) -> str:
        try:
            return str(path.relative_to(run_dir))
        except ValueError:
            return str(path)

    base = {
        "pose": source.get("pose"),
        "fov": source.get("fov"),
        "purpose": "depth",
        "target_id": source.get("target_id"),
        "width": width,
        "height": height,
        "azimuth_deg": source.get("azimuth_deg"),
        "elevation_deg": source.get("elevation_deg"),
    }
    depth_view = dict(base, id=f"{view_id}_depth", images={"rgb": _rel(depth_path)})
    alpha_view = dict(base, id=f"{view_id}_alpha", images={"rgb": _rel(alpha_path)})
    if ctx.scene_state is not None:
        depth_view = ctx.scene_state.register_view(depth_view)
        alpha_view = ctx.scene_state.register_view(alpha_view)
    session.add_view(depth_view)
    session.add_view(alpha_view)

    stats = _depth_stats(depth)
    stats.update({
        "alpha_mean": float(np.mean(alpha)),
        "alpha_low_fraction": float(np.mean(alpha < 0.1)),
        "source_view": str(view_id),
    })
    flags: list[str] = []
    if bbox is not None:
        if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
            return tool_error("invalid_bbox", "bbox must be [x0,y0,x1,y1]")
        region = _bbox_stats(depth, alpha, list(bbox))
        threshold = float(ctx.cfg.get("show_depth", {}).get(
            "flag_alpha_hole_frac", 0.20))
        if region["alpha_low_fraction"] >= threshold:
            flags.append("alpha_hole")
        stats["region"] = region
        stats["region"]["alpha_hole_threshold"] = threshold
    stats["flags"] = flags
    measurement_id = session.add_measurement(
        "show_depth", stats, view_id=str(view_id))

    message = (f"Returned pseudo-color depth and opacity images for {view_id}; "
               f"measurement id {measurement_id}.")
    if bbox is not None:
        region = stats["region"]
        message += (f" Low-opacity pixels in the region: {region['alpha_low_fraction']:.1%}, "
                    f"depth range {region['depth_range_h']}.")
        if flags:
            message += " Flags: " + ", ".join(flags) + "."
    return {
        "ok": True,
        "message": message,
        "views": [
            {"id": depth_view["id"], "kind": "depth",
             "image": depth_view["images"]["rgb"]},
            {"id": alpha_view["id"], "kind": "alpha",
             "image": alpha_view["images"]["rgb"]},
        ],
        "measurement_id": measurement_id,
        "measurement": stats,
        "remaining_views": ctx.budget().remaining_views(session.target_id),
    }
