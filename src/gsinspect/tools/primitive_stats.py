"""``primitive_stats`` tool: Gaussian statistics inside a target or bbox."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from ..calib.depth import clamp_bbox, load_alpha, load_depth
from ..calib.stats import value_to_percentile
from ..inventory.risk import (long_needle_axis_threshold,
                              primitive_stats as _primitive_stats)
from ..render.camera import intrinsics, project_points
from .base import ToolContext, tool_error

PRIMITIVE_STATS_SCHEMA = {
    "name": "primitive_stats",
    "description": ("Compute Gaussian primitive statistics inside the target bounding box (or a local region from a view bbox): count, scale, anisotropy, needle fraction, long-needle fraction, low-opacity fraction and density, with scene-baseline percentiles and abnormal flags. Returns a measurement id usable by record_finding."),
    "parameters": {
        "type": "object",
        "properties": {
            "target_id": {"type": "string",
                          "description": "target id from inventory_merged.json"},
            "view_id": {"type": "string",
                        "description": "optional: only count local Gaussians projected into this view bbox"},
            "bbox": {"type": "array", "items": {"type": "number"},
                     "minItems": 4, "maxItems": 4,
                     "description": "pixel box in the view [x0,y0,x1,y1]"},
        },
        "required": ["target_id"],
    },
}


def _component_percentile(baseline: dict[str, Any] | None, key: str,
                          value: float | None) -> float | None:
    if baseline is None or value is None:
        return None
    node = (baseline.get("object_stats") or {}).get("components", {}).get(key)
    if not node:
        return None
    return value_to_percentile(value, node.get("values") or [])


def _percentiles(baseline: dict[str, Any] | None,
                 stats: dict[str, Any]) -> dict[str, float | None]:
    return {
        key: _component_percentile(baseline, key, stats.get(key))
        for key in ("needle_frac", "long_needle_frac", "oversize_frac",
                    "low_opacity_frac", "density")
    }


def _above(value: float | None, percentile: float | None, threshold_pct: float,
           absolute: float | None) -> bool:
    if value is None or percentile is None:
        return False
    relative = percentile * 100.0 >= float(threshold_pct)
    if absolute is None:
        return relative
    return relative and float(value) > float(absolute)


def _below(value: float | None, percentile: float | None, threshold_pct: float,
           absolute: float | None) -> bool:
    if value is None or percentile is None:
        return False
    relative = percentile * 100.0 <= float(threshold_pct)
    if absolute is None:
        return relative
    return relative and float(value) < float(absolute)


def _flags(stats: dict[str, Any], percentiles: dict[str, float | None],
           cfg: dict[str, Any]) -> list[str]:
    primitive_cfg = cfg.get("primitive_stats", {})
    high = float(primitive_cfg.get("flag_pct_hi", 90))
    low = float(primitive_cfg.get("flag_pct_lo", 10))
    flags = []
    if _above(stats.get("long_needle_frac"),
              percentiles.get("long_needle_frac"), high,
              primitive_cfg.get("flag_long_needle_abs")):
        flags.append("needle_abnormal")
    if _above(stats.get("oversize_frac"), percentiles.get("oversize_frac"),
              high, primitive_cfg.get("flag_oversize_abs")):
        flags.append("oversize_abnormal")
    if _above(stats.get("low_opacity_frac"),
              percentiles.get("low_opacity_frac"), high,
              primitive_cfg.get("flag_low_opacity_abs")):
        flags.append("low_opacity_abnormal")
    if _below(stats.get("density"), percentiles.get("density"), low,
              primitive_cfg.get("flag_sparse_abs")):
        flags.append("sparse")
    return flags


def _local_stats(ctx: ToolContext, target: dict[str, Any], view_id: str,
                 bbox: list[float], cfg: dict[str, Any],
                 long_axis: float | None) -> tuple[dict[str, Any], dict[str, Any]]:
    scene = ctx.scene_state
    view = scene.find_view(view_id)
    if view is None:
        raise ValueError(f"unknown view {view_id}")
    images = view.get("images") or {}
    if "depth" not in images:
        raise ValueError("view has no depth image")
    width = int(view["width"])
    height = int(view["height"])
    x0, y0, x1, y1 = clamp_bbox(bbox, width, height)
    run_dir = Path(ctx.run_dir)
    depth = load_depth(run_dir / images["depth"])
    alpha = load_alpha(run_dir / images["alpha"])
    K = intrinsics(float(view["fov"]), width, height)
    pose = np.asarray(view["pose"], dtype=np.float64)
    means = scene.means_canon()
    u, v, z = project_points(pose, means.astype(np.float64), K)
    inside = (z > 1e-8) & (u >= x0) & (u < x1) & (v >= y0) & (v < y1)
    if not inside.any():
        return {}, {"view_id": view_id, "bbox": [x0, y0, x1, y1],
                    "count": 0}
    iu = np.clip(np.rint(u).astype(np.int64), 0, width - 1)
    iv = np.clip(np.rint(v).astype(np.int64), 0, height - 1)
    rendered = depth[iv, iu]
    tol = float(cfg.get("primitive_stats", {}).get("local_depth_tol_h", 0.05))
    near = np.isfinite(rendered) & (np.abs(z - rendered) <= tol)
    mask = inside & near
    count = int(mask.sum())
    if count == 0:
        return {}, {"view_id": view_id, "bbox": [x0, y0, x1, y1],
                    "count": 0}
    s = ctx.scene_state.cloud.scales[mask]
    o = ctx.scene_state.cloud.opacities[mask]
    extent = np.asarray(target.get("extent") or [0.1, 0.1, 0.1],
                        dtype=np.float64)
    object_min = float(np.min(extent))
    oversize_frac = float((s.max(axis=1) > 0.5 * object_min).mean())
    anisotropy = s.max(axis=1) / np.maximum(s.min(axis=1), 1e-12)
    needle = anisotropy > float(cfg.get("primitive_stats", {}).get(
        "needle_anisotropy", 10.0))
    opacity_weight = float(np.sum(o))
    long_needle_frac = None
    if long_axis is not None and opacity_weight > 0:
        long_needle = needle & (s.max(axis=1) > float(long_axis))
        long_needle_frac = float(np.sum(o[long_needle]) / opacity_weight)
    z_med = float(np.median(z[mask]))
    pixel_area = ((x1 - x0) * (y1 - y0)) / (K[0, 0] ** 2) * z_med ** 2
    thickness = 2.0 * tol
    volume = float(max(pixel_area * thickness, 1e-9))
    stats = {
        "count": count,
        "low_opacity_frac": float((o < 0.1).mean()),
        "scale_median": float(np.median(np.linalg.norm(s, axis=1))),
        "anisotropy_p95": float(np.percentile(anisotropy, 95)),
        "needle_frac": float(needle.mean()),
        "long_needle_frac": long_needle_frac,
        "oversize_frac": oversize_frac,
        "density": float(count / volume),
        "volume": volume,
        "opacity_weight": opacity_weight,
    }
    local = {
        "view_id": view_id,
        "bbox": [int(x0), int(y0), int(x1), int(y1)],
        "count": count,
        "depth_tol_h": tol,
        "depth_median_h": z_med,
        "volume_h3": volume,
    }
    return stats, local


def primitive_stats(ctx: ToolContext, target_id: str,
                    view_id: str | None = None,
                    bbox: list[float] | None = None) -> dict[str, Any]:
    if target_id not in ctx.targets:
        return tool_error("unknown_target",
                          f"no target with id {target_id!r}",
                          available=sorted(ctx.targets)[:20])
    if ctx.scene_state is None or ctx.session is None:
        return tool_error("no_session", "primitive_stats requires an active inspection session")
    target = ctx.targets[target_id]
    if target.get("center") is None or target.get("extent") is None:
        return tool_error("no_geometry",
                          f"target {target_id} has no 3-D centre/extent")
    if (view_id is None) != (bbox is None):
        return tool_error("invalid_arguments",
                          "view_id and bbox must be given together or omitted together")
    cfg = ctx.cfg
    primitive_cfg = cfg.get("primitive_stats", {})
    needle_anisotropy = float(primitive_cfg.get("needle_anisotropy", 10.0))
    baseline = getattr(ctx.scene_state, "baseline", None)
    long_axis = None
    if baseline is not None:
        long_axis = (baseline.get("long_axis") or {}).get("threshold_h")
    if long_axis is None:
        long_axis = long_needle_axis_threshold(
            ctx.scene_state.cloud.scales, needle_anisotropy,
            float(primitive_cfg.get("long_needle_axis_pct", 95)))
    oversize = float(cfg.get("risk", {}).get("oversize_scale_frac", 0.5))
    local_doc = None
    if view_id is not None and bbox is not None:
        try:
            stats, local_doc = _local_stats(
                ctx, target, view_id, bbox, cfg, long_axis)
        except Exception as exc:
            return tool_error("local_stats_failed",
                              f"local statistics failed: {type(exc).__name__}: {exc}")
        if not stats:
            return tool_error("no_gaussians",
                              "no Gaussians in this view bbox satisfy the depth condition",
                              local=local_doc)
    else:
        stats = _primitive_stats(
            target, ctx.scene_state.means_canon(),
            ctx.scene_state.cloud.opacities, ctx.scene_state.cloud.scales,
            oversize, needle_anisotropy=needle_anisotropy,
            long_needle_axis=long_axis)
        baseline_density = ctx.scene_state.density_baseline()
        stats["density_rel"] = (stats["density"] / baseline_density
                                if baseline_density > 0 else None)
    percentiles = _percentiles(baseline, stats)
    flags = _flags(stats, percentiles, cfg)
    stats["flags"] = flags
    stats["percentiles"] = percentiles
    stats["long_needle_axis_h"] = long_axis
    stats["baseline_present"] = bool(baseline)
    if local_doc is not None:
        stats["local"] = local_doc
    measurement_id = ctx.session.add_measurement(
        "primitive_stats", dict(stats), view_id=view_id)
    where = "target region" if local_doc is None else f"local region ({view_id})"
    message = (f"{where}: {stats['count']} Gaussians; long-needle fraction "
               f"{stats['long_needle_frac'] if stats['long_needle_frac'] is not None else 'n/a'}, "
               f"needle fraction {stats['needle_frac']:.3f}, low-opacity fraction "
               f"{stats['low_opacity_frac']:.3f}, anisotropy p95 "
               f"{stats['anisotropy_p95']:.1f}; flags "
               f"{', '.join(flags) if flags else 'none'}.")
    return {
        "ok": True,
        "target_id": target_id,
        "target_name": target.get("name"),
        "measurement_id": measurement_id,
        "stats": stats,
        "message": message,
        "windowing": "local" if local_doc is not None else "target",
    }
