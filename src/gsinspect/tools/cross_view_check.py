"""``cross_view_check`` tool: is a surface stable when seen from another view?"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from ..calib.baseline import baseline_percentile
from ..calib.crossview import (auto_pairs, direction_check, projected_bbox,
                               same_camera_center)
from ..calib.depth import (clamp_bbox, load_alpha, load_depth, load_rgb,
                           view_arrays)
from ..naming import safe_filename_component
from ..render.camera import intrinsics, project_points
from .base import ToolContext, tool_error

CROSS_VIEW_SCHEMA = {
    "name": "cross_view_check",
    "description": ("Reproject surface points from a region of view A into view B and compare depth and color to judge whether the surface is stable. B is optional; the tool selects view pairs with sufficient overlap and parallax automatically. Returns bidirectional depth-inconsistency fractions, color difference, abnormal flags and an illustration."),
    "parameters": {
        "type": "object",
        "properties": {
            "view_id_a": {"type": "string", "description": "view A id"},
            "bbox": {"type": "array", "items": {"type": "number"},
                     "minItems": 4, "maxItems": 4,
                     "description": "pixel box in view A [x0,y0,x1,y1]"},
            "view_id_b": {"type": "string",
                          "description": "optional view B id; auto-paired when omitted"},
        },
        "required": ["view_id_a", "bbox"],
    },
}


def _sample_rgb(rgb: np.ndarray, u: np.ndarray, v: np.ndarray,
                valid: np.ndarray) -> np.ndarray:
    height, width = rgb.shape[:2]
    iu = np.clip(np.rint(u).astype(np.int64), 0, width - 1)
    iv = np.clip(np.rint(v).astype(np.int64), 0, height - 1)
    out = rgb[iv, iu].copy()
    out[~valid] = 0.0
    return out


def _warp_b_to_a(a_view: dict[str, Any], b_view: dict[str, Any],
                 run_dir: Path, cfg: dict[str, Any],
                 bbox: tuple[int, int, int, int]
                 ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Resample B into A's bbox and return (image, colour error, valid mask)."""
    cfg_cross = cfg.get("cross_view", {})
    alpha_min = float(cfg_cross.get("alpha_min", 0.9))
    a_depth, a_alpha, a_rgb = view_arrays(run_dir, a_view)
    b_depth, b_alpha, b_rgb = view_arrays(run_dir, b_view)
    width = int(a_view["width"])
    height = int(a_view["height"])
    b_width = int(b_view["width"])
    b_height = int(b_view["height"])
    K_a = intrinsics(float(a_view["fov"]), width, height)
    K_b = intrinsics(float(b_view["fov"]), b_width, b_height)
    x0, y0, x1, y1 = bbox
    uu, vv = np.meshgrid(np.arange(x0, x1), np.arange(y0, y1))
    d = a_depth[y0:y1, x0:x1]
    a = a_alpha[y0:y1, x0:x1]
    valid = np.isfinite(d) & (a >= alpha_min) & (d > 0)
    z = np.where(valid, d, 1.0)
    cam = np.stack([(uu - K_a[0, 2]) / K_a[0, 0] * z,
                    (vv - K_a[1, 2]) / K_a[1, 1] * z,
                    z], axis=-1)
    pose_a = np.asarray(a_view["pose"], dtype=np.float64)
    points = cam @ pose_a[:3, :3].T + pose_a[:3, 3]
    u_b, v_b, z_b = project_points(
        np.asarray(b_view["pose"], dtype=np.float64),
        points.reshape(-1, 3), K_b)
    inside = (z_b > 1e-8) & (u_b >= 0) & (v_b >= 0) \
        & (u_b < b_width) & (v_b < b_height)
    inside = inside.reshape(valid.shape) & valid
    warped = np.zeros((y1 - y0, x1 - x0, 3), dtype=np.float32)
    if b_rgb is not None:
        colour = _sample_rgb(b_rgb, u_b.reshape(valid.shape),
                             v_b.reshape(valid.shape), inside)
        warped[inside] = colour[inside]
    error = np.full(valid.shape, np.nan, dtype=np.float64)
    if a_rgb is not None and b_rgb is not None:
        diff = np.abs(a_rgb[y0:y1, x0:x1] - warped).mean(axis=-1)
        error[inside] = diff[inside]
    return warped, error, inside


def _illustration(a_view: dict[str, Any], b_view: dict[str, Any],
                  run_dir: Path, cfg: dict[str, Any],
                  bbox: tuple[int, int, int, int], path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    a_depth, a_alpha, a_rgb = view_arrays(run_dir, a_view)
    x0, y0, x1, y1 = bbox
    a_crop = (a_rgb[y0:y1, x0:x1] if a_rgb is not None
              else np.zeros((y1 - y0, x1 - x0, 3), dtype=np.float32))
    warped, error, inside = _warp_b_to_a(a_view, b_view, run_dir, cfg, bbox)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(1, 3, figsize=(12, 3.6), dpi=120)
    axes[0].imshow(np.clip(a_crop, 0, 1))
    axes[0].set_title(f"A {a_view.get('id')}")
    axes[1].imshow(np.clip(warped, 0, 1))
    axes[1].set_title(f"B resampled {b_view.get('id')}")
    shown = np.where(inside, error, np.nan)
    image = axes[2].imshow(shown, cmap="inferno")
    axes[2].set_title("Colour error")
    figure.colorbar(image, ax=axes[2], fraction=0.046, pad=0.04)
    for axis in axes:
        axis.set_xticks([])
        axis.set_yticks([])
    figure.tight_layout()
    figure.savefig(path, bbox_inches="tight")
    plt.close(figure)


def _combine_flags(results: list[dict[str, Any]],
                   baseline: dict[str, Any] | None,
                   cfg: dict[str, Any]) -> list[str]:
    cross = cfg.get("cross_view", {})
    depth_abs = float(cross.get("flag_depth_inconsistent_frac", 0.15))
    color_abs = float(cross.get("flag_color_diff", 0.12))
    depth_frac = max((float(result.get("depth_inconsistent_frac") or 0.0)
                      for result in results), default=0.0)
    depth_pctl = None
    if baseline is not None:
        table = (baseline.get("cross_view") or {}).get(
            "depth_inconsistent_frac") or {}
        depth_pctl = baseline_percentile(
            {"cross_view": table}, "cross_view", depth_frac)
        # baseline_percentile expects the section node; pass the table directly
        if depth_pctl is None:
            from ..calib.baseline import percentile_from_table
            depth_pctl = percentile_from_table(table.get("percentiles", {}),
                                               depth_frac)
    colors = [float(result.get("color_diff_median") or 0.0)
              for result in results
              if result.get("color_diff_median") is not None]
    color_value = max(colors) if colors else 0.0
    color_pctl = None
    if baseline is not None:
        from ..calib.baseline import percentile_from_table
        table = (baseline.get("cross_view") or {}).get("color_diff") or {}
        color_pctl = percentile_from_table(table.get("percentiles", {}),
                                           color_value)
    flags = []
    # The full-frame baseline mixes surfaces that are not visible from both
    # views, so its upper quantiles are saturated.  We therefore use the
    # absolute threshold as the main condition and require only that the
    # measurement is above the scene median (depth) / upper quartile (colour).
    if depth_frac > depth_abs and (depth_pctl is None or depth_pctl >= 0.50):
        flags.append("depth_inconsistent")
    if color_value > color_abs and (color_pctl is None or color_pctl >= 0.75):
        flags.append("color_inconsistent")
    return flags


def cross_view_check(ctx: ToolContext, view_id_a: str,
                     bbox: list[float],
                     view_id_b: str | None = None) -> dict[str, Any]:
    if ctx.scene_state is None or ctx.session is None:
        return tool_error("no_session", "cross_view_check requires an active inspection session")
    view_a = ctx.scene_state.find_view(view_id_a)
    if view_a is None:
        return tool_error("unknown_view", f"no view with id {view_id_a!r}")
    for key in ("depth", "alpha"):
        if key not in (view_a.get("images") or {}):
            return tool_error("missing_depth",
                              f"view {view_id_a} has no depth/alpha images")
    width = int(view_a.get("width") or 0)
    height = int(view_a.get("height") or 0)
    x0, y0, x1, y1 = clamp_bbox(bbox, width, height)
    if (x1 - x0) < 4 or (y1 - y0) < 4:
        return tool_error("invalid_bbox", "bbox is empty or too small inside the image")
    session = ctx.session
    run_dir = Path(ctx.run_dir)
    pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    if view_id_b:
        view_b = ctx.scene_state.find_view(view_id_b)
        if view_b is None:
            return tool_error("unknown_view", f"no view with id {view_id_b!r}")
        if not (view_b.get("images") or {}).get("depth"):
            return tool_error("missing_depth", f"view {view_id_b} has no depth image")
        if same_camera_center(view_a, view_b):
            return tool_error(
                "insufficient_parallax",
                "Both views share the same camera centre (same station or a zoom view), so there is no parallax; "
                "use look_from with a different direction.")
        probe = direction_check(view_a, view_b, run_dir, ctx.cfg,
                                bbox=[x0, y0, x1, y1])
        cross_cfg = ctx.cfg.get("cross_view", {})
        if float(probe.get("overlap") or 0.0) < float(
                cross_cfg.get("min_overlap", 0.3)):
            return tool_error("low_overlap",
                              "view B overlaps too little with region A",
                              overlap=probe.get("overlap"),
                              hint="Choose a closer direction, or omit view_id_b for automatic pairing.")
        parallax = probe.get("parallax_median_deg")
        if parallax is None or float(parallax) < float(
                cross_cfg.get("min_parallax_deg", 10.0)):
            return tool_error(
                "insufficient_parallax",
                "insufficient parallax between the two views for this region",
                parallax_deg=parallax,
                hint="Use look_from with a different direction.")
        pairs.append((view_b, probe))
    else:
        selected, rejected = auto_pairs(
            view_a, ctx.target, session.views,
            ctx.scene_state.view_index, run_dir, ctx.cfg)
        if not selected:
            return tool_error(
                "no_auto_pair",
                "No view pair with sufficient overlap and parallax was found; use look_from with a different direction, "
                "or specify view_id_b explicitly",
                rejected=rejected[:20])
        pairs.extend(selected)
    needed = len(pairs)
    if ctx.budget().remaining_views(session.target_id) < needed:
        return tool_error("budget_exhausted",
                          f"cross_view_check requires {needed} view budget",
                          remaining_views=ctx.budget().remaining_views(
                              session.target_id))
    if not ctx.budget().reserve_views(session.target_id, needed):
        return tool_error("budget_exhausted", "failed to reserve view budget")

    results: list[dict[str, Any]] = []
    images: list[dict[str, str]] = []
    out_dir = Path(ctx.out_dir) / "views" / "cross_view"
    out_dir.mkdir(parents=True, exist_ok=True)
    for view_b, _precomputed in pairs:
        forward = direction_check(view_a, view_b, run_dir, ctx.cfg,
                                  bbox=[x0, y0, x1, y1])
        bbox_b = projected_bbox(view_a, view_b, run_dir, ctx.cfg,
                                [x0, y0, x1, y1])
        reverse = None
        if bbox_b is not None:
            reverse = direction_check(view_b, view_a, run_dir, ctx.cfg,
                                      bbox=bbox_b)
        pair = {
            "a": view_a.get("id"), "b": view_b.get("id"),
            "forward": forward, "reverse": reverse,
            "bbox_b": list(bbox_b) if bbox_b is not None else None,
        }
        results.append(pair)
        session._view_seq += 1
        label = f"cross{session._view_seq:02d}"
        figure_path = out_dir / (f"{label}_"
                                 f"{safe_filename_component(view_a.get('id'))}_"
                                 f"{safe_filename_component(view_b.get('id'))}.png")
        _illustration(view_a, view_b, run_dir, ctx.cfg,
                      (x0, y0, x1, y1), figure_path)
        pair["illustration"] = str(figure_path.relative_to(run_dir)) \
            if figure_path.is_relative_to(run_dir) else str(figure_path)
        images.append({"path": pair["illustration"],
                       "caption": f"cross_view {view_a.get('id')} ↔ "
                                  f"{view_b.get('id')}"})

    baseline = getattr(ctx.scene_state, "baseline", None)
    flags = _combine_flags(
        [direction for pair in results
         for direction in (pair["forward"], pair["reverse"])
         if direction is not None], baseline, ctx.cfg)
    measurement_ids = []
    for pair in results:
        pair["flags"] = flags
        data = {
            "a": pair["a"], "b": pair["b"],
            "bbox": [int(x0), int(y0), int(x1), int(y1)],
            "bbox_b": pair.get("bbox_b"),
            "forward": pair["forward"], "reverse": pair.get("reverse"),
            "flags": flags,
            "illustration": pair["illustration"],
        }
        measurement_ids.append(session.add_measurement(
            "cross_view_check", data, view_id=str(view_a.get("id"))))
        pair["measurement_id"] = measurement_ids[-1]
    hint = None
    tags = set(ctx.target.get("tags", []) or [])
    if tags & {"metal", "glass", "mirror"}:
        hint = "Target tags include metal/glass/mirror: view-dependent color changes on specular materials are normal."
    forward_frac = results[0]["forward"].get("depth_inconsistent_frac")
    message = (f"Checked {len(results)} view pair(s); first-direction depth inconsistency fraction "
               f"{forward_frac}. Measurement ids: {', '.join(measurement_ids)}.")
    if hint:
        message += " " + hint
    return {
        "ok": True,
        "message": message,
        "measurement_id": measurement_ids[0],
        "measurement_ids": measurement_ids,
        "measurement": results[0],
        "results": results,
        "flags": flags,
        "images": images,
        "remaining_views": ctx.budget().remaining_views(session.target_id),
    }
