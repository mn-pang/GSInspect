"""``depth_layers`` tool: is a region one clean surface or several layers?"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from ..calib.baseline import baseline_percentile
from ..calib.depth import (clamp_bbox, crop_intrinsics, depth_edge_mask,
                           load_alpha, load_depth, load_rgb)
from ..naming import safe_filename_component
from ..render.camera import intrinsics
from .base import ToolContext, tool_error

DEPTH_LAYERS_SCHEMA = {
    "name": "depth_layers",
    "description": ("Check whether a pixel region of a view has multiple surface layers or diffuse depth along the view ray. Returns the valid-pixel fraction, fraction of pixels with two or more layers, median/p90 relative depth spread and scene percentile, median layer gap and abnormal flags; the attached figure (RGB/spread heatmap/layer-count map) counts as one view budget."),
    "parameters": {
        "type": "object",
        "properties": {
            "view_id": {"type": "string", "description": "existing view id"},
            "bbox": {"type": "array", "items": {"type": "number"},
                     "minItems": 4, "maxItems": 4,
                     "description": "pixel box [x0,y0,x1,y1]"},
        },
        "required": ["view_id", "bbox"],
    },
}


def _load_source(ctx: ToolContext, view_id: str):
    source = ctx.scene_state.find_view(view_id)
    if source is None:
        return None, tool_error("unknown_view", f"no view with id {view_id!r}")
    images = source.get("images") or {}
    if not {"depth", "alpha"}.issubset(images):
        return None, tool_error("missing_depth",
                                f"view {view_id} has no depth/alpha images")
    return source, None


def _peak_stats(weights: np.ndarray, layer_depths: np.ndarray,
                min_weight: float, min_gap: float
                ) -> tuple[int, list[float]]:
    """Merge active layers per pixel and return (peak count, peak depths)."""
    active = np.nonzero(weights >= float(min_weight))[0]
    if active.size == 0:
        return 0, []
    peaks: list[list[float]] = []
    current: list[float] = []
    last_depth = None
    for index in active:
        depth = float(layer_depths[index])
        if current and last_depth is not None and abs(depth - last_depth) >= float(min_gap):
            peaks.append(current)
            current = []
        current.append(float(index))
        last_depth = depth
    if current:
        peaks.append(current)
    depths = []
    for peak in peaks:
        indices = np.asarray(peak, dtype=np.int64)
        w = weights[indices]
        if float(w.sum()) < float(min_weight):
            continue
        depth = float(np.sum(w * layer_depths[indices]) / max(w.sum(), 1e-8))
        depths.append(depth)
    return len(depths), depths


def _illustration(rgb: np.ndarray, spread: np.ndarray, layers: np.ndarray,
                  valid: np.ndarray, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(1, 3, figsize=(12, 3.6), dpi=120)
    axes[0].imshow(np.clip(rgb, 0, 1))
    axes[0].set_title("RGB crop")
    heat = np.where(valid, spread, np.nan)
    image = axes[1].imshow(heat, cmap="turbo", vmin=0.0,
                           vmax=max(0.02, float(np.nanpercentile(heat, 99))
                                    if np.isfinite(heat).any() else 0.2))
    axes[1].set_title("Relative depth spread")
    figure.colorbar(image, ax=axes[1], fraction=0.046, pad=0.04)
    layer_image = np.where(valid, layers, np.nan)
    axes[2].imshow(layer_image, cmap="magma", vmin=1,
                   vmax=max(2, int(np.nanmax(layer_image))
                            if np.isfinite(layer_image).any() else 2))
    axes[2].set_title("Layer count")
    for axis in axes:
        axis.set_xticks([])
        axis.set_yticks([])
    figure.tight_layout()
    figure.savefig(path, bbox_inches="tight")
    plt.close(figure)


def depth_layers(ctx: ToolContext, view_id: str,
                 bbox: list[float]) -> dict[str, Any]:
    if ctx.scene_state is None or ctx.session is None:
        return tool_error("no_session", "depth_layers requires an active inspection session")
    source, error = _load_source(ctx, view_id)
    if error is not None:
        return error
    session = ctx.session
    if ctx.budget().remaining_views(session.target_id) < 1:
        return tool_error("budget_exhausted", "depth_layers requires 1 view budget",
                          remaining_views=0,
                          hint="Call close_target to finish inspecting this object")
    cfg = ctx.cfg.get("depth_layers", {})
    alpha_min = float(cfg.get("alpha_min", 0.9))
    n_slabs = max(4, int(cfg.get("n_slabs", 32)))
    pad = float(cfg.get("slab_pad_h", 0.05))
    min_weight = float(cfg.get("layer_min_weight", 0.2))
    min_gap = float(cfg.get("layer_min_gap_h", 0.03))
    edge_grad = float(cfg.get("edge_grad_rel", 0.05))
    edge_dilate = int(cfg.get("edge_dilate_px", 3))

    run_dir = Path(ctx.run_dir)
    images = source.get("images") or {}
    width = int(source.get("width") or 0)
    height = int(source.get("height") or 0)
    depth = load_depth(run_dir / images["depth"])
    alpha = load_alpha(run_dir / images["alpha"])
    rgb = load_rgb(run_dir / images["rgb"]) if images.get("rgb") else None
    if depth.shape != (height, width) or alpha.shape != (height, width):
        return tool_error("image_size_mismatch", "view image size does not match the recorded size")
    x0, y0, x1, y1 = clamp_bbox(bbox, width, height)
    if (x1 - x0) < 4 or (y1 - y0) < 4:
        return tool_error("invalid_bbox", "bbox is empty or too small inside the image")
    K = intrinsics(float(source["fov"]), width, height)
    pose = np.asarray(source["pose"], dtype=np.float64)
    moments = ctx.renderer.render_feature_moments(
        pose, width, height, K=K)
    expected = moments["expected_depth"].astype(np.float64)
    relative = moments["relative_spread"].astype(np.float64)
    edges = depth_edge_mask(expected, alpha, edge_grad, edge_dilate, alpha_min)
    inside = np.zeros_like(alpha, dtype=bool)
    inside[y0:y1, x0:x1] = True
    valid_full = inside & ~edges & (alpha >= alpha_min)
    valid = valid_full[y0:y1, x0:x1]
    n_bbox = int((x1 - x0) * (y1 - y0))
    if int(valid.sum()) < 20:
        return tool_error("insufficient_pixels",
                          "too few valid pixels inside bbox for layer statistics",
                          valid_pixels=int(valid.sum()))
    values = expected[y0:y1, x0:x1][valid]
    z_lo = float(np.percentile(values, 2)) - pad
    z_hi = float(np.percentile(values, 98)) + pad
    if not np.isfinite(z_lo) or not np.isfinite(z_hi) or z_hi <= z_lo:
        return tool_error("invalid_depth_range", "invalid depth range")
    edges_z = np.linspace(z_lo, z_hi, n_slabs + 1)
    slabs = [0.5 * (edges_z[:-1] + edges_z[1:])]
    depths_all = ctx.renderer.camera_depths_canon(pose)
    masks = [depths_all < z_lo]
    for index in range(n_slabs):
        masks.append((depths_all >= edges_z[index])
                     & (depths_all < edges_z[index + 1]))
    masks.append(depths_all >= z_hi)
    # Representative depth of each layer: the median of the actual Gaussian
    # centre depths.  For front/back layers this avoids compressing the layer
    # gap to the padded range edge.
    layer_depths = []
    for index, mask in enumerate(masks):
        if bool(np.any(mask)):
            layer_depths.append(float(np.median(depths_all[mask])))
        elif index == 0:
            layer_depths.append(float(z_lo - pad))
        elif index == len(masks) - 1:
            layer_depths.append(float(z_hi + pad))
        else:
            layer_depths.append(float(slabs[0][index - 1]))
    layer_depths = np.asarray(layer_depths, dtype=np.float64)
    crop_w, crop_h = x1 - x0, y1 - y0
    K_crop = crop_intrinsics(K, (x0, y0, x1, y1))
    alphas = []
    for mask in masks:
        if not bool(np.any(mask)):
            alphas.append(np.zeros((crop_h, crop_w), dtype=np.float32))
            continue
        alphas.append(ctx.renderer.render_alpha(
            pose, crop_w, crop_h, K=K_crop, indices=mask))
    alpha_stack = np.stack(alphas, axis=0).astype(np.float64)
    transmittance = np.ones((crop_h, crop_w), dtype=np.float64)
    weights = np.empty_like(alpha_stack)
    for index in range(alpha_stack.shape[0]):
        weights[index] = alpha_stack[index] * transmittance
        transmittance *= (1.0 - alpha_stack[index])
    sum_w = weights.sum(axis=0)
    full_alpha = alpha[y0:y1, x0:x1].astype(np.float64)
    alpha_diff = np.abs(sum_w - full_alpha)

    layer_count = np.zeros((crop_h, crop_w), dtype=np.int16)
    gaps: list[float] = []
    flat_valid = np.flatnonzero(valid.reshape(-1))
    weights_flat = weights.reshape(weights.shape[0], -1)
    for flat_index in flat_valid:
        count, peaks = _peak_stats(
            weights_flat[:, flat_index], layer_depths, min_weight, min_gap)
        layer_count.reshape(-1)[flat_index] = count
        for a, b in zip(peaks, peaks[1:]):
            gaps.append(float(b - a))
    layer_values = layer_count[valid]
    spread_values = relative[y0:y1, x0:x1][valid]
    multi_layer_frac = float(np.mean(layer_values >= 2))
    spread_median = float(np.median(spread_values))
    spread_p90 = float(np.percentile(spread_values, 90))
    gap_median = float(np.median(gaps)) if gaps else None
    baseline = getattr(ctx.scene_state, "baseline", None)
    spread_pctl = (baseline_percentile(baseline, "depth_spread", spread_p90)
                   if baseline else None)
    flag_multi = multi_layer_frac > float(
        cfg.get("flag_multi_layer_frac", 0.15))
    spread_abs = cfg.get("flag_spread_abs")
    flag_diffuse = False
    if spread_abs is not None:
        flag_diffuse = spread_p90 > float(spread_abs)
    if spread_pctl is not None:
        # Relative condition; combine with the absolute threshold when set.
        relative_ok = spread_pctl >= 0.90
        absolute_ok = (spread_abs is not None
                       and spread_p90 > float(spread_abs))
        flag_diffuse = (relative_ok and absolute_ok) \
            if spread_abs is not None else relative_ok
    flags = []
    if flag_multi:
        flags.append("multi_layer")
    if flag_diffuse:
        flags.append("diffuse_depth")
    if not ctx.budget().reserve_views(session.target_id, 1):
        return tool_error("budget_exhausted", "failed to reserve view budget")
    session._view_seq += 1
    label = f"layers{session._view_seq:02d}"
    out_dir = Path(ctx.out_dir) / "views" / "depth_layers"
    out_dir.mkdir(parents=True, exist_ok=True)
    figure_path = out_dir / f"{label}_{safe_filename_component(view_id)}.png"
    display_rgb = (rgb[y0:y1, x0:x1] if rgb is not None
                   else np.zeros((crop_h, crop_w, 3), dtype=np.float32))
    _illustration(display_rgb, relative[y0:y1, x0:x1], layer_count,
                  valid, figure_path)

    def _rel(path: Path) -> str:
        try:
            return str(path.relative_to(run_dir))
        except ValueError:
            return str(path)

    stats = {
        "view_id": str(view_id),
        "bbox": [int(x0), int(y0), int(x1), int(y1)],
        "valid_pixel_fraction": float(valid.sum() / max(n_bbox, 1)),
        "valid_pixels": int(valid.sum()),
        "n_layers": int(alpha_stack.shape[0]),
        "depth_range_h": [float(z_lo), float(z_hi)],
        "multi_layer_frac": multi_layer_frac,
        "layer_gap_median_h": gap_median,
        "spread_median": spread_median,
        "spread_p90": spread_p90,
        "spread_p90_scene_percentile": spread_pctl,
        "alpha_sum_diff_median": float(np.median(alpha_diff)),
        "alpha_sum_diff_p95": float(np.percentile(alpha_diff, 95)),
        "flags": flags,
        "illustration": _rel(figure_path),
        "baseline_present": bool(baseline),
    }
    measurement_id = session.add_measurement(
        "depth_layers", stats, view_id=str(view_id))
    hint = None
    tags = set(ctx.target.get("tags", []) or [])
    if tags & {"glass", "mirror"}:
        hint = "Target tags include glass/mirror: transparent or reflective materials naturally produce multiple layers; judge together with appearance."
    message = (f"Measured region of {view_id}: pixels with two or more layers {multi_layer_frac:.2%}, "
               f"relative depth spread median {spread_median:.3f}, p90 "
               f"{spread_p90:.3f}. Measurement id: {measurement_id}.")
    if hint:
        message += " " + hint
    return {
        "ok": True,
        "message": message,
        "measurement_id": measurement_id,
        "measurement": stats,
        "images": [{"path": _rel(figure_path),
                    "caption": f"depth_layers {view_id}"}],
        "remaining_views": ctx.budget().remaining_views(session.target_id),
    }
