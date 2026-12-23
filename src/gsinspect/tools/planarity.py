"""``planarity`` tool: measure whether a wall/floor renders flat."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from ..calib.depth import load_alpha, load_depth
from ..planning.candidates import target_ball_radius
from ..planning.orbit import evaluate_target
from ..naming import safe_filename_component
from ..render.camera import intrinsics
from .base import ToolContext, tool_error
from .views import render_accepted_views

PLANARITY_SCHEMA = {
    "name": "planarity",
    "description": ("Surface objects with a plane field only: measure wall/floor planarity using depth maps saved during the survey stage. Returns residual statistics, connected components above tolerance, a deviation heatmap and an evidence view."),
    "parameters": {
        "type": "object",
        "properties": {
            "target_id": {"type": "string",
                          "description": "surface target id, e.g. w01 / floor"},
        },
        "required": ["target_id"],
    },
}


def _plane_basis(normal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    normal = normal / max(float(np.linalg.norm(normal)), 1e-12)
    up = np.array([0.0, 0.0, 1.0])
    tangent = np.cross(normal, up)
    if float(np.linalg.norm(tangent)) < 1e-8:
        tangent = np.array([1.0, 0.0, 0.0])
        tangent = tangent - normal * float(normal @ tangent)
    tangent = tangent / max(float(np.linalg.norm(tangent)), 1e-12)
    bitangent = np.cross(normal, tangent)
    return tangent, bitangent


def _robust_plane_fit(coords: np.ndarray, values: np.ndarray
                      ) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Fit value = a*x + b*y + c with a few robust reweighting passes."""
    design = np.column_stack([coords[:, 0], coords[:, 1],
                              np.ones(coords.shape[0])])
    weights = np.ones(coords.shape[0], dtype=np.float64)
    coefficients = np.zeros(3, dtype=np.float64)
    for _ in range(4):
        weighted = design * weights[:, None]
        normal_matrix = weighted.T @ design
        rhs = weighted.T @ values
        try:
            coefficients = np.linalg.solve(normal_matrix, rhs)
        except np.linalg.LinAlgError:
            coefficients = np.linalg.lstsq(design, values, rcond=None)[0]
            break
        residual = values - design @ coefficients
        median = float(np.median(residual))
        mad = float(np.median(np.abs(residual - median))) * 1.4826
        if mad < 1e-9:
            break
        weights = 1.0 / (1.0 + (residual / (2.5 * mad)) ** 2)
    residual = values - design @ coefficients
    return coefficients, residual, {"weights_min": float(weights.min()),
                                    "weights_max": float(weights.max())}


def _connected_components(mask: np.ndarray
                          ) -> list[dict[str, Any]]:
    from scipy import ndimage
    labels, count = ndimage.label(mask)
    out = []
    for label in range(1, count + 1):
        ys, xs = np.nonzero(labels == label)
        out.append({"label": label, "cells": int(ys.size),
                    "ys": ys, "xs": xs})
    return out


def _render_spot(ctx: ToolContext, target: dict[str, Any],
                 centre: list[float], extent: list[float],
                 remaining: int, limit: int = 1) -> list[dict[str, Any]]:
    if remaining <= 0 or limit <= 0:
        return []
    fake = {"id": target.get("id"), "name": target.get("name"),
            "kind": "surface", "center": centre, "extent": extent,
            "tags": target.get("tags", [])}
    accepted, _entries, _counts = evaluate_target(
        fake, ctx.cfg, ctx.freespace, ctx.renderer.render,
        azimuths_deg=[0.0, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0],
        elevations_deg=[0.0, 20.0])
    if not accepted:
        return []
    accepted = accepted[:min(remaining, limit)]
    if not ctx.budget().reserve_views(ctx.session.target_id, len(accepted)):
        return []
    views, _arrays = render_accepted_views(
        ctx, accepted, fake, str(target.get("id")), purpose="planarity")
    return views


def planarity(ctx: ToolContext, target_id: str) -> dict[str, Any]:
    if ctx.scene_state is None or ctx.session is None:
        return tool_error("no_session", "planarity requires an active inspection session")
    target = ctx.targets.get(target_id)
    if target is None:
        return tool_error("unknown_target", f"no target with id {target_id!r}")
    if target.get("kind") != "surface" or not target.get("plane"):
        return tool_error("not_surface",
                          "planarity only accepts surface objects with a plane field")
    cfg = ctx.cfg.get("planarity", {})
    cell_h = float(cfg.get("cell_h", 0.025))
    band_h = float(cfg.get("band_h", 0.06))
    max_range = float(cfg.get("max_range_h", 1.5))
    max_incidence = float(cfg.get("max_incidence_deg", 75.0))
    min_points = int(cfg.get("min_points_per_cell", 5))
    tol_h = float(cfg.get("tol_h", 0.015))
    rough_limit = float(cfg.get("flag_rough_frac", 0.10))
    spot_views = int(cfg.get("spot_views", 1))
    alpha_min = float(ctx.cfg.get("render", {}).get("alpha_threshold", 0.05))
    alpha_min = max(alpha_min, 0.5)

    normal = np.asarray(target["plane"]["normal"], dtype=np.float64)
    normal = normal / max(float(np.linalg.norm(normal)), 1e-12)
    offset = float(target["plane"]["offset"])
    tangent, bitangent = _plane_basis(normal)
    run_dir = Path(ctx.run_dir)

    survey_views = [view for view in ctx.scene_state.view_index.values()
                    if view.get("purpose") == "survey"
                    and (view.get("images") or {}).get("depth")]
    survey_views.sort(key=lambda view: str(view.get("id")))
    all_points: list[np.ndarray] = []
    all_d: list[np.ndarray] = []
    candidates = 0
    excluded_band = 0
    used_views = 0
    for view in survey_views:
        images = view.get("images") or {}
        depth = load_depth(run_dir / images["depth"])
        alpha = load_alpha(run_dir / images["alpha"])
        height, width = depth.shape
        K = intrinsics(float(view["fov"]), width, height)
        pose = np.asarray(view["pose"], dtype=np.float64)
        u, v = np.meshgrid(np.arange(width), np.arange(height))
        valid = np.isfinite(depth) & (alpha >= alpha_min) & (depth > 0) \
            & (depth <= max_range)
        if not valid.any():
            continue
        ray_cam = np.stack([(u - K[0, 2]) / K[0, 0],
                            (v - K[1, 2]) / K[1, 1],
                            np.ones_like(u, dtype=np.float64)], axis=-1)
        ray_cam /= np.maximum(np.linalg.norm(ray_cam, axis=-1, keepdims=True),
                              1e-12)
        ray_world = ray_cam @ pose[:3, :3].T
        incidence = np.degrees(np.arccos(np.clip(
            np.abs(ray_world @ normal), 0.0, 1.0)))
        valid &= incidence <= max_incidence
        if not valid.any():
            continue
        z = depth[valid]
        x = (u[valid] - K[0, 2]) / K[0, 0] * z
        y = (v[valid] - K[1, 2]) / K[1, 1] * z
        points = np.stack([x, y, z], axis=1) @ pose[:3, :3].T + pose[:3, 3]
        candidates += int(points.shape[0])
        d = points @ normal - offset
        inside = np.abs(d) <= band_h
        excluded_band += int((~inside).sum())
        if inside.any():
            all_points.append(points[inside])
            all_d.append(d[inside])
            used_views += 1
    if not all_points:
        return tool_error("no_surface_points",
                          "no surface points inside the plane band were found in survey views",
                          band_h=band_h)
    points = np.concatenate(all_points, axis=0)
    d_values = np.concatenate(all_d, axis=0)
    coords = np.stack([points @ tangent, points @ bitangent], axis=1)
    if bool(cfg.get("restrict_to_target", True)) and target.get("center"):
        center = np.asarray(target["center"], dtype=np.float64)
        extent = np.asarray(target.get("extent") or [0.4, 0.4, 0.4],
                            dtype=np.float64)
        center_uv = np.array([center @ tangent, center @ bitangent])
        half_uv = 0.5 * np.array([
            np.sum(np.abs(extent * tangent)),
            np.sum(np.abs(extent * bitangent)),
        ])
        inside_patch = np.all(
            np.abs(coords - center_uv) <= half_uv + 1e-9, axis=1)
        points = points[inside_patch]
        d_values = d_values[inside_patch]
        coords = coords[inside_patch]
        if coords.shape[0] < min_points * 8:
            return tool_error("too_few_patch_points",
                              "too few surface points inside the target patch; increase extent or "
                              "disable restrict_to_target")
    if coords.shape[0] == 0:
        return tool_error("no_surface_points", "no surface points inside the plane band")
    grid_min = coords.min(axis=0) - cell_h
    grid_index = np.floor((coords - grid_min) / cell_h).astype(np.int64)
    max_index = grid_index.max(axis=0) + 1
    nx, ny = int(max_index[0]), int(max_index[1])
    if nx * ny > 4_000_000:
        return tool_error("grid_too_large", "planarity grid is too large; increase cell_h")
    flat_index = grid_index[:, 1] * nx + grid_index[:, 0]
    order = np.argsort(flat_index, kind="mergesort")
    sorted_index = flat_index[order]
    sorted_d = d_values[order]
    unique, starts = np.unique(sorted_index, return_index=True)
    stops = np.concatenate([starts[1:], [sorted_index.size]])
    cell_values = np.full((ny, nx), np.nan, dtype=np.float64)
    cell_counts = np.zeros((ny, nx), dtype=np.int64)
    cell_coord = np.zeros((ny, nx, 2), dtype=np.float64)
    for idx, start, stop in zip(unique, starts, stops):
        values = sorted_d[start:stop]
        iy, ix = divmod(int(idx), nx)
        cell_counts[iy, ix] = values.size
        if values.size >= min_points:
            cell_values[iy, ix] = float(np.median(values))
    valid_cells = np.isfinite(cell_values)
    n_cells_total = int(nx * ny)
    if int(valid_cells.sum()) < 8:
        return tool_error("too_few_cells",
                          "too few cells with data to fit a plane",
                          valid_cells=int(valid_cells.sum()))
    ys, xs = np.nonzero(valid_cells)
    coords_valid = np.stack([
        grid_min[0] + (xs + 0.5) * cell_h,
        grid_min[1] + (ys + 0.5) * cell_h], axis=1)
    coefficients, residual, fit_info = _robust_plane_fit(
        coords_valid, cell_values[valid_cells])
    abs_residual = np.abs(residual)
    rms = float(np.sqrt(np.mean(residual ** 2)))
    p95 = float(np.percentile(abs_residual, 95))
    rough_frac = float(np.mean(abs_residual > tol_h))
    exceed = np.zeros((ny, nx), dtype=bool)
    exceed[ys, xs] = abs_residual > tol_h
    components = _connected_components(exceed)
    components.sort(key=lambda item: (-item["cells"], item["label"]))
    component_docs = []
    for component in components:
        ys_c, xs_c = component["ys"], component["xs"]
        # Map component cells to their residual values through (y,x).
        values = []
        centres = []
        for y, x in zip(ys_c, xs_c):
            hit = np.nonzero((ys == y) & (xs == x))[0]
            if hit.size == 0:
                continue
            value = float(abs_residual[hit[0]])
            values.append(value)
            cu = grid_min[0] + (x + 0.5) * cell_h
            cv = grid_min[1] + (y + 0.5) * cell_h
            plane_d = float(np.median(cell_values[y, x]))
            centre = tangent * cu + bitangent * cv + normal * plane_d
            centres.append(centre)
        if not values:
            continue
        component_docs.append({
            "cells": int(len(values)),
            "area_h2": float(len(values) * cell_h ** 2),
            "peak_h": float(max(values)),
            "centre": [float(v) for v in np.mean(np.stack(centres), axis=0)],
        })
    # Surface thickness: opacity-weighted std of Gaussian centres in band.
    means = ctx.scene_state.means_canon()
    gaussian_d = means @ normal - offset
    in_band = np.abs(gaussian_d) <= band_h
    thickness = None
    if in_band.any():
        weights = ctx.scene_state.cloud.opacities[in_band]
        values = gaussian_d[in_band]
        if float(weights.sum()) > 0:
            mean = float(np.sum(weights * values) / np.sum(weights))
            variance = float(np.sum(weights * (values - mean) ** 2)
                             / np.sum(weights))
            thickness = float(np.sqrt(max(variance, 0.0)))
    flags = ["nonplanar"] if rough_frac > rough_limit else []
    remaining = ctx.budget().remaining_views(ctx.session.target_id)
    spot_view_docs = []
    if spot_views > 0 and component_docs:
        for component in component_docs[:spot_views]:
            views = _render_spot(
                ctx, target, component["centre"],
                [0.15, 0.15, 0.15], remaining)
            if not views:
                break
            remaining -= len(views)
            spot_view_docs.append({
                "component": component,
                "view_ids": [view["id"] for view in views],
                "images": [(view.get("images") or {}).get("rgb")
                           for view in views],
            })
    heatmap_path = Path(ctx.out_dir) / "views" / "planarity" \
        / f"{safe_filename_component(target_id)}_heatmap.png"
    _heatmap(cell_values, residual, valid_cells, ys, xs, tol_h, heatmap_path)
    stats = {
        "target_id": target_id,
        "n_survey_views": used_views,
        "candidate_points": int(candidates),
        "band_points": int(points.shape[0]),
        "excluded_band_frac": (float(excluded_band / max(candidates, 1))),
        "cell_h": cell_h,
        "band_h": band_h,
        "extent_restricted": bool(cfg.get("restrict_to_target", True)),
        "valid_cells": int(valid_cells.sum()),
        "total_cells": n_cells_total,
        "valid_cell_fraction": float(valid_cells.sum() / max(n_cells_total, 1)),
        "rms_h": rms,
        "p95_abs_h": p95,
        "abs_residual_p50_h": float(np.percentile(abs_residual, 50)),
        "abs_residual_p75_h": float(np.percentile(abs_residual, 75)),
        "abs_residual_p90_h": float(np.percentile(abs_residual, 90)),
        "rough_frac_by_tol": {
            f"{value:g}": float(np.mean(abs_residual > value))
            for value in (0.01, 0.015, 0.02, 0.03, 0.04, 0.05)
        },
        "rough_frac": rough_frac,
        "tol_h": tol_h,
        "exceed_components": component_docs[:10],
        "surface_thickness_h": thickness,
        "fit": {key: float(value) for key, value in fit_info.items()},
        "flags": flags,
        "heatmap": str(heatmap_path.relative_to(run_dir))
        if heatmap_path.is_relative_to(run_dir) else str(heatmap_path),
        "spot_views": spot_view_docs,
        "known_limitation": ("Real walls may have relief such as wainscoting, door frames or baseboards; "
                             "the tool cannot distinguish real relief from reconstruction waviness, "
                             "so use the evidence view to judge whether the area should be flat."),
    }
    measurement_id = ctx.session.add_measurement("planarity", stats)
    message = (f"{target['name']} planarity: residual RMS {rms:.4f}H, p95 "
               f"{p95:.4f}H, cells above tolerance {rough_frac:.1%}; measurement id "
               f"{measurement_id}.")
    images = [{"path": stats["heatmap"],
               "caption": f"planarity {target_id} deviation heatmap"}]
    for item in spot_view_docs:
        for path in item["images"]:
            if path:
                images.append({"path": path,
                               "caption": "planarity evidence view"})
    return {
        "ok": True,
        "message": message,
        "measurement_id": measurement_id,
        "measurement": stats,
        "images": images,
        "evidence_views": [view_id for item in spot_view_docs
                           for view_id in item["view_ids"]],
        "remaining_views": ctx.budget().remaining_views(ctx.session.target_id),
    }


def _heatmap(cell_values: np.ndarray, residual: np.ndarray,
             valid: np.ndarray, ys: np.ndarray, xs: np.ndarray,
             tol_h: float, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    grid = np.full(cell_values.shape, np.nan, dtype=np.float64)
    grid[ys, xs] = residual
    path.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(6, 5), dpi=120)
    limit = max(tol_h * 3.0, float(np.nanmax(np.abs(grid)))
                if np.isfinite(grid).any() else tol_h * 3.0)
    image = axis.imshow(grid, cmap="coolwarm", vmin=-limit, vmax=limit)
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04,
                    label="residual (H)")
    axis.set_title("Planarity residual")
    axis.set_xticks([])
    axis.set_yticks([])
    figure.tight_layout()
    figure.savefig(path, bbox_inches="tight")
    plt.close(figure)
