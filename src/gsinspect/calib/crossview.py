"""Cross-view surface consistency (shared by baseline and the agent tool)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from ..render.camera import intrinsics, project_points
from .depth import (bbox_points_3d, clamp_bbox, depth_edge_mask,
                    view_arrays)


def _view_size(view: dict[str, Any]) -> tuple[int, int]:
    width = int(view.get("width") or (view.get("images") or {}).get("width")
                or 0)
    height = int(view.get("height") or (view.get("images") or {}).get("height")
                 or 0)
    if width <= 0 or height <= 0:
        raise ValueError(f"view {view.get('id')} has no width/height")
    return width, height


def _load_view(run_dir: Path, view: dict[str, Any]):
    width, height = _view_size(view)
    depth, alpha, rgb = view_arrays(Path(run_dir), view)
    if depth.shape != (height, width) or alpha.shape != (height, width):
        raise ValueError(f"view {view.get('id')} image size mismatch")
    return depth, alpha, rgb, width, height


def _raster_classification(z: np.ndarray, rendered: np.ndarray,
                           alpha: np.ndarray, alpha_min: float,
                           tol_h: float, tol_rel: float
                           ) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(class_code, depth_diff)``; codes 0=consistent 1=through 2=occluded."""
    tol = np.maximum(float(tol_h), float(tol_rel) * np.abs(z))
    diff = rendered - z
    code = np.zeros(z.shape, dtype=np.int8)
    occluded = diff < -tol
    through = (diff > tol) | (alpha < float(alpha_min)) | ~np.isfinite(rendered)
    code[occluded] = 2
    code[through & ~occluded] = 1
    return code, diff


def _camera_pose(view: dict[str, Any]) -> np.ndarray:
    return np.asarray(view["pose"], dtype=np.float64)


def direction_check(src_view: dict[str, Any], dst_view: dict[str, Any],
                    run_dir: str | Path, cfg: dict[str, Any],
                    *, bbox: list[float] | tuple[float, ...] | None = None,
                    tile_px: int | None = None) -> dict[str, Any]:
    """Project the visible surface of ``src_view`` into ``dst_view``.

    The returned counts follow the depth-consistency definition: depth inconsistency is
    ``through / (consistent + through)``; occluded points are normal and are
    reported separately.
    """
    run_dir = Path(run_dir)
    cross = cfg.get("cross_view", {})
    layer_cfg = cfg.get("depth_layers", {})
    alpha_min = float(cross.get("alpha_min", 0.9))
    tol_h = float(cross.get("depth_tol_h", 0.02))
    tol_rel = float(cross.get("depth_tol_rel", 0.02))
    edge_grad = float(layer_cfg.get("edge_grad_rel", 0.05))
    edge_dilate = int(layer_cfg.get("edge_dilate_px", 3))

    s_depth, s_alpha, s_rgb, s_width, s_height = _load_view(run_dir, src_view)
    d_depth, d_alpha, d_rgb, d_width, d_height = _load_view(run_dir, dst_view)
    bbox_s = (clamp_bbox(bbox, s_width, s_height) if bbox is not None
              else (0, 0, s_width, s_height))
    K_src = intrinsics(float(src_view["fov"]), s_width, s_height)
    K_dst = intrinsics(float(dst_view["fov"]), d_width, d_height)
    edges = depth_edge_mask(s_depth, s_alpha, edge_grad, edge_dilate, alpha_min)
    points, src_u, src_v = bbox_points_3d(
        _camera_pose(src_view), K_src, s_depth, s_alpha, bbox_s,
        alpha_min=alpha_min, exclude_edges=edges)
    n_points = int(points.shape[0])
    result: dict[str, Any] = {
        "src_view": str(src_view.get("id")),
        "dst_view": str(dst_view.get("id")),
        "bbox": list(bbox_s),
        "points_total": n_points,
        "overlap": 0.0,
        "in_image": 0,
        "consistent": 0,
        "through": 0,
        "occluded": 0,
        "depth_inconsistent_frac": None,
        "depth_diff_median_h": None,
        "color_diff_median": None,
        "color_diff_p90": None,
        "brightness_ratio": None,
        "parallax_median_deg": None,
        "tiles": None,
    }
    if n_points == 0:
        return result

    u, v, z = project_points(_camera_pose(dst_view), points, K_dst)
    valid_z = z > 1e-8
    iu = np.rint(np.where(valid_z, u, -1)).astype(np.int64)
    iv = np.rint(np.where(valid_z, v, -1)).astype(np.int64)
    in_image = (valid_z & (iu >= 0) & (iv >= 0)
                & (iu < d_width) & (iv < d_height))
    result["in_image"] = int(in_image.sum())
    # "Overlap" means the A surface is actually observable from B: consistent
    # or through.  Occluded points (a different surface in front) and points
    # outside B do not count, which rejects opposite-side view pairs.
    if not in_image.any():
        return result

    idx = np.nonzero(in_image)[0]
    rendered = d_depth[iv[idx], iu[idx]]
    alpha_dst = d_alpha[iv[idx], iu[idx]]
    code, diff = _raster_classification(
        z[idx], rendered, alpha_dst, alpha_min, tol_h, tol_rel)
    consistent = code == 0
    through = code == 1
    occluded = code == 2
    denom = int(consistent.sum() + through.sum())
    result.update({
        "consistent": int(consistent.sum()),
        "through": int(through.sum()),
        "occluded": int(occluded.sum()),
        "overlap": float(denom / n_points) if n_points else 0.0,
        "depth_inconsistent_frac": (float(through.sum() / denom)
                                    if denom else 0.0),
    })
    if consistent.any():
        result["depth_diff_median_h"] = float(np.median(np.abs(diff[consistent])))
        if s_rgb is not None and d_rgb is not None:
            su = src_u[idx][consistent]
            sv = src_v[idx][consistent]
            du = iu[idx][consistent]
            dv = iv[idx][consistent]
            src_col = s_rgb[sv, su]
            dst_col = d_rgb[dv, du]
            colour = np.abs(src_col - dst_col).mean(axis=1)
            result["color_diff_median"] = float(np.median(colour))
            result["color_diff_p90"] = float(np.percentile(colour, 90))
            src_luma = float(np.mean(src_col.mean(axis=1)))
            dst_luma = float(np.mean(dst_col.mean(axis=1)))
            result["brightness_ratio"] = (
                dst_luma / src_luma if src_luma > 1e-9 else None)
    # Parallax: angle at each 3-D point between the two camera centres.
    c_src = _camera_pose(src_view)[:3, 3]
    c_dst = _camera_pose(dst_view)[:3, 3]
    vec_a = points - c_src
    vec_b = points - c_dst
    norm_a = np.linalg.norm(vec_a, axis=1)
    norm_b = np.linalg.norm(vec_b, axis=1)
    good = (norm_a > 1e-8) & (norm_b > 1e-8)
    if good.any():
        cosine = np.sum(vec_a[good] * vec_b[good], axis=1) / (
            norm_a[good] * norm_b[good])
        angles = np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))
        result["parallax_median_deg"] = float(np.median(angles))

    if tile_px:
        result["tiles"] = _tile_stats(
            src_view, src_u, src_v, idx, consistent, through, diff,
            s_rgb, d_rgb, iu, iv, int(tile_px))
    return result


def _tile_stats(src_view: dict[str, Any], src_u: np.ndarray,
                src_v: np.ndarray, idx: np.ndarray,
                consistent: np.ndarray, through: np.ndarray,
                diff: np.ndarray, s_rgb: np.ndarray | None,
                d_rgb: np.ndarray | None, iu: np.ndarray,
                iv: np.ndarray, tile_px: int) -> dict[str, list[float]]:
    width = int(src_view.get("width") or 0)
    height = int(src_view.get("height") or 0)
    nx = (width + tile_px - 1) // tile_px
    ny = (height + tile_px - 1) // tile_px
    tile_u = (src_u[idx] // tile_px).astype(np.int64)
    tile_v = (src_v[idx] // tile_px).astype(np.int64)
    flat = tile_v * nx + tile_u
    n_tiles = nx * ny
    cons_count = np.bincount(flat[consistent], minlength=n_tiles)
    through_count = np.bincount(flat[through], minlength=n_tiles)
    total = cons_count + through_count
    frac = np.divide(through_count, total, out=np.full(n_tiles, np.nan),
                     where=total > 0)
    colour_tiles = np.full(n_tiles, np.nan)
    if s_rgb is not None and d_rgb is not None and consistent.any():
        cidx = np.nonzero(consistent)[0]
        colour = np.abs(s_rgb[src_v[idx][cidx], src_u[idx][cidx]]
                        - d_rgb[iv[idx][cidx], iu[idx][cidx]]).mean(axis=1)
        flat_c = flat[cidx]
        for tile in np.unique(flat_c):
            values = colour[flat_c == tile]
            if values.size:
                colour_tiles[tile] = float(np.median(values))
    return {
        "depth_inconsistent_frac": frac.tolist(),
        "color_diff": colour_tiles.tolist(),
        "count": total.tolist(),
        "nx": int(nx), "ny": int(ny),
    }


def projected_bbox(src_view: dict[str, Any], dst_view: dict[str, Any],
                   run_dir: str | Path, cfg: dict[str, Any],
                   bbox: list[float] | tuple[float, ...] | None = None,
                   *, pad_frac: float = 0.05
                   ) -> tuple[int, int, int, int] | None:
    """Bounding box in ``dst_view`` of the surface points selected in src."""
    run_dir = Path(run_dir)
    cross = cfg.get("cross_view", {})
    layer_cfg = cfg.get("depth_layers", {})
    alpha_min = float(cross.get("alpha_min", 0.9))
    s_depth, s_alpha, _rgb, s_width, s_height = _load_view(run_dir, src_view)
    d_depth, d_alpha, _drgb, d_width, d_height = _load_view(run_dir, dst_view)
    bbox_s = (clamp_bbox(bbox, s_width, s_height) if bbox is not None
              else (0, 0, s_width, s_height))
    K_src = intrinsics(float(src_view["fov"]), s_width, s_height)
    K_dst = intrinsics(float(dst_view["fov"]), d_width, d_height)
    edges = depth_edge_mask(
        s_depth, s_alpha, float(layer_cfg.get("edge_grad_rel", 0.05)),
        int(layer_cfg.get("edge_dilate_px", 3)), alpha_min)
    points, _u, _v = bbox_points_3d(
        _camera_pose(src_view), K_src, s_depth, s_alpha, bbox_s,
        alpha_min=alpha_min, exclude_edges=edges)
    if points.shape[0] == 0:
        return None
    u, v, z = project_points(_camera_pose(dst_view), points, K_dst)
    inside = (z > 1e-8) & (u >= 0) & (v >= 0) & (u < d_width) & (v < d_height)
    if not inside.any():
        return None
    uu, vv = u[inside], v[inside]
    x0, x1 = float(uu.min()), float(uu.max())
    y0, y1 = float(vv.min()), float(vv.max())
    pad_x = max(2.0, pad_frac * max(1.0, x1 - x0))
    pad_y = max(2.0, pad_frac * max(1.0, y1 - y0))
    return clamp_bbox([x0 - pad_x, y0 - pad_y, x1 + pad_x, y1 + pad_y],
                      d_width, d_height)


def same_camera_center(a: dict[str, Any], b: dict[str, Any],
                       tol: float = 1e-6) -> bool:
    ca = _camera_pose(a)[:3, 3]
    cb = _camera_pose(b)[:3, 3]
    return float(np.linalg.norm(ca - cb)) <= tol


def auto_pairs(src_view: dict[str, Any], target: dict[str, Any],
               session_views: Iterable[dict[str, Any]],
               survey_views: dict[str, dict[str, Any]],
               run_dir: str | Path, cfg: dict[str, Any],
               *, limit: int | None = None) -> tuple[
                   list[tuple[dict[str, Any], dict[str, Any]]],
                   list[dict[str, Any]]]:
    """Choose up to ``auto_pair_max`` views with enough overlap and parallax."""
    cross = cfg.get("cross_view", {})
    max_pairs = int(limit if limit is not None else cross.get("auto_pair_max", 2))
    min_overlap = float(cross.get("min_overlap", 0.3))
    min_parallax = float(cross.get("min_parallax_deg", 10.0))
    candidates: dict[str, dict[str, Any]] = {}
    for view in session_views:
        if view.get("id") == src_view.get("id"):
            continue
        if not (view.get("images") or {}).get("depth"):
            continue
        candidates[str(view["id"])] = view
    for view_id in target.get("seen_in", []) or []:
        view = survey_views.get(str(view_id))
        if view is not None and view.get("id") != src_view.get("id"):
            candidates.setdefault(str(view_id), view)
    accepted: list[tuple[float, dict[str, Any], dict[str, Any]]] = []
    rejected: list[dict[str, Any]] = []
    for view_id in sorted(candidates):
        view = candidates[view_id]
        if same_camera_center(src_view, view):
            rejected.append({"view_id": view_id, "reason": "same_center"})
            continue
        try:
            stats = direction_check(src_view, view, run_dir, cfg)
        except Exception as exc:
            rejected.append({"view_id": view_id,
                             "reason": f"error:{type(exc).__name__}: {exc}"})
            continue
        overlap = float(stats.get("overlap") or 0.0)
        parallax = stats.get("parallax_median_deg")
        if overlap < min_overlap:
            rejected.append({"view_id": view_id, "reason": "low_overlap",
                             "overlap": overlap})
            continue
        if parallax is None or float(parallax) < min_parallax:
            rejected.append({"view_id": view_id, "reason": "low_parallax",
                             "parallax_deg": parallax})
            continue
        score = overlap * float(parallax)
        accepted.append((score, view, stats))
    accepted.sort(key=lambda item: (-item[0], str(item[1].get("id"))))
    return ([(view, stats) for _score, view, stats in accepted[:max_pairs]],
            rejected)
