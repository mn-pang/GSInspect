"""Occlusion check by rendering a low-resolution depth/alpha probe."""

from __future__ import annotations

from typing import Any, Callable

import numpy as np

from ..render.camera import intrinsics, project_points


def sample_points(center: list[float], extent: list[float]) -> np.ndarray:
    """Target centre plus the eight box corners at half extents."""
    center = np.asarray(center, dtype=np.float64)
    half = np.asarray(extent, dtype=np.float64) / 2.0
    points = [center]
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            for sz in (-1.0, 1.0):
                points.append(center + np.array([sx * half[0],
                                                 sy * half[1],
                                                 sz * half[2]]))
    return np.asarray(points, dtype=np.float64)


def visibility_from_arrays(pose: np.ndarray, target: dict[str, Any],
                           depth: np.ndarray, alpha: np.ndarray,
                           width: int, height: int, fov_deg: float,
                           depth_tol_h: float,
                           alpha_threshold: float = 0.05) -> dict[str, Any]:
    """Nine-point visibility plus diagnostic support counts.

    The ``visibility`` value is computed with the original rule
    (``alpha < threshold`` means no occluder; finite depth >= z - tol means
    visible; non-finite depth is visible as before).  Additional support
    counts are diagnostics only and never alter the filter.
    """
    if target.get("center") is None or target.get("extent") is None:
        return {
            "visibility": 0.0, "samples_total": 0, "samples_in_frame": 0,
            "visible_count": 0, "support_depth": 0,
            "support_low_alpha": 0, "support_nonfinite_depth": 0,
            "occluded_count": 0, "behind_count": 0, "outside_count": 0,
            "invalid_depth_count": 0,
        }
    K = intrinsics(fov_deg, width, height)
    points = sample_points(target["center"], target["extent"])
    u, v, z = project_points(pose, points, K)
    visible = 0
    in_frame = 0
    support_depth = 0
    support_low_alpha = 0
    support_nonfinite = 0
    occluded = 0
    behind = 0
    outside = 0
    for ui, vi, zi in zip(u, v, z):
        if zi <= 0:
            behind += 1
            continue
        iu = int(round(float(ui)))
        iv = int(round(float(vi)))
        if iu < 0 or iv < 0 or iu >= width or iv >= height:
            outside += 1
            continue
        in_frame += 1
        if float(alpha[iv, iu]) < alpha_threshold:
            # Nothing was rendered along this ray: no occluder.
            visible += 1
            support_low_alpha += 1
            continue
        rendered = float(depth[iv, iu])
        if not np.isfinite(rendered):
            visible += 1
            support_nonfinite += 1
            continue
        if rendered >= zi - depth_tol_h:
            visible += 1
            support_depth += 1
        else:
            occluded += 1
    return {
        "visibility": visible / float(points.shape[0]),
        "samples_total": int(points.shape[0]),
        "samples_in_frame": int(in_frame),
        "visible_count": int(visible),
        "support_depth": int(support_depth),
        "support_low_alpha": int(support_low_alpha),
        "support_nonfinite_depth": int(support_nonfinite),
        "support_valid_depth_or_alpha": int(support_depth
                                             + support_low_alpha),
        "occluded_count": int(occluded),
        "behind_count": int(behind),
        "outside_count": int(outside),
        "invalid_depth_count": int(support_nonfinite),
    }


def visibility_details(pose: np.ndarray, target: dict[str, Any],
                       render_fn: Callable[..., dict[str, np.ndarray]],
                       width: int, height: int, fov_deg: float,
                       depth_tol_h: float,
                       alpha_threshold: float = 0.05) -> dict[str, Any]:
    if target.get("center") is None or target.get("extent") is None:
        return visibility_from_arrays(
            np.asarray(pose, dtype=np.float64), target,
            np.zeros((height, width), dtype=np.float32),
            np.zeros((height, width), dtype=np.float32),
            width, height, fov_deg, depth_tol_h, alpha_threshold)
    out = render_fn(np.asarray([pose], dtype=np.float64), width, height,
                    fov_deg)
    return visibility_from_arrays(
        np.asarray(pose, dtype=np.float64), target,
        np.asarray(out["depth"][0]), np.asarray(out["alpha"][0]),
        width, height, fov_deg, depth_tol_h, alpha_threshold)


def visibility_ratio(pose: np.ndarray, target: dict[str, Any],
                     render_fn: Callable[..., dict[str, np.ndarray]],
                     width: int, height: int, fov_deg: float,
                     depth_tol_h: float,
                     alpha_threshold: float = 0.05) -> float:
    """Fraction of the nine target samples not occluded in the probe render."""
    if target.get("center") is None or target.get("extent") is None:
        return 0.0
    out = render_fn(np.asarray([pose], dtype=np.float64), width, height, fov_deg)
    depth = out["depth"][0]
    alpha = out["alpha"][0]
    # Keep the exact historical loop (identical to visibility_from_arrays)
    # to guarantee unchanged filtering.
    K = intrinsics(fov_deg, width, height)
    points = sample_points(target["center"], target["extent"])
    u, v, z = project_points(pose, points, K)
    visible = 0
    for ui, vi, zi in zip(u, v, z):
        if zi <= 0:
            continue
        iu = int(round(float(ui)))
        iv = int(round(float(vi)))
        if iu < 0 or iv < 0 or iu >= width or iv >= height:
            continue
        if float(alpha[iv, iu]) < alpha_threshold:
            visible += 1
            continue
        rendered = float(depth[iv, iu])
        if not np.isfinite(rendered) or rendered >= zi - depth_tol_h:
            visible += 1
    return visible / float(points.shape[0])
