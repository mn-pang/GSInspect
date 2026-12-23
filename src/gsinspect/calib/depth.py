"""Depth/alpha image helpers for verification tools."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from ..render.camera import intrinsics


def load_depth(path: str | Path) -> np.ndarray:
    with np.load(path) as data:
        return np.asarray(data["depth"], dtype=np.float32)


def load_alpha(path: str | Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("L"), dtype=np.float32) / 255.0


def load_rgb(path: str | Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0


def view_arrays(run_dir: Path, view: dict[str, Any]
                ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    images = view.get("images") or {}
    depth = load_depth(Path(run_dir) / images["depth"])
    alpha = load_alpha(Path(run_dir) / images["alpha"])
    rgb = load_rgb(Path(run_dir) / images["rgb"]) if images.get("rgb") else None
    return depth, alpha, rgb


def clamp_bbox(bbox: list[float] | tuple[float, ...], width: int,
               height: int) -> tuple[int, int, int, int]:
    x0, y0, x1, y1 = (float(value) for value in bbox)
    if x1 < x0:
        x0, x1 = x1, x0
    if y1 < y0:
        y0, y1 = y1, y0
    x0 = int(max(0, min(width - 1, round(x0))))
    y0 = int(max(0, min(height - 1, round(y0))))
    x1 = int(max(x0 + 1, min(width, round(x1))))
    y1 = int(max(y0 + 1, min(height, round(y1))))
    return x0, y0, x1, y1


def crop_intrinsics(K: np.ndarray, bbox: tuple[int, int, int, int]
                    ) -> np.ndarray:
    """Return K for a crop window; principal point shifts by the crop origin."""
    x0, y0, _x1, _y1 = bbox
    out = np.array(K, dtype=np.float64, copy=True)
    out[0, 2] -= float(x0)
    out[1, 2] -= float(y0)
    return out


def depth_edge_mask(expected_depth: np.ndarray, alpha: np.ndarray,
                    edge_grad_rel: float, edge_dilate_px: int,
                    alpha_min: float) -> np.ndarray:
    """Pixels to exclude from layer statistics (depth discontinuities)."""
    depth = np.asarray(expected_depth, dtype=np.float64)
    valid = np.isfinite(depth)
    edges = np.zeros(depth.shape, dtype=bool)
    for axis in (0, 1):
        diff = np.abs(np.diff(depth, axis=axis))
        base = np.maximum(np.minimum(depth.take(range(depth.shape[axis] - 1),
                                                axis=axis),
                                     depth.take(range(1, depth.shape[axis]),
                                                axis=axis)), 1e-8)
        relative = diff / base
        hit = valid.take(range(depth.shape[axis] - 1), axis=axis) \
            & valid.take(range(1, depth.shape[axis]), axis=axis) \
            & (relative > float(edge_grad_rel))
        if axis == 0:
            edges[:-1, :] |= hit
            edges[1:, :] |= hit
        else:
            edges[:, :-1] |= hit
            edges[:, 1:] |= hit
    if edge_dilate_px > 0 and edges.any():
        from scipy import ndimage
        edges = ndimage.binary_dilation(
            edges, iterations=int(edge_dilate_px))
    return edges | (np.asarray(alpha) < float(alpha_min)) | ~valid


def sample_center_depth(depth: np.ndarray, alpha: np.ndarray,
                        bbox: tuple[int, int, int, int],
                        *, alpha_min: float = 0.5,
                        center_frac: float = 0.5) -> tuple[float, int, int] | None:
    """Median depth in the central part of ``bbox`` and its pixel location."""
    x0, y0, x1, y1 = bbox
    cx0 = x0 + (1.0 - center_frac) * 0.5 * (x1 - x0)
    cx1 = x1 - (1.0 - center_frac) * 0.5 * (x1 - x0)
    cy0 = y0 + (1.0 - center_frac) * 0.5 * (y1 - y0)
    cy1 = y1 - (1.0 - center_frac) * 0.5 * (y1 - y0)
    xa, xb = int(round(cx0)), int(round(cx1))
    ya, yb = int(round(cy0)), int(round(cy1))
    xa, xb = max(x0, xa), min(x1, max(xa + 1, xb))
    ya, yb = max(y0, ya), min(y1, max(ya + 1, yb))
    block_d = depth[ya:yb, xa:xb]
    block_a = alpha[ya:yb, xa:xb]
    valid = np.isfinite(block_d) & (block_a >= float(alpha_min)) & (block_d > 0)
    if not valid.any():
        return None
    values = block_d[valid]
    median = float(np.median(values))
    cx = int(round(0.5 * (xa + xb - 1)))
    cy = int(round(0.5 * (ya + yb - 1)))
    if valid[cy - ya, cx - xa]:
        return median, cx, cy
    # Otherwise use the valid pixel nearest to the block centre.
    yy, xx = np.nonzero(valid)
    score = ((yy + ya - cy) ** 2 + (xx + xa - cx) ** 2)
    best = int(np.argmin(score))
    return median, int(xx[best] + xa), int(yy[best] + ya)


def bbox_points_3d(pose: np.ndarray, K: np.ndarray, depth: np.ndarray,
                   alpha: np.ndarray, bbox: tuple[int, int, int, int],
                   *, alpha_min: float = 0.9,
                   exclude_edges: np.ndarray | None = None
                   ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Back-project valid bbox pixels to canonical 3-D points.

    Returns ``(points[N,3], u[N], v[N])`` in the same order.
    """
    x0, y0, x1, y1 = bbox
    d = np.asarray(depth, dtype=np.float64)[y0:y1, x0:x1]
    a = np.asarray(alpha, dtype=np.float64)[y0:y1, x0:x1]
    valid = np.isfinite(d) & (a >= float(alpha_min)) & (d > 0)
    if exclude_edges is not None:
        valid &= ~np.asarray(exclude_edges, dtype=bool)[y0:y1, x0:x1]
    vv, uu = np.nonzero(valid)
    if uu.size == 0:
        return (np.zeros((0, 3), dtype=np.float64),
                np.zeros((0,), dtype=np.int64), np.zeros((0,), dtype=np.int64))
    z = d[vv, uu]
    u = uu.astype(np.float64) + x0
    v = vv.astype(np.float64) + y0
    x = (u - K[0, 2]) / K[0, 0] * z
    y = (v - K[1, 2]) / K[1, 1] * z
    cam = np.stack([x, y, z], axis=1)
    pose = np.asarray(pose, dtype=np.float64)
    points = cam @ pose[:3, :3].T + pose[:3, 3]
    return points, u.astype(np.int64), v.astype(np.int64)
