"""Lift 2D inventory boxes to 3D using rendered depth."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from ..render.camera import intrinsics
from .parse import InventoryEntry


def _load_depth(path: Path) -> np.ndarray:
    with np.load(path) as data:
        return np.asarray(data["depth"], dtype=np.float32)


def _load_alpha(path: Path) -> np.ndarray:
    alpha = np.asarray(Image.open(path).convert("L"), dtype=np.float32)
    return alpha / 255.0


def _centre_window(bbox: list[int], frac: float,
                   width: int, height: int) -> tuple[int, int, int, int]:
    x0, y0, x1, y1 = bbox
    cx = 0.5 * (x0 + x1)
    cy = 0.5 * (y0 + y1)
    half_w = max(1.0, 0.5 * (x1 - x0) * frac)
    half_h = max(1.0, 0.5 * (y1 - y0) * frac)
    sx0 = max(0, int(math.floor(cx - half_w)))
    sx1 = min(width, int(math.ceil(cx + half_w)))
    sy0 = max(0, int(math.floor(cy - half_h)))
    sy1 = min(height, int(math.ceil(cy + half_h)))
    return sx0, sy0, sx1, sy1


def _valid_depth(depth: np.ndarray, alpha: np.ndarray,
                 window: tuple[int, int, int, int]) -> np.ndarray:
    x0, y0, x1, y1 = window
    d = depth[y0:y1, x0:x1]
    a = alpha[y0:y1, x0:x1]
    mask = (a > 0.5) & np.isfinite(d) & (d > 0)
    return d[mask]


def lift_entry(entry: InventoryEntry, view: dict[str, Any],
               run_dir: str | Path, cfg: dict[str, Any]) -> dict[str, Any]:
    """Return ``entry`` fields plus center, extent and lift diagnostics."""
    run_dir = Path(run_dir)
    width = int(view["width"])
    height = int(view["height"])
    depth = _load_depth(run_dir / view["images"]["depth"])
    alpha = _load_alpha(run_dir / view["images"]["alpha"])
    if depth.shape != (height, width) or alpha.shape != (height, width):
        raise ValueError(f"image/depth size mismatch for view {view['id']}")

    frac = float(cfg.get("lift_center_frac", 0.5))
    window = _centre_window(entry.bbox, frac, width, height)
    values = _valid_depth(depth, alpha, window)
    min_pixels = int(cfg.get("lift_min_valid_pixels", 5))
    used_window = "center"
    if values.size < min_pixels:
        used_window = "bbox"
        x0, y0, x1, y1 = entry.bbox
        values = _valid_depth(depth, alpha, (x0, y0, x1, y1))

    record = entry.to_dict()
    if values.size == 0:
        record.update({
            "center": None, "extent": None,
            "position_confidence": "failed",
            "lift": {"status": "no_valid_pixels", "window": used_window,
                     "valid_pixels": 0},
        })
        return record

    d_med = float(np.median(values))
    q25, q75 = np.percentile(values, [25, 75])
    iqr = float(q75 - q25)
    ratio = iqr / d_med if d_med > 0 else float("inf")
    warn = float(cfg.get("depth_iqr_warn_frac", 0.3))
    confidence = "low" if ratio > warn else "high"

    x0, y0, x1, y1 = entry.bbox
    u = 0.5 * (x0 + x1)
    v = 0.5 * (y0 + y1)
    K = intrinsics(float(view["fov"]), width, height)
    f = float(K[0, 0])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    p_cam = np.array([(u - cx) / f * d_med,
                      (v - cy) / f * d_med,
                      d_med], dtype=np.float64)
    pose = np.asarray(view["pose"], dtype=np.float64)
    center = pose[:3, :3] @ p_cam + pose[:3, 3]

    width_3d = (x1 - x0) * d_med / f
    height_3d = (y1 - y0) * d_med / f
    depth_3d = min(width_3d, height_3d)
    record.update({
        "center": [float(v_) for v_ in center],
        "extent": [float(width_3d), float(height_3d), float(depth_3d)],
        "position_confidence": confidence,
        "lift": {
            "status": "ok",
            "window": used_window,
            "valid_pixels": int(values.size),
            "depth_median_h": d_med,
            "depth_iqr_h": iqr,
            "depth_iqr_ratio": float(ratio),
            "bbox_px": [x1 - x0, y1 - y0],
            "pixels_per_h_at_depth": f / d_med,
        },
    })
    return record


def lift_entries(entries: list[InventoryEntry],
                 views_by_id: dict[str, dict[str, Any]],
                 run_dir: str | Path,
                 cfg: dict[str, Any]) -> tuple[list[dict[str, Any]],
                                               dict[str, int]]:
    lifted: list[dict[str, Any]] = []
    stats = {"lifted": 0, "unlifted": 0, "low_confidence": 0}
    for entry in entries:
        record = lift_entry(entry, views_by_id[entry.view_id], run_dir, cfg)
        lifted.append(record)
        if record["position_confidence"] == "failed":
            stats["unlifted"] += 1
        else:
            stats["lifted"] += 1
            if record["position_confidence"] == "low":
                stats["low_confidence"] += 1
    return lifted, stats
