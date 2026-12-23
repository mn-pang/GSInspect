"""Scene baseline statistics computed before the agent runs.

The baseline gives every tool a reference frame: percentile tables for object
primitive statistics, depth spread and cross-view inconsistency.  It never
calls the VLM.
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from ..inventory.risk import (long_needle_axis_threshold, primitive_stats)
from ..scene.frame import Frame
from ..scene.ply import GaussianCloud, read_ply
from .crossview import direction_check
from .depth import load_alpha, load_depth
from .stats import percentile_table, tile_reduce, value_to_percentile


def _load_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def _load_survey(run_dir: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    views = _load_json(run_dir / "01_survey" / "views.json", [])
    stations = _load_json(run_dir / "01_survey" / "stations.json", {})
    return views, stations


def _object_values(targets: list[dict[str, Any]], means_c: np.ndarray,
                   opacities: np.ndarray, scales: np.ndarray,
                   cfg: dict[str, Any], long_axis: float | None
                   ) -> dict[str, dict[str, Any]]:
    primitive_cfg = cfg.get("primitive_stats", {})
    risk_cfg = cfg.get("risk", {})
    needle_anisotropy = float(primitive_cfg.get("needle_anisotropy", 10.0))
    oversize = float(risk_cfg.get("oversize_scale_frac", 0.5))
    rows: dict[str, dict[str, Any]] = {}
    for target in targets:
        if target.get("kind") == "surface":
            continue
        stats = primitive_stats(
            target, means_c, opacities, scales, oversize,
            needle_anisotropy=needle_anisotropy,
            long_needle_axis=long_axis)
        rows[str(target.get("id"))] = stats
    components = ("needle_frac", "long_needle_frac", "oversize_frac",
                  "low_opacity_frac", "density")
    table: dict[str, dict[str, Any]] = {}
    for key in components:
        values = [stats.get(key) for stats in rows.values()
                  if stats.get(key) is not None]
        table[key] = {
            "values": [float(value) for value in values],
            "percentiles": percentile_table(values),
        }
    return {"rows": rows, "components": table}


def _depth_spread_baseline(views: list[dict[str, Any]], run_dir: Path,
                           renderer, frame: Frame, cfg: dict[str, Any]
                           ) -> dict[str, Any]:
    baseline_cfg = cfg.get("baseline", {})
    layer_cfg = cfg.get("depth_layers", {})
    tile_px = int(baseline_cfg.get("tile_px", 32))
    alpha_min = float(layer_cfg.get("alpha_min", 0.9))
    values: list[float] = []
    per_view: list[dict[str, Any]] = []
    for view in views:
        try:
            moments = renderer.render_feature_moments(
                np.asarray(view["pose"], dtype=np.float64),
                int(view["width"]), int(view["height"]),
                float(view["fov"]))
        except Exception as exc:
            per_view.append({"view_id": view.get("id"),
                             "error": f"{type(exc).__name__}: {exc}"})
            continue
        relative = moments["relative_spread"].astype(np.float64)
        relative[moments["alpha"] < alpha_min] = np.nan
        tiles, counts = tile_reduce(relative, tile_px)
        finite = tiles[np.isfinite(tiles)]
        values.extend(float(value) for value in finite)
        per_view.append({
            "view_id": view.get("id"),
            "valid_tiles": int(finite.size),
            "median": float(np.median(finite)) if finite.size else None,
        })
    return {
        "tile_px": tile_px,
        "alpha_min": alpha_min,
        "n_tiles": len(values),
        "percentiles": percentile_table(values),
        "per_view": per_view,
    }


def _cross_view_baseline(views: list[dict[str, Any]], run_dir: Path,
                         cfg: dict[str, Any]) -> dict[str, Any]:
    baseline_cfg = cfg.get("baseline", {})
    cross_cfg = cfg.get("cross_view", {})
    tile_px = int(baseline_cfg.get("tile_px", 32))
    pair_max = int(baseline_cfg.get("pair_max", 200))
    seed = int(baseline_cfg.get("seed", cfg.get("seed", 0)))
    min_overlap = float(baseline_cfg.get("pair_min_overlap", 0.3))
    min_parallax = float(cross_cfg.get("min_parallax_deg", 10.0))
    by_station: dict[str, list[dict[str, Any]]] = {}
    for view in views:
        station = str(view.get("station") or "")
        if station:
            by_station.setdefault(station, []).append(view)
    stations = sorted(by_station)
    pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for i, first in enumerate(stations):
        for second in stations[i + 1:]:
            for a in by_station[first]:
                for b in by_station[second]:
                    pairs.append((a, b))
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(pairs))
    depth_values: list[float] = []
    color_values: list[float] = []
    evaluated = 0
    accepted = 0
    pair_rows: list[dict[str, Any]] = []
    for index in order:
        if evaluated >= pair_max:
            break
        a, b = pairs[int(index)]
        evaluated += 1
        stats = direction_check(a, b, run_dir, cfg, tile_px=tile_px)
        overlap = float(stats.get("overlap") or 0.0)
        parallax = stats.get("parallax_median_deg")
        if overlap < min_overlap or parallax is None or parallax < min_parallax:
            continue
        accepted += 1
        tiles = stats.get("tiles") or {}
        for value, count in zip(tiles.get("depth_inconsistent_frac", []),
                                tiles.get("count", [])):
            if count and np.isfinite(value):
                depth_values.append(float(value))
        for value, count in zip(tiles.get("color_diff", []),
                                tiles.get("count", [])):
            if count and np.isfinite(value):
                color_values.append(float(value))
        pair_rows.append({
            "a": a.get("id"), "b": b.get("id"),
            "overlap": overlap, "parallax_deg": parallax,
            "depth_inconsistent_frac": stats.get("depth_inconsistent_frac"),
            "color_diff_median": stats.get("color_diff_median"),
        })
    return {
        "pairs_evaluated": evaluated,
        "pairs_accepted": accepted,
        "pair_min_overlap": min_overlap,
        "min_parallax_deg": min_parallax,
        "depth_inconsistent_frac": {
            "n_tiles": len(depth_values),
            "percentiles": percentile_table(depth_values),
        },
        "color_diff": {
            "n_tiles": len(color_values),
            "percentiles": percentile_table(color_values),
        },
        "pairs": pair_rows,
    }


def compute_scene_baseline(run_dir: str | Path, cfg: dict[str, Any], *,
                           cloud: GaussianCloud | None = None,
                           frame: Frame | None = None,
                           renderer=None) -> dict[str, Any]:
    """Compute and return the scene baseline document."""
    run_dir = Path(run_dir)
    started = time.time()
    frame_doc = _load_json(run_dir / "00_normalize" / "frame.json", {})
    if frame is None:
        frame = Frame.from_dict(frame_doc["frame"])
    if cloud is None:
        cloud = read_ply(cfg["ply"])
    if renderer is None:
        from ..render.renderer import Renderer
        renderer = Renderer(cloud, frame, cfg["render"])
    views, _stations = _load_survey(run_dir)
    inventory = _load_json(run_dir / "02_inventory" / "inventory.json", {})
    targets = list(inventory.get("targets", []))
    means_c = frame.recon_to_canon(
        cloud.means.astype(np.float64)).astype(np.float32)

    primitive_cfg = cfg.get("primitive_stats", {})
    needle_anisotropy = float(primitive_cfg.get("needle_anisotropy", 10.0))
    long_pct = float(primitive_cfg.get("long_needle_axis_pct", 95))
    long_axis = long_needle_axis_threshold(
        cloud.scales, needle_anisotropy, long_pct)
    object_stats = _object_values(
        targets, means_c, cloud.opacities, cloud.scales, cfg, long_axis)
    long_axis_values = _long_axis_values(
        cloud.scales, needle_anisotropy)
    depth_spread = _depth_spread_baseline(
        views, run_dir, renderer, frame, cfg)
    cross_view = _cross_view_baseline(views, run_dir, cfg)
    document = {
        "scene": cfg.get("scene"),
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "elapsed_s": round(time.time() - started, 2),
        "H": float(frame.H),
        "n_gaussians": len(cloud),
        "settings": {
            "needle_anisotropy": needle_anisotropy,
            "long_needle_axis_pct": long_pct,
            "tile_px": int(cfg.get("baseline", {}).get("tile_px", 32)),
            "pair_max": int(cfg.get("baseline", {}).get("pair_max", 200)),
            "seed": int(cfg.get("baseline", {}).get("seed",
                                                    cfg.get("seed", 0))),
        },
        "long_axis": {
            "threshold_h": long_axis,
            "percentiles": percentile_table(long_axis_values),
        },
        "object_stats": object_stats,
        "depth_spread": depth_spread,
        "cross_view": cross_view,
    }
    return document


def _long_axis_values(scales: np.ndarray,
                      needle_anisotropy: float) -> list[float]:
    s = np.asarray(scales)
    if s.size == 0:
        return []
    anisotropy = s.max(axis=1) / np.maximum(s.min(axis=1), 1e-12)
    needle = anisotropy > float(needle_anisotropy)
    if not needle.any():
        return []
    return [float(value) for value in s[needle].max(axis=1)]


def write_scene_baseline(run_dir: str | Path, cfg: dict[str, Any],
                         document: dict[str, Any]) -> Path:
    out_dir = Path(run_dir) / "04_agent"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "scene_baseline.json"
    path.write_text(json.dumps(document, ensure_ascii=False, indent=2),
                    encoding="utf-8")
    return path


def load_scene_baseline(run_dir: str | Path) -> dict[str, Any] | None:
    path = Path(run_dir) / "04_agent" / "scene_baseline.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def baseline_percentile(document: dict[str, Any], section: str,
                        value: float) -> float | None:
    """Approximate percentile from a stored percentile table/values."""
    node = document.get(section) or {}
    if "values" in node:
        return value_to_percentile(value, node["values"])
    table = node.get("percentiles") or node
    return percentile_from_table(table, value)


def percentile_from_table(table: dict[str, Any], value: float
                          ) -> float | None:
    """Linear interpolation between stored percentile keys."""
    if not table or value is None or not np.isfinite(value):
        return None
    points: list[tuple[float, float]] = []
    for key, stored in table.items():
        if not str(key).startswith("p") or stored is None:
            continue
        try:
            percentile = float(str(key)[1:])
            points.append((percentile, float(stored)))
        except (TypeError, ValueError):
            continue
    if not points:
        return None
    points.sort()
    xs = np.array([point[0] for point in points], dtype=np.float64)
    ys = np.array([point[1] for point in points], dtype=np.float64)
    if value <= ys[0]:
        return float(xs[0] / 100.0)
    if value >= ys[-1]:
        return float(xs[-1] / 100.0)
    return float(np.interp(value, ys, xs) / 100.0)
