"""Risk signals: semantic tags, Gaussian primitives, survey coverage."""

from __future__ import annotations

from typing import Any

import numpy as np

from ..scene.frame import Frame
from ..scene.ply import GaussianCloud
from ..state import Target

DEFAULT_SEMANTIC = {
    "glass": 1.0, "mirror": 1.0, "thin": 0.8, "textureless": 0.5, "metal": 0.3,
    "fabric": 0.1, "wood": 0.0, "plastic": 0.1, "paper": 0.2, "other": 0.0,
}
DEFAULT_ANOMALY = {"floater": 1.0, "hole": 1.0, "blur": 0.6, "ghosting": 0.6,
                   "other": 0.2}


def _primitive_stats(target: Target, means_c: np.ndarray,
                     opacities: np.ndarray, scales: np.ndarray,
                     oversize_scale_frac: float,
                     *, needle_anisotropy: float = 10.0,
                     long_needle_axis: float | None = None) -> dict[str, Any]:
    empty = {
        "count": 0, "low_opacity_frac": 0.0,
        "scale_median": 0.0, "anisotropy_p95": 0.0,
        "needle_frac": 0.0, "long_needle_frac": None,
        "oversize_frac": 0.0, "density": 0.0, "volume": 0.0,
        "opacity_weight": 0.0,
    }
    if target.center is None or target.extent is None:
        return empty
    center = np.asarray(target.center, dtype=np.float64)
    half = np.maximum(np.asarray(target.extent, dtype=np.float64), 1e-4) / 2.0
    mask = np.all(np.abs(means_c - center) <= half, axis=1)
    count = int(mask.sum())
    volume = float(np.prod(2.0 * half))
    if count == 0:
        empty["volume"] = volume
        return empty
    s = scales[mask]
    o = opacities[mask]
    anisotropy = s.max(axis=1) / np.maximum(s.min(axis=1), 1e-12)
    object_min = float(np.min(np.asarray(target.extent, dtype=np.float64)))
    oversize = s.max(axis=1) > oversize_scale_frac * object_min
    needle = anisotropy > float(needle_anisotropy)
    opacity_weight = float(np.sum(o))
    long_needle_frac = None
    if long_needle_axis is not None and opacity_weight > 0:
        long_needle = needle & (s.max(axis=1) > float(long_needle_axis))
        long_needle_frac = float(np.sum(o[long_needle]) / opacity_weight)
    return {
        "count": count,
        "low_opacity_frac": float((o < 0.1).mean()),
        "scale_median": float(np.median(np.linalg.norm(s, axis=1))),
        "anisotropy_p95": float(np.percentile(anisotropy, 95)),
        "needle_frac": float(needle.mean()),
        "long_needle_frac": long_needle_frac,
        "oversize_frac": float(oversize.mean()),
        "density": float(count / volume) if volume > 0 else 0.0,
        "volume": volume,
        "opacity_weight": opacity_weight,
    }


def long_needle_axis_threshold(scales: np.ndarray,
                               needle_anisotropy: float = 10.0,
                               percentile: float = 95.0) -> float | None:
    """Scene-wide long-axis percentile among needle-shaped Gaussians."""
    if scales is None or len(scales) == 0:
        return None
    s = np.asarray(scales)
    anisotropy = s.max(axis=1) / np.maximum(s.min(axis=1), 1e-12)
    needle = anisotropy > float(needle_anisotropy)
    if not needle.any():
        return None
    long_axis = s[needle].max(axis=1)
    return float(np.percentile(long_axis, float(percentile)))


def primitive_stats(target: dict[str, Any] | Target,
                    means_c: np.ndarray, opacities: np.ndarray,
                    scales: np.ndarray,
                    oversize_scale_frac: float = 0.5,
                    *, needle_anisotropy: float = 10.0,
                    long_needle_axis: float | None = None) -> dict[str, Any]:
    """Public wrapper used by the ``primitive_stats`` tool.

    ``target`` may be a ``Target`` dataclass or a plain inventory dict; the
    statistics extend the basic primitive risk signals with a long-needle
    signal.
    """
    if not isinstance(target, Target):
        target = Target.from_dict(target)
    return _primitive_stats(target, means_c, opacities, scales,
                            oversize_scale_frac,
                            needle_anisotropy=needle_anisotropy,
                            long_needle_axis=long_needle_axis)


def _percentile_ranks(values: list[float]) -> list[float]:
    """Average-rank percentile in [0, 1]; ties share a rank."""
    n = len(values)
    if n <= 1:
        return [0.0] * n
    order = sorted(range(n), key=lambda i: values[i])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and values[order[j + 1]] == values[order[i]]:
            j += 1
        average = 0.5 * (i + j)
        for k in range(i, j + 1):
            ranks[order[k]] = average / (n - 1)
        i = j + 1
    return ranks


def compute_risks(targets: list[Target], cloud: GaussianCloud, frame: Frame,
                  cfg: dict[str, Any]) -> list[Target]:
    risk_cfg = cfg.get("risk", {})
    semantic_w = {**DEFAULT_SEMANTIC,
                  **risk_cfg.get("semantic_weights", {})}
    anomaly_w = {**DEFAULT_ANOMALY, **risk_cfg.get("anomaly_weights", {})}
    prim_w = {"needle_frac": 0.30, "oversize_frac": 0.20,
              "low_opacity_frac": 0.25, "density_abslog": 0.25}
    prim_w.update(risk_cfg.get("primitive_weights", {}))
    total_w = {"semantic": 1.0, "primitive": 1.0, "coverage": 0.5}
    total_w.update(risk_cfg.get("total_weights", {}))
    saturation = float(risk_cfg.get("coverage_saturation_views", 3))
    oversize_scale_frac = float(risk_cfg.get("oversize_scale_frac", 0.5))

    means_c = frame.recon_to_canon(
        cloud.means.astype(np.float64)).astype(np.float32)
    raw_stats: list[dict[str, Any]] = []
    densities: list[float] = []
    for target in targets:
        stats = _primitive_stats(target, means_c, cloud.opacities,
                                 cloud.scales, oversize_scale_frac)
        raw_stats.append(stats)
        if target.kind != "surface" and stats["count"] > 0:
            densities.append(stats["density"])
    baseline = float(np.median(densities)) if densities else 0.0

    # Percentile-normalise primitive signals across the checklist; absolute
    # thresholds are meaningless because 3DGS surfaces are intrinsically
    # anisotropic and transmittance varies per scene.
    scored = [i for i, t in enumerate(targets) if t.kind != "surface"]
    density_abslog: dict[int, float] = {}
    for i in scored:
        stats = raw_stats[i]
        density_rel = (stats["density"] / baseline if baseline > 0 else 1.0)
        stats["density_rel"] = density_rel
        density_abslog[i] = abs(np.log10(max(density_rel, 1e-6)))
    component_values = {
        "needle_frac": [raw_stats[i]["needle_frac"] for i in scored],
        "oversize_frac": [raw_stats[i]["oversize_frac"] for i in scored],
        "low_opacity_frac": [raw_stats[i]["low_opacity_frac"] for i in scored],
        "density_abslog": [density_abslog[i] for i in scored],
    }
    component_ranks = {key: dict(zip(scored, _percentile_ranks(values)))
                       for key, values in component_values.items()}
    weight_sum = sum(prim_w.get(k, 0.0) for k in component_ranks) or 1.0

    confidence_add = {"high": 0.0, "low": 0.5, "failed": 1.0}
    for index, (target, stats) in enumerate(zip(targets, raw_stats)):
        if target.kind == "surface":
            primitive = 0.0
        else:
            primitive = sum(
                prim_w.get(key, 0.0) * component_ranks[key][index]
                for key in component_ranks) / weight_sum
        semantic = min(1.0, sum(semantic_w.get(tag, 0.0)
                                for tag in target.tags)
                       + sum(anomaly_w.get(kind, 0.0)
                             for kind in target.anomaly))
        if target.kind == "surface":
            coverage = 0.0
        else:
            unseen = max(0.0, 1.0 - len(target.seen_in) / saturation) \
                if saturation > 0 else 0.0
            coverage = min(1.0, unseen + confidence_add.get(
                target.position_confidence, 0.0))
        total_weight = sum(total_w.values()) or 1.0
        total = (
            total_w["semantic"] * semantic
            + total_w["primitive"] * primitive
            + total_w["coverage"] * coverage) / total_weight
        target.risk = {
            "semantic": semantic,
            "primitive": primitive,
            "coverage": coverage,
            "total": total,
            "stats": stats,
        }
    return targets


def risk_table(targets: list[Target], scene: str,
               cfg: dict[str, Any]) -> dict[str, Any]:
    rows = []
    for target in targets:
        if target.kind == "surface":
            continue
        risk = target.risk or {}
        stats = risk.get("stats", {})
        rows.append({
            "id": target.id,
            "name": target.name,
            "kind": target.kind,
            "total": risk.get("total", 0.0),
            "semantic": risk.get("semantic", 0.0),
            "primitive": risk.get("primitive", 0.0),
            "coverage": risk.get("coverage", 0.0),
            "n_seen_views": len(target.seen_in),
            "position_confidence": target.position_confidence,
            "gaussian_count": stats.get("count", 0),
            "needle_frac": stats.get("needle_frac", 0.0),
            "oversize_frac": stats.get("oversize_frac", 0.0),
            "low_opacity_frac": stats.get("low_opacity_frac", 0.0),
            "anisotropy_p95": stats.get("anisotropy_p95", 0.0),
        })
    rows.sort(key=lambda r: (-r["total"], r["id"]))
    for rank, row in enumerate(rows, 1):
        row["rank"] = rank
    return {"scene": scene, "weights": cfg.get("risk", {}), "rows": rows}
