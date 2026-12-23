"""Consolidate fragmented inventory targets before inspection.

The merge step is intentionally conservative: it only merges observations whose
names match by substring and whose centres are close.  The result still
contains many fragments of the same physical object (e.g. eight wall stickers
or twenty-eight chairs).  This pass merges *targets* with an identical
normalised name under a slightly looser geometric rule, records a complete
old-id -> new-id map, and assigns every object to a family used only for queue
throttling and report grouping.

It does not touch surfaces or regions and does not modify the merge step.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from typing import Any

import numpy as np

_PUNCT_RE = re.compile(r"[\s\W_]+", re.UNICODE)

# The configured suffix words name object classes; these are their head nouns.
# They let "wood chair"/"chair"/"white chair" share a family while keeping the literal
# suffix list in configs/default.yaml as the source of the class words.
_HEAD_NOUN = {"chair": "chair", "seat": "chair", "stool": "stool"}


def normalise_name(name: str, cfg: dict[str, Any] | None = None) -> str:
    """Strip punctuation/whitespace and configured colour/size prefixes."""
    cfg = cfg or {}
    raw = str(name).strip().lower()
    stripped = _PUNCT_RE.sub("", raw)
    prefixes = [_PUNCT_RE.sub("", str(prefix).strip().lower())
                for prefix in cfg.get("name_prefix_strip", [])]
    changed = True
    while changed:
        changed = False
        for prefix_norm in prefixes:
            if prefix_norm and stripped.startswith(prefix_norm):
                stripped = stripped[len(prefix_norm):]
                changed = True
                break
    return stripped or _PUNCT_RE.sub("", raw)


def family_name(name: str, cfg: dict[str, Any] | None = None) -> str:
    """Return the object family used for queue throttling.

    Same-family objects share a class word from ``name_suffix_strip`` (its
    head noun: chair / stool); all other names are their own family.  This groups
    "wood chair", "dining chair" and "white chair" without merging them, as required.
    """
    cfg = cfg or {}
    norm = normalise_name(name, cfg)
    suffixes = [_PUNCT_RE.sub("", str(suffix).strip().lower())
                for suffix in cfg.get("name_suffix_strip", [])]
    for suffix_norm in suffixes:
        if suffix_norm and suffix_norm in norm:
            return _HEAD_NOUN.get(suffix_norm, suffix_norm)
    cores = []
    for suffix_norm in suffixes:
        core = _HEAD_NOUN.get(suffix_norm)
        if core and core in norm and core not in cores:
            cores.append(core)
    if cores:
        return cores[0]
    return norm or str(name).strip()


def _extent_vector(target: dict[str, Any]) -> np.ndarray | None:
    if target.get("extent") is None:
        return None
    extent = np.asarray(target["extent"], dtype=np.float64)
    if extent.shape != (3,) or not np.all(np.isfinite(extent)):
        return None
    return np.maximum(extent, 1e-6)


def _centre_vector(target: dict[str, Any]) -> np.ndarray | None:
    if target.get("center") is None:
        return None
    centre = np.asarray(target["center"], dtype=np.float64)
    if centre.shape != (3,) or not np.all(np.isfinite(centre)):
        return None
    return centre


def _aabb(target: dict[str, Any]) -> tuple[np.ndarray, np.ndarray] | None:
    centre = _centre_vector(target)
    extent = _extent_vector(target)
    if centre is None or extent is None:
        return None
    half = extent / 2.0
    return centre - half, centre + half


def aabb_iou(a: tuple[np.ndarray, np.ndarray],
             b: tuple[np.ndarray, np.ndarray]) -> float:
    lo = np.maximum(a[0], b[0])
    hi = np.minimum(a[1], b[1])
    inter = float(np.prod(np.maximum(0.0, hi - lo)))
    if inter <= 0.0:
        return 0.0
    vol_a = float(np.prod(a[1] - a[0]))
    vol_b = float(np.prod(b[1] - b[0]))
    union = vol_a + vol_b - inter
    return inter / union if union > 0 else 0.0


def size_ratio_ok(a: np.ndarray | None, b: np.ndarray | None,
                  ratio_range: list[float]) -> bool:
    if a is None or b is None:
        return False
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na <= 0 or nb <= 0:
        return False
    ratio = max(na, nb) / min(na, nb)
    return float(ratio_range[0]) <= ratio <= float(ratio_range[1])


def _weighted_median(values: np.ndarray, weights: np.ndarray) -> list[float]:
    """Component-wise weighted median (weights must be positive)."""
    if values.size == 0:
        raise ValueError("no values for weighted median")
    weights = np.maximum(np.asarray(weights, dtype=np.float64), 1e-9)
    result: list[float] = []
    total = float(weights.sum())
    for axis in range(values.shape[1]):
        order = np.argsort(values[:, axis], kind="stable")
        sorted_values = values[order, axis]
        sorted_weights = weights[order]
        cumulative = np.cumsum(sorted_weights)
        index = int(np.searchsorted(cumulative, 0.5 * total, side="left"))
        index = min(index, len(sorted_values) - 1)
        result.append(float(sorted_values[index]))
    return result


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1


def _worst_confidence(values: list[str]) -> str:
    order = {"high": 0, "low": 1, "failed": 2}
    return max(values, key=lambda value: order.get(str(value), 0))


def _merge_cluster(cluster: list[dict[str, Any]],
                   cfg: dict[str, Any]) -> dict[str, Any]:
    """Merge one group of same-name target dicts into a new target dict."""
    names = [str(item.get("name", "")) for item in cluster]
    name = Counter(names).most_common(1)[0][0]

    centres = []
    weights = []
    lows = []
    highs = []
    for item in cluster:
        centre = _centre_vector(item)
        extent = _extent_vector(item)
        if centre is None or extent is None:
            continue
        half = extent / 2.0
        centres.append(centre)
        lows.append(centre - half)
        highs.append(centre + half)
        weights.append(max(1, len(item.get("seen_in", []))))

    if centres:
        centre = _weighted_median(np.stack(centres), np.asarray(weights))
        # Extent is the union AABB of all fragments, as specified.
        extent = np.max(np.stack(highs), axis=0) - np.min(np.stack(lows), axis=0)
    else:  # pragma: no cover - inventory objects always have centres
        centre, extent = None, None

    tags: list[str] = []
    anomalies: list[str] = []
    observations: list[dict[str, Any]] = []
    seen_in: set[str] = set()
    aliases: list[dict[str, str]] = []
    risks: list[dict[str, Any]] = []
    for item in sorted(cluster, key=lambda value: str(value.get("id", ""))):
        for tag in item.get("tags", []) or []:
            if tag not in tags:
                tags.append(tag)
        for anomaly in item.get("anomaly", []) or []:
            if anomaly not in anomalies:
                anomalies.append(anomaly)
        seen_in.update(str(view) for view in item.get("seen_in", []) or [])
        observations.extend(item.get("observations", []) or [])
        aliases.append({"id": str(item.get("id", "")),
                        "name": str(item.get("name", ""))})
        if item.get("risk"):
            risks.append(item["risk"])

    observations.sort(key=lambda observation: (
        str(observation.get("view_id", "")),
        str(observation.get("name", ""))))

    risk: dict[str, Any] = {}
    if risks:
        # Keep the strongest signal of the fragments.  The queue may also use
        # the original per-object risk table through consolidate_map.
        for key in ("semantic", "primitive", "coverage", "total"):
            values = [float(item.get(key, 0.0)) for item in risks]
            risk[key] = max(values)
        best = max(risks, key=lambda item: float(item.get("total", 0.0)))
        risk["stats"] = dict(best.get("stats", {}))

    target = {
        "id": "",
        "kind": "object",
        "name": name,
        "center": [float(value) for value in centre] if centre is not None else None,
        "extent": [float(value) for value in extent] if extent is not None else None,
        "tags": tags,
        "seen_in": sorted(seen_in),
        "risk": risk,
        "position_confidence": _worst_confidence(
            [str(item.get("position_confidence", "high")) for item in cluster]),
        "observations": observations,
        "anomaly": anomalies,
        "plane": None,
        "family": family_name(name, cfg),
        "aliases": aliases,
    }
    return target


def consolidate_inventory(inventory: dict[str, Any],
                          cfg: dict[str, Any]) -> tuple[dict[str, Any],
                                                        dict[str, Any]]:
    """Return ``(inventory_merged, consolidate_map)``.

    Objects with the same normalised name are grouped when their centres are
    closer than ``merge_distance_h`` or their AABBs overlap by more than
    ``merge_aabb_iou``, subject to a pairwise size-ratio check.  Regions and
    surfaces are copied unchanged.
    """
    consolidate_cfg = cfg.get("consolidate", {})
    distance_limit = float(consolidate_cfg.get("merge_distance_h", 0.25))
    ratio_range = [float(value)
                   for value in consolidate_cfg.get("merge_size_ratio",
                                                     [0.4, 2.5])]
    iou_limit = float(consolidate_cfg.get("merge_aabb_iou", 0.2))

    targets = [dict(target) for target in inventory.get("targets", [])]
    objects = sorted([target for target in targets if target.get("kind") == "object"],
                     key=lambda target: str(target.get("id", "")))
    others = [target for target in targets if target.get("kind") != "object"]

    by_name: dict[str, list[int]] = defaultdict(list)
    for index, target in enumerate(objects):
        by_name[normalise_name(str(target.get("name", "")), consolidate_cfg)].append(index)

    uf = _UnionFind(len(objects))
    merge_edges: list[dict[str, Any]] = []
    for indices in by_name.values():
        for position, i in enumerate(indices):
            for j in indices[position + 1:]:
                a, b = objects[i], objects[j]
                centre_a = _centre_vector(a)
                centre_b = _centre_vector(b)
                extent_a = _extent_vector(a)
                extent_b = _extent_vector(b)
                if centre_a is None or centre_b is None:
                    continue
                if not size_ratio_ok(extent_a, extent_b, ratio_range):
                    continue
                distance = float(np.linalg.norm(centre_a - centre_b))
                box_a, box_b = _aabb(a), _aabb(b)
                iou = aabb_iou(box_a, box_b) if box_a and box_b else 0.0
                if distance < distance_limit or iou > iou_limit:
                    if uf.find(i) != uf.find(j):
                        uf.union(i, j)
                        merge_edges.append({
                            "a": str(a.get("id")),
                            "b": str(b.get("id")),
                            "distance_h": distance,
                            "aabb_iou": iou,
                        })

    clusters: dict[int, list[int]] = defaultdict(list)
    for index in range(len(objects)):
        clusters[uf.find(index)].append(index)

    # Deterministic order: by the smallest original index in each cluster.
    ordered_clusters = sorted(clusters.values(), key=lambda indices: min(indices))
    merged_targets: list[dict[str, Any]] = []
    groups: list[dict[str, Any]] = []
    id_map: dict[str, str] = {}
    for cluster_index, indices in enumerate(ordered_clusters, 1):
        cluster = [objects[index] for index in indices]
        merged = _merge_cluster(cluster, cfg)
        merged["id"] = f"o{cluster_index:02d}"
        merged_targets.append(merged)
        old_ids = [str(item.get("id")) for item in
                   sorted(cluster, key=lambda value: str(value.get("id", "")))]
        for old_id in old_ids:
            id_map[old_id] = merged["id"]
        groups.append({
            "new_id": merged["id"],
            "old_ids": old_ids,
            "names": sorted({str(item.get("name", "")) for item in cluster}),
            "merged": len(cluster) > 1,
            "family": merged["family"],
        })

    for target in others:
        copied = dict(target)
        copied.setdefault("family", "")
        copied.setdefault("aliases", [{"id": str(target.get("id", "")),
                                       "name": str(target.get("name", ""))}])
        merged_targets.append(copied)
        id_map[str(target.get("id"))] = str(target.get("id"))

    merged_doc = {
        "scene": inventory.get("scene"),
        "counts": {
            **dict(inventory.get("counts", {})),
            "objects_before_consolidate": len(objects),
            "objects_after_consolidate": len(ordered_clusters),
            "merged_groups": sum(1 for cluster in ordered_clusters
                                 if len(cluster) > 1),
            "objects_merged_away": len(objects) - len(ordered_clusters),
        },
        "stats": {
            **dict(inventory.get("stats", {})),
            "consolidate": {
                "name_prefix_strip": list(
                    consolidate_cfg.get("name_prefix_strip", [])),
                "name_suffix_strip": list(
                    consolidate_cfg.get("name_suffix_strip", [])),
                "merge_distance_h": distance_limit,
                "merge_size_ratio": ratio_range,
                "merge_aabb_iou": iou_limit,
                "merge_edges": len(merge_edges),
                "families": dict(sorted(Counter(
                    target["family"] for target in merged_targets
                    if target.get("kind") == "object").items())),
            },
        },
        "targets": merged_targets,
    }
    map_doc = {
        "scene": inventory.get("scene"),
        "object_prefix": "o",
        "map": id_map,
        "groups": groups,
        "edges": merge_edges,
        "unmapped_old_ids": sorted(
            str(target.get("id")) for target in targets
            if str(target.get("id")) not in id_map),
    }
    return merged_doc, map_doc
