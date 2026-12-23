"""Merge per-view inventory entries into 3D targets."""

from __future__ import annotations

import re
from collections import Counter
from typing import Any

import numpy as np

from ..state import Target

_PUNCT_RE = re.compile(r"[\s\W_]+", re.UNICODE)


def normalise_name(name: str) -> str:
    return _PUNCT_RE.sub("", name.strip().lower())


def names_match(a: str, b: str) -> bool:
    na, nb = normalise_name(a), normalise_name(b)
    if not na or not nb:
        return False
    return na == nb or na in nb or nb in na


def _extent_norm(extent: Any) -> float:
    return float(np.linalg.norm(np.asarray(extent, dtype=np.float64)))


def size_ratio_ok(a: Any, b: Any, ratio_range: list[float]) -> bool:
    na, nb = _extent_norm(a), _extent_norm(b)
    if na <= 0 or nb <= 0:
        return False
    ratio = max(na, nb) / min(na, nb)
    return float(ratio_range[0]) <= ratio <= float(ratio_range[1])


def _median_vector(values: list[list[float]]) -> list[float]:
    return [float(v) for v in np.median(np.asarray(values, dtype=np.float64),
                                        axis=0)]


def _worst_confidence(values: list[str]) -> str:
    order = {"high": 0, "low": 1, "failed": 2}
    return max(values, key=lambda v: order.get(v, 0))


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


def merge_entries(entries: list[dict[str, Any]], cfg: dict[str, Any],
                  prefix: str) -> list[Target]:
    """Greedy union-find merge of lifted entries with 3D centres."""
    max_distance = float(cfg.get("merge_max_distance_h", 0.10))
    ratio_range = [float(v) for v in cfg.get("merge_size_ratio", [0.5, 2.0])]

    usable = [e for e in entries if e.get("center") is not None]
    singles = [e for e in entries if e.get("center") is None]

    uf = _UnionFind(len(usable))
    for i in range(len(usable)):
        for j in range(i + 1, len(usable)):
            a, b = usable[i], usable[j]
            if not names_match(a["name"], b["name"]):
                continue
            dist = float(np.linalg.norm(np.asarray(a["center"], dtype=np.float64)
                                        - np.asarray(b["center"], dtype=np.float64)))
            if dist > max_distance:
                continue
            if not size_ratio_ok(a.get("extent"), b.get("extent"), ratio_range):
                continue
            uf.union(i, j)

    clusters: dict[int, list[dict[str, Any]]] = {}
    for index, entry in enumerate(usable):
        clusters.setdefault(uf.find(index), []).append(entry)

    targets: list[Target] = []
    ordered = list(clusters.values())
    for cluster in ordered:
        names = [e["name"] for e in cluster]
        name = Counter(names).most_common(1)[0][0]
        centers = [e["center"] for e in cluster]
        extents = [e["extent"] for e in cluster if e.get("extent") is not None]
        tags: list[str] = []
        for entry in cluster:
            for tag in entry.get("materials", []):
                if tag not in tags:
                    tags.append(tag)
        anomalies: list[str] = []
        for entry in cluster:
            anomaly = entry.get("anomaly")
            if anomaly and anomaly.get("type") not in anomalies:
                anomalies.append(anomaly["type"])
        seen_in = sorted({e["view_id"] for e in cluster})
        observations = [{
            "view_id": e["view_id"],
            "name": e["name"],
            "bbox": e["bbox"],
            "center": e["center"],
            "extent": e["extent"],
            "confidence": e.get("confidence"),
            "position_confidence": e.get("position_confidence"),
            "materials": e.get("materials", []),
            "anomaly": e.get("anomaly"),
            "source": e.get("source", "vlm"),
        } for e in cluster]
        targets.append(Target(
            id="", kind="object", name=name,
            center=_median_vector(centers),
            extent=_median_vector(extents) if extents else None,
            tags=tags, seen_in=seen_in,
            position_confidence=_worst_confidence(
                [e.get("position_confidence", "high") for e in cluster]),
            observations=observations, anomaly=anomalies,
        ))

    for entry in singles:
        targets.append(Target(
            id="", kind="object", name=entry["name"],
            center=None, extent=None,
            tags=list(entry.get("materials", [])),
            seen_in=[entry["view_id"]],
            position_confidence="failed",
            observations=[entry],
            anomaly=[entry["anomaly"]["type"]] if entry.get("anomaly") else [],
        ))

    for index, target in enumerate(targets, 1):
        target.id = f"{prefix}{index:02d}"
    return targets
