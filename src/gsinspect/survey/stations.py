"""Station selection by farthest-point sampling on the free-space grid."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from ..scene.freespace import FreeSpace


@dataclass
class StationCandidate:
    xy: np.ndarray
    order: int
    distance: float


def _fps_order(xy: np.ndarray, k: int) -> list[int]:
    n = xy.shape[0]
    if n == 0:
        return []
    centroid = xy.mean(axis=0)
    first = int(np.argmin(((xy - centroid) ** 2).sum(axis=1)))
    selected = [first]
    min_d2 = ((xy - xy[first]) ** 2).sum(axis=1)
    k = min(k, n)
    while len(selected) < k:
        nxt = int(np.argmax(min_d2))
        if min_d2[nxt] <= 0:
            break
        selected.append(nxt)
        d2 = ((xy - xy[nxt]) ** 2).sum(axis=1)
        min_d2 = np.minimum(min_d2, d2)
    return selected


def station_candidates(freespace: FreeSpace, cfg: dict[str, Any]) -> tuple[list[StationCandidate], int]:
    cells = np.argwhere(freespace.free)
    if cells.shape[0] == 0:
        raise RuntimeError("no free cells for station selection")
    xy = freespace.origin[:2] + (cells + 0.5) * freespace.voxel_size
    area = cells.shape[0] * freespace.voxel_size ** 2
    n_target = int(round(area / float(cfg["area_per_station_h2"])))
    n_target = max(int(cfg["stations_min"]), min(int(cfg["stations_max"]), n_target))
    max_order = min(len(xy), max(n_target * 4, n_target + 8))
    order = _fps_order(xy, max_order)
    prev = None
    out: list[StationCandidate] = []
    for rank, idx in enumerate(order):
        if prev is None:
            dist = 0.0
        else:
            dist = float(np.linalg.norm(xy[idx] - xy[prev]))
        out.append(StationCandidate(xy=xy[idx].astype(np.float64), order=rank,
                                    distance=dist))
        prev = idx
    return out, n_target
