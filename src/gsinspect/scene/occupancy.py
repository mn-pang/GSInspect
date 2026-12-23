"""Opacity-weighted voxel occupancy in the canonical frame."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .frame import Frame
from .ply import GaussianCloud


@dataclass
class Occupancy:
    occupied: np.ndarray       # (nx, ny, nz) bool
    opacity_sum: np.ndarray    # (nx, ny, nz) float32
    origin: np.ndarray         # canonical coordinates of the grid corner
    voxel_size: float

    @property
    def shape(self) -> tuple[int, int, int]:
        return tuple(self.occupied.shape)  # type: ignore[return-value]

    def cell_center(self, ix, iy, iz):
        return self.origin + (np.stack([ix, iy, iz], axis=-1) + 0.5) * self.voxel_size


def build_occupancy(cloud: GaussianCloud, frame: Frame,
                    cfg: dict[str, Any]) -> Occupancy:
    pts = frame.recon_to_canon(cloud.means.astype(np.float64))
    voxel = float(cfg["voxel_size_h"])
    lo = pts.min(axis=0) - voxel
    hi = pts.max(axis=0) + voxel
    shape = np.maximum(1, np.ceil((hi - lo) / voxel).astype(int))
    idx = np.floor((pts - lo) / voxel).astype(np.int64)
    idx = np.clip(idx, 0, shape - 1)
    nx, ny, nz = (int(v) for v in shape)
    flat = (idx[:, 0] * ny + idx[:, 1]) * nz + idx[:, 2]
    acc = np.bincount(flat, weights=cloud.opacities.astype(np.float64),
                      minlength=nx * ny * nz)
    acc = acc.reshape(nx, ny, nz).astype(np.float32)
    occupied = acc > float(cfg["opacity_sum_threshold"])
    return Occupancy(occupied=occupied, opacity_sum=acc,
                     origin=lo.astype(np.float64), voxel_size=voxel)
