"""Free-space extraction from the occupancy grid."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy import ndimage

from .frame import Frame
from .occupancy import Occupancy

CROSS = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)


@dataclass
class FreeSpace:
    free: np.ndarray          # (nx, ny) bool, largest 4-connected component
    outline: np.ndarray       # room footprint
    obstacles: np.ndarray     # (nx, ny) bool at camera-height slice
    discarded_cells: int
    origin: np.ndarray
    voxel_size: float


def build_freespace(occ: Occupancy, floor_points_recon: np.ndarray,
                    frame: Frame, cfg: dict[str, Any]) -> FreeSpace:
    nx, ny, nz = occ.shape
    floor_c = frame.recon_to_canon(floor_points_recon.astype(np.float64))
    outline = np.zeros((nx, ny), dtype=bool)
    ix = np.floor((floor_c[:, 0] - occ.origin[0]) / occ.voxel_size).astype(int)
    iy = np.floor((floor_c[:, 1] - occ.origin[1]) / occ.voxel_size).astype(int)
    ok = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
    outline[ix[ok], iy[ok]] = True
    outline = ndimage.binary_closing(
        outline, structure=np.ones((3, 3), dtype=bool),
        iterations=int(cfg["closing_iterations"]), border_value=0,
    )
    outline = ndimage.binary_fill_holes(outline)

    z_lo, z_hi = (float(v) for v in cfg["z_slice"])
    iz0 = int(np.floor((z_lo - occ.origin[2]) / occ.voxel_size))
    iz1 = int(np.ceil((z_hi - occ.origin[2]) / occ.voxel_size))
    iz0 = max(0, min(nz - 1, iz0))
    iz1 = max(0, min(nz - 1, iz1))
    obstacles = occ.occupied[:, :, iz0:iz1 + 1].any(axis=2)

    dist = ndimage.distance_transform_edt(~obstacles) * occ.voxel_size
    free = outline & ~obstacles & (dist >= float(cfg["safety_distance_h"]))

    labels, n = ndimage.label(free, structure=CROSS)
    if n == 0:
        raise RuntimeError("free-space extraction produced no connected component")
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    largest = int(np.argmax(sizes))
    largest_mask = labels == largest
    discarded = int(free.sum() - largest_mask.sum())
    return FreeSpace(free=largest_mask, outline=outline, obstacles=obstacles,
                     discarded_cells=discarded, origin=occ.origin.copy(),
                     voxel_size=occ.voxel_size)


def draw_overview(path: str | Path, occ: Occupancy, freespace: FreeSpace,
                  stations: list[dict[str, Any]] | None = None,
                  scene: str | None = None) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    nx, ny, _ = occ.shape
    rgb = np.ones((nx, ny, 3), dtype=np.float32)
    rgb[freespace.outline] = (0.82, 0.82, 0.82)
    rgb[freespace.obstacles] = (0.35, 0.35, 0.35)
    rgb[freespace.free] = (0.55, 0.85, 0.55)
    extent = [
        occ.origin[0],
        occ.origin[0] + nx * occ.voxel_size,
        occ.origin[1],
        occ.origin[1] + ny * occ.voxel_size,
    ]
    fig, ax = plt.subplots(figsize=(8, 8), dpi=110)
    ax.imshow(np.transpose(rgb, (1, 0, 2)), origin="lower", extent=extent,
              interpolation="nearest")
    if stations:
        for s in stations:
            pos = s["position"]
            ax.plot(pos[0], pos[1], "o", color="#c62828", markersize=7)
            ax.annotate(str(s["id"]), (pos[0], pos[1]), xytext=(4, 4),
                        textcoords="offset points", color="#8e0000", fontsize=9)
    ax.set_xlabel("x [H]")
    ax.set_ylabel("y [H]")
    title = "Top view: outline (grey), obstacles (dark), free space (green)"
    if scene:
        title = f"{scene}: " + title
    ax.set_title(title, fontsize=9)
    ax.set_aspect("equal")
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
