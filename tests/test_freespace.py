import numpy as np

from gsinspect.config import load_yaml, REPO_ROOT
from gsinspect.scene.frame import Frame
from gsinspect.scene.freespace import build_freespace
from gsinspect.scene.occupancy import Occupancy

CFG = load_yaml(REPO_ROOT / "configs" / "default.yaml")


def test_freespace_components_and_safety():
    voxel = 0.025
    nx = ny = 40
    nz = 40
    occ = Occupancy(
        occupied=np.zeros((nx, ny, nz), dtype=bool),
        opacity_sum=np.zeros((nx, ny, nz), dtype=np.float32),
        origin=np.zeros(3),
        voxel_size=voxel,
    )
    # obstacle block at camera-height slice
    occ.occupied[16:22, 16:22, 14:31] = True

    # floor points cover the room footprint densely
    xs = np.arange(2, 39) * voxel + voxel / 2
    gx, gy = np.meshgrid(xs, xs, indexing="ij")
    floor = np.column_stack([gx.ravel(), gy.ravel(), np.zeros(gx.size)])
    frame = Frame(np.eye(3), np.zeros(3), 1.0)

    free = build_freespace(occ, floor, frame, CFG["freespace"])
    assert free.free.shape == (nx, ny)
    assert free.outline[20, 20]
    assert not free.free[18, 18]          # inside the obstacle block
    assert not free.free[0, 0]            # outside the room outline
    # safety distance: cells within 0.12 H of the obstacle are not free
    safe_cells = int(np.ceil(0.12 / voxel))
    assert not free.free[18 - safe_cells + 1, 18]
    # a cell well away from the obstacle but inside the outline is free
    assert free.free[6, 6]
    assert free.free.sum() > 0
