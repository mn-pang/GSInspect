import numpy as np
import pytest

from gsinspect.config import load_yaml, REPO_ROOT
from gsinspect.scene.normalize import normalize_scene
from gsinspect.scene.ply import GaussianCloud

from conftest import random_rotation

CFG = load_yaml(REPO_ROOT / "configs" / "default.yaml")


def _room_points(rng, with_ceiling=True, n_floor=16000, n_wall=4000, n_ceiling=6000):
    Lx, Ly, h = 3.2, 2.6, 2.4
    pts = []
    # floor
    pts.append(np.column_stack([
        rng.uniform(-Lx / 2, Lx / 2, n_floor),
        rng.uniform(-Ly / 2, Ly / 2, n_floor),
        np.zeros(n_floor),
    ]))
    # walls
    for axis, side in ((0, 1), (0, -1), (1, 1), (1, -1)):
        m = n_wall
        p = np.zeros((m, 3))
        if axis == 0:
            p[:, 0] = side * Lx / 2
            p[:, 1] = rng.uniform(-Ly / 2, Ly / 2, m)
        else:
            p[:, 1] = side * Ly / 2
            p[:, 0] = rng.uniform(-Lx / 2, Lx / 2, m)
        p[:, 2] = rng.uniform(0, h, m)
        pts.append(p)
    if with_ceiling:
        pts.append(np.column_stack([
            rng.uniform(-Lx / 2, Lx / 2, n_ceiling),
            rng.uniform(-Ly / 2, Ly / 2, n_ceiling),
            np.full(n_ceiling, h),
        ]))
    # a closed box (furniture) in a corner: its top is parallel to the floor
    bx, by, bz = 0.9, 0.6, 0.7
    cx, cy = -Lx / 2 + bx / 2 + 0.15, -Ly / 2 + by / 2 + 0.15
    per_face = 600
    for z in (0.0, bz):
        pts.append(np.column_stack([
            rng.uniform(cx - bx / 2, cx + bx / 2, per_face),
            rng.uniform(cy - by / 2, cy + by / 2, per_face),
            np.full(per_face, z),
        ]))
    for x in (cx - bx / 2, cx + bx / 2):
        pts.append(np.column_stack([
            np.full(per_face, x),
            rng.uniform(cy - by / 2, cy + by / 2, per_face),
            rng.uniform(0, bz, per_face),
        ]))
    for y in (cy - by / 2, cy + by / 2):
        pts.append(np.column_stack([
            rng.uniform(cx - bx / 2, cx + bx / 2, per_face),
            np.full(per_face, y),
            rng.uniform(0, bz, per_face),
        ]))
    return np.concatenate(pts, axis=0), h


def _sim(pts, h, R, s, t):
    pts = (R @ (s * pts.T)).T + t
    n = len(pts)
    up_truth = R @ np.array([0.0, 0.0, 1.0])
    cloud = GaussianCloud(
        means=pts.astype(np.float32),
        quats=np.tile(np.array([1.0, 0, 0, 0], np.float32), (n, 1)),
        scales=np.full((n, 3), 0.01, np.float32),
        opacities=np.ones(n, np.float32),
        sh=np.zeros((n, 1, 3), np.float32),
    )
    return cloud, up_truth, s * h


def _norm_cfg(seed):
    c = dict(CFG["normalize"])
    c.update({"seed": seed, "rendering_fov_deg": CFG["render"]["fov_deg"],
              "strip": CFG["strip"], "manual_up": None})
    return c


@pytest.mark.parametrize("with_ceiling", [True, False])
def test_synthetic_room_orientation(with_ceiling):
    rng = np.random.default_rng(7)
    for i in range(10):
        pts, h = _room_points(rng, with_ceiling=with_ceiling)
        R = random_rotation(rng)
        s = float(rng.uniform(0.4, 2.0))
        t = rng.uniform(-3, 3, 3)
        cloud, up_truth, h_truth = _sim(pts, h, R, s, t)
        res = normalize_scene(cloud, _norm_cfg(seed=i))
        assert res.decision == "auto", (with_ceiling, i, res.diagnostics)
        assert res.frame is not None
        angle = np.degrees(np.arccos(np.clip(abs(np.dot(res.up, up_truth)), -1, 1)))
        assert angle < 3.0, (with_ceiling, i, angle)
        rel = abs(res.frame.H / h_truth - 1.0)
        assert rel < (0.05 if with_ceiling else 0.10), (with_ceiling, i, rel)
