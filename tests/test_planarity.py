from pathlib import Path

import numpy as np
from PIL import Image

from gsinspect.agent.session import TargetSession
from gsinspect.render.camera import (camera_pose_look_at, intrinsics,
                                     project_points)
from gsinspect.scene.ply import GaussianCloud
from gsinspect.state import Budget
from gsinspect.tools.base import ToolContext
from gsinspect.tools.planarity import planarity


CFG = {
    "render": {"alpha_threshold": 0.05},
    "planarity": {
        "cell_h": 0.02, "band_h": 0.05, "max_range_h": 1.5,
        "max_incidence_deg": 75, "min_points_per_cell": 3,
        "tol_h": 0.01, "flag_rough_frac": 0.10, "spot_views": 0,
        "restrict_to_target": True,
    },
}


def _depth_for(height_fn, pose, width: int = 96, height: int = 96,
               fov: float = 70.0):
    K = intrinsics(fov, width, height)
    u, v = np.meshgrid(np.arange(width), np.arange(height))
    cam = np.stack([(u - K[0, 2]) / K[0, 0],
                    (v - K[1, 2]) / K[1, 1],
                    np.ones_like(u, dtype=np.float64)], axis=-1)
    pose = np.asarray(pose, dtype=np.float64)
    ray = cam @ pose[:3, :3].T
    origin = pose[:3, 3]
    # Solve z = height(x, y) along the ray.
    z = np.zeros((height, width), dtype=np.float64)
    t = np.zeros_like(z)
    for _ in range(4):
        point = origin[None, None, :] + t[..., None] * ray
        surface_z = height_fn(point[..., 0], point[..., 1])
        denom = np.where(np.abs(ray[..., 2]) < 1e-8, 1e-8, ray[..., 2])
        t_new = (surface_z - origin[2]) / denom
        if not np.isfinite(t_new).all():
            break
        t = t_new
    point = origin[None, None, :] + t[..., None] * ray
    z = point[..., 2]
    depth = t.copy()
    # Both t and z are positive along the camera forward axis here.
    depth[~(depth > 0)] = np.nan
    return depth.astype(np.float32), z


def _write_view(root: Path, view_id: str, pose, depth, width=96, height=96,
                fov=70.0):
    folder = root / "views"
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(folder / f"{view_id}.npz", depth=depth)
    Image.fromarray(np.full((height, width), 255, dtype=np.uint8)).save(
        folder / f"{view_id}_alpha.png")
    return {
        "id": view_id, "pose": np.asarray(pose).tolist(), "fov": fov,
        "width": width, "height": height, "purpose": "survey",
        "images": {"depth": f"views/{view_id}.npz",
                   "alpha": f"views/{view_id}_alpha.png"},
    }


class FakeCloud:
    def __init__(self):
        grid = np.linspace(0.3, 0.7, 12)
        xx, yy = np.meshgrid(grid, grid)
        self.means = np.stack([xx.ravel(), yy.ravel(),
                               np.full(xx.size, 0.001)], axis=1).astype(
                                   np.float32)
        self.opacities = np.ones(xx.size, dtype=np.float32)


class FakeSceneState:
    def __init__(self, views, budget):
        self.view_index = {view["id"]: view for view in views}
        self.budget = budget
        self.baseline = None
        self.cloud = FakeCloud()
        self.queue = {"items": [{"id": "floor"}]}

    def find_view(self, view_id):
        return self.view_index.get(view_id)

    def register_view(self, view):
        self.view_index[view["id"]] = view
        return view

    def means_canon(self):
        return self.cloud.means

    def remaining_queue_ids(self, current_id=None):
        return []


def _ctx(tmp_path, views, target):
    budget = Budget(max_scene_api_calls=10)
    budget.add_target("floor", max_views=4, max_api_calls=4)
    scene = FakeSceneState(views, budget)
    session = TargetSession(target=target, budget=budget.target("floor"),
                            cfg=CFG, run_dir=tmp_path, out_dir=tmp_path)
    return ToolContext(scene="synthetic", cfg=CFG, renderer=None,
                       freespace=None, targets={"floor": target},
                       run_dir=tmp_path, out_dir=tmp_path,
                       scene_state=scene, session=session)


def _views(tmp_path, height_fn):
    centers = [[0.35, 0.4, 1.2], [0.65, 0.6, 1.2],
               [0.4, 0.65, 1.1], [0.6, 0.35, 1.1]]
    views = []
    for index, center in enumerate(centers):
        pose = camera_pose_look_at(center, [0.5, 0.5, 0.0],
                                   up=(0.0, 1.0, 0.0))
        depth, _z = _depth_for(height_fn, pose)
        views.append(_write_view(tmp_path, f"v{index}", pose, depth))
    return views


def _target():
    return {
        "id": "floor", "name": "floor", "kind": "surface",
        "center": [0.5, 0.5, 0.0], "extent": [0.4, 0.4, 0.02],
        "tags": ["floor"], "plane": {"normal": [0.0, 0.0, 1.0],
                                  "offset": 0.0},
    }


def test_flat_plane_has_near_zero_residual(tmp_path):
    views = _views(tmp_path, lambda x, y: np.zeros_like(x))
    ctx = _ctx(tmp_path, views, _target())
    result = planarity(ctx, "floor")
    assert result["ok"] is True
    measurement = result["measurement"]
    assert measurement["rms_h"] < 0.003
    assert measurement["rough_frac"] < 0.01
    assert measurement["flags"] == []


def test_known_bump_is_flagged_and_located(tmp_path):
    def bump(x, y):
        return np.where((np.abs(x - 0.5) < 0.08)
                        & (np.abs(y - 0.5) < 0.08), 0.03, 0.0)

    views = _views(tmp_path, bump)
    ctx = _ctx(tmp_path, views, _target())
    result = planarity(ctx, "floor")
    measurement = result["measurement"]
    assert result["ok"] is True
    assert measurement["rough_frac"] > 0.02
    assert "nonplanar" in measurement["flags"]
    components = measurement["exceed_components"]
    assert components
    assert abs(components[0]["centre"][0] - 0.5) < 0.15
    assert abs(components[0]["centre"][1] - 0.5) < 0.15


def test_tilted_plane_is_removed_by_robust_fit(tmp_path):
    def tilt(x, y):
        return 0.02 * (x - 0.5) + 0.015 * (y - 0.5)

    views = _views(tmp_path, tilt)
    ctx = _ctx(tmp_path, views, _target())
    result = planarity(ctx, "floor")
    assert result["ok"] is True
    assert result["measurement"]["rms_h"] < 0.005


def test_furniture_above_band_is_excluded(tmp_path):
    def box(x, y):
        inside = ((np.abs(x - 0.45) < 0.08)
                  & (np.abs(y - 0.55) < 0.08))
        return np.where(inside, 0.2, 0.0)

    views = _views(tmp_path, box)
    ctx = _ctx(tmp_path, views, _target())
    result = planarity(ctx, "floor")
    assert result["ok"] is True
    assert result["measurement"]["excluded_band_frac"] > 0.005
    assert result["measurement"]["rough_frac"] < 0.1
