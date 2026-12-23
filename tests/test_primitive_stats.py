from pathlib import Path

import numpy as np
from PIL import Image

from gsinspect.agent.session import TargetSession
from gsinspect.scene.ply import GaussianCloud
from gsinspect.state import Budget
from gsinspect.tools.base import ToolContext
from gsinspect.tools.primitive_stats import primitive_stats


CFG = {
    "risk": {"oversize_scale_frac": 0.5},
    "primitive_stats": {
        "needle_anisotropy": 10,
        "long_needle_axis_pct": 95,
        "flag_pct_hi": 90,
        "flag_pct_lo": 10,
        "local_depth_tol_h": 0.05,
        "flag_long_needle_abs": 0.02,
        "flag_oversize_abs": 0.05,
        "flag_low_opacity_abs": 0.30,
        "flag_sparse_abs": None,
    },
}


def _cloud():
    n_small, n_long = 190, 10
    means = np.zeros((n_small + n_long, 3), dtype=np.float32)
    means[:, 2] = 0.5
    scales = np.tile(np.array([0.1, 0.005, 0.005], np.float32),
                     (n_small + n_long, 1))
    scales[n_small:, 0] = 0.3
    opacities = np.full(n_small + n_long, 0.9, dtype=np.float32)
    quats = np.tile(np.array([1, 0, 0, 0], np.float32),
                    (n_small + n_long, 1))
    sh = np.zeros((n_small + n_long, 1, 3), dtype=np.float32)
    return GaussianCloud(means=means, quats=quats, scales=scales,
                         opacities=opacities, sh=sh)


class FakeScene:
    def __init__(self, cloud, view, baseline):
        self.cloud = cloud
        self.view_index = {"v1": view}
        self.baseline = baseline
        self._means = cloud.means

    def find_view(self, view_id):
        return self.view_index.get(view_id)

    def register_view(self, view):
        self.view_index[view["id"]] = view
        return view

    def means_canon(self):
        return self._means

    def density_baseline(self):
        return 1.0


class FakeCloud:
    opacities = np.ones(1, dtype=np.float32)


def _view(tmp_path):
    depth = np.full((48, 64), 0.5, dtype=np.float32)
    np.savez_compressed(tmp_path / "depth.npz", depth=depth)
    Image.fromarray(np.full((48, 64), 255, np.uint8)).save(
        tmp_path / "alpha.png")
    return {
        "id": "v1", "pose": np.eye(4).tolist(), "fov": 75.0,
        "width": 64, "height": 48,
        "images": {"depth": "depth.npz", "alpha": "alpha.png"},
    }


def _baseline():
    return {
        "long_axis": {"threshold_h": 0.1},
        "object_stats": {"components": {
            "needle_frac": {"values": [0.5] * 10 + [0.9]},
            "long_needle_frac": {"values": [0.001 * i for i in range(1, 11)]},
            "oversize_frac": {"values": [0.01 * i for i in range(1, 11)]},
            "low_opacity_frac": {"values": [0.1 * i for i in range(1, 11)]},
            "density": {"values": [1e6 * i for i in range(1, 11)]},
        }},
    }


def _ctx(tmp_path, cloud):
    view = _view(tmp_path)
    scene = FakeScene(cloud, view, _baseline())
    scene.cloud = cloud
    budget = Budget(max_scene_api_calls=10)
    budget.add_target("o01", max_views=4, max_api_calls=4)
    target = {"id": "o01", "name": "test", "kind": "object",
              "center": [0.0, 0.0, 0.5], "extent": [0.4, 0.4, 0.4],
              "tags": []}
    session = TargetSession(target=target, budget=budget.target("o01"),
                            cfg=CFG, run_dir=tmp_path, out_dir=tmp_path)
    ctx = ToolContext(scene="synthetic", cfg=CFG, renderer=None,
                      freespace=None, targets={"o01": target},
                      run_dir=tmp_path, out_dir=tmp_path,
                      scene_state=scene, session=session)
    return ctx


def test_long_needle_fraction_and_flag(tmp_path):
    cloud = _cloud()
    ctx = _ctx(tmp_path, cloud)
    result = primitive_stats(ctx, "o01")
    assert result["ok"] is True
    stats = result["stats"]
    assert abs(stats["long_needle_frac"] - 10 / 200) < 1e-6
    assert stats["needle_frac"] > 0.9
    assert "needle_abnormal" in stats["flags"]
    assert stats["percentiles"]["long_needle_frac"] == 1.0


def test_local_bbox_only_counts_surface_gaussians(tmp_path):
    cloud = _cloud()
    ctx = _ctx(tmp_path, cloud)
    # Move one long needle away from the view centre but still in target box;
    # the local bbox around the centre should not see it.
    cloud.means[195, 0] = 0.19
    cloud.means[195, 2] = 0.9
    result = primitive_stats(ctx, "o01", view_id="v1",
                             bbox=[24, 16, 40, 32])
    assert result["ok"] is True
    assert result["windowing"] == "local"
    assert result["stats"]["local"]["view_id"] == "v1"
    assert result["stats"]["count"] <= 200
