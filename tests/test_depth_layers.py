from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from gsinspect.agent.session import TargetSession
from gsinspect.render.renderer import Renderer
from gsinspect.scene.frame import Frame
from gsinspect.scene.ply import GaussianCloud
from gsinspect.state import Budget
from gsinspect.tools.base import ToolContext
from gsinspect.tools.depth_layers import depth_layers


def _sh_colour(rgb):
    return (np.asarray(rgb, dtype=np.float32) - 0.5) / 0.28209479177387814


def _plane(z: float, colour, opacity: float, *, size: float = 0.8,
           n: int = 60) -> GaussianCloud:
    xs = np.linspace(-size, size, n, dtype=np.float32)
    grid_x, grid_y = np.meshgrid(xs, xs)
    means = np.stack([grid_x.ravel(), grid_y.ravel(),
                      np.full(grid_x.size, z, dtype=np.float32)], axis=1)
    count = means.shape[0]
    quats = np.tile(np.array([1, 0, 0, 0], dtype=np.float32), (count, 1))
    scales = np.tile(np.array([0.025, 0.025, 0.002], dtype=np.float32),
                     (count, 1))
    opacities = np.full(count, opacity, dtype=np.float32)
    sh = np.tile(_sh_colour(colour)[None, None, :], (count, 1, 1))
    return GaussianCloud(means=means, quats=quats, scales=scales,
                         opacities=opacities, sh=sh)


def _merge(*clouds) -> GaussianCloud:
    return GaussianCloud(
        means=np.concatenate([c.means for c in clouds]),
        quats=np.concatenate([c.quats for c in clouds]),
        scales=np.concatenate([c.scales for c in clouds]),
        opacities=np.concatenate([c.opacities for c in clouds]),
        sh=np.concatenate([c.sh for c in clouds]))


class _Scene:
    def __init__(self, view, budget):
        self.view_index = {view["id"]: view}
        self.budget = budget
        self.baseline = None
        self.views = []
        self.queue = {"items": [{"id": "o01"}]}

    def find_view(self, view_id):
        return self.view_index.get(view_id)

    def register_view(self, view):
        self.view_index[view["id"]] = view
        self.views.append(view)
        return view

    def remaining_queue_ids(self, current_id=None):
        return []


def _render_view(tmp_path: Path, cloud: GaussianCloud, cfg, view_id="v1"):
    frame = Frame(R=np.eye(3), origin=np.zeros(3), H=1.0)
    renderer = Renderer(cloud, frame, cfg["render"])
    pose = np.eye(4)
    width = height = 96
    fov = 60.0
    out = renderer.render(pose[None], width, height, fov)
    folder = tmp_path / "views"
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(folder / f"{view_id}_depth.npz",
                        depth=out["depth"][0].astype(np.float32))
    Image.fromarray((out["alpha"][0] * 255).astype(np.uint8)).save(
        folder / f"{view_id}_alpha.png")
    Image.fromarray((out["rgb"][0] * 255).astype(np.uint8)).save(
        folder / f"{view_id}_rgb.png")
    view = {
        "id": view_id, "pose": pose.tolist(), "fov": fov,
        "width": width, "height": height, "purpose": "test",
        "images": {"depth": f"views/{view_id}_depth.npz",
                   "alpha": f"views/{view_id}_alpha.png",
                   "rgb": f"views/{view_id}_rgb.png"},
    }
    return renderer, view


def _ctx(tmp_path, cloud, view):
    cfg = {
        "render": {"fov_deg": 60.0, "alpha_threshold": 0.05,
                   "device": "cuda", "batch_size": 2},
        "depth_layers": {
            "n_slabs": 24, "slab_pad_h": 0.05,
            "layer_min_weight": 0.2, "layer_min_gap_h": 0.03,
            "edge_grad_rel": 0.05, "edge_dilate_px": 2,
            "alpha_min": 0.9, "flag_multi_layer_frac": 0.15,
            "flag_spread_abs": 0.20,
        },
    }
    budget = Budget(max_scene_api_calls=100)
    budget.add_target("o01", max_views=10, max_api_calls=10)
    scene = _Scene(view, budget)
    target = {"id": "o01", "name": "test", "kind": "object",
              "center": [0, 0, 1.2], "extent": [0.2, 0.2, 0.2],
              "tags": []}
    session = TargetSession(target=target, budget=budget.target("o01"),
                            cfg=cfg, run_dir=tmp_path,
                            out_dir=tmp_path)
    renderer = Renderer(cloud, Frame(R=np.eye(3), origin=np.zeros(3), H=1.0),
                        cfg["render"])
    ctx = ToolContext(scene="synthetic", cfg=cfg, renderer=renderer,
                      freespace=None, targets={"o01": target},
                      run_dir=tmp_path, out_dir=tmp_path,
                      scene_state=scene, session=session)
    return ctx


@pytest.mark.gpu
def test_single_plane_is_one_layer(tmp_path):
    cloud = _plane(1.0, (0.6, 0.4, 0.2), 0.99)
    _renderer, view = _render_view(tmp_path, cloud, {
        "render": {"fov_deg": 60.0, "alpha_threshold": 0.05}})
    ctx = _ctx(tmp_path, cloud, view)
    result = depth_layers(ctx, "v1", [8, 8, 88, 88])
    assert result["ok"] is True
    assert result["measurement"]["multi_layer_frac"] < 0.05
    assert result["measurement"]["alpha_sum_diff_p95"] < 0.02


@pytest.mark.gpu
def test_two_semitransparent_planes_are_two_layers(tmp_path):
    cloud = _merge(_plane(1.0, (0.9, 0.2, 0.2), 0.5, n=30),
                   _plane(1.5, (0.2, 0.2, 0.9), 0.8, n=60))
    _renderer, view = _render_view(tmp_path, cloud, {
        "render": {"fov_deg": 60.0, "alpha_threshold": 0.05}})
    ctx = _ctx(tmp_path, cloud, view)
    result = depth_layers(ctx, "v1", [8, 8, 88, 88])
    assert result["ok"] is True
    measurement = result["measurement"]
    assert measurement["multi_layer_frac"] > 0.2
    assert measurement["layer_gap_median_h"] is not None
    assert abs(measurement["layer_gap_median_h"] - 0.5) < 0.08
    assert "multi_layer" in measurement["flags"]


@pytest.mark.gpu
def test_opaque_object_in_front_of_background_is_not_two_layers(tmp_path):
    background = _plane(1.5, (0.5, 0.5, 0.5), 0.99, size=0.8)
    object_cloud = _plane(0.8, (0.9, 0.1, 0.1), 0.99, size=0.12, n=12)
    cloud = _merge(background, object_cloud)
    _renderer, view = _render_view(tmp_path, cloud, {
        "render": {"fov_deg": 60.0, "alpha_threshold": 0.05}})
    ctx = _ctx(tmp_path, cloud, view)
    # A tight box around the object; only its contour touches the background.
    result = depth_layers(ctx, "v1", [40, 40, 56, 56])
    assert result["ok"] is True
    assert result["measurement"]["multi_layer_frac"] < 0.15
