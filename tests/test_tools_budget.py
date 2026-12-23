from pathlib import Path

import numpy as np

from gsinspect.agent.session import TargetSession
from gsinspect.scene.freespace import FreeSpace
from gsinspect.state import Budget
from gsinspect.tools.base import ToolContext
from gsinspect.tools.depth_layers import depth_layers
from gsinspect.tools.look_from import look_from
from gsinspect.tools.orbit import orbit
from gsinspect.tools.show_depth import show_depth


class FakeRenderer:
    def render(self, poses, width, height, fov_deg):
        m = len(poses)
        return {
            "rgb": np.zeros((m, height, width, 3), dtype=np.float32),
            "depth": np.ones((m, height, width), dtype=np.float32),
            "alpha": np.ones((m, height, width), dtype=np.float32),
        }


class FakeSceneState:
    def __init__(self, max_views):
        self.budget = Budget(max_scene_api_calls=10)
        self.budget.add_target("o01", max_views=max_views,
                               max_api_calls=2)
        self.views = {
            "s01_v00": {
                "id": "s01_v00",
                "pose": np.eye(4).tolist(),
                "fov": 75.0,
                "width": 64,
                "height": 48,
                "target_id": None,
                "images": {"rgb": "x.png", "depth": "x.npz",
                           "alpha": "x.png"},
            },
        }
        self.queue = {"items": [{"id": "o01"}]}

    def find_view(self, view_id):
        return self.views.get(view_id)

    def register_view(self, view):
        self.views[view["id"]] = view
        return view

    def remaining_queue_ids(self, current_id=None):
        return []


class EmptySession:
    pass


def _ctx(tmp_path, max_views):
    state = FakeSceneState(max_views)
    target = {"id": "o01", "name": "cabinet", "kind": "object",
              "center": [0.0, 0.0, 0.5], "extent": [0.2, 0.2, 0.2]}
    session = TargetSession(target=target,
                            budget=state.budget.target("o01"),
                            cfg={}, run_dir=Path(tmp_path),
                            out_dir=Path(tmp_path))
    free = FreeSpace(free=np.ones((20, 20), dtype=bool),
                     outline=np.ones((20, 20), dtype=bool),
                     obstacles=np.zeros((20, 20), dtype=bool),
                     discarded_cells=0,
                     origin=np.array([-1.0, -1.0, 0.0]), voxel_size=0.1)
    cfg = {
        "render": {"fov_deg": 75.0, "alpha_threshold": 0.05},
        "planning": {
            "orbit_n_azimuth": 4,
            "orbit_elevations_deg": [0.0],
            "radius_factor": 1.5,
            "radius_factor_range": [1.5, 3.5],
            "radius_retry_steps": 2,
            "min_distance_h": 0.15,
            "reach_z_range_h": [0.15, 0.95],
            "occlusion_visibility_min": 0.5,
            "occlusion_depth_tol_h": 0.05,
            "occlusion_render_resolution": [32, 24],
            "orbit_render_height": 48,
        },
        "tools": {"orbit_render_width": 64, "verify_vlm_calls": 0},
    }
    ctx = ToolContext(
        scene="synthetic", cfg=cfg, renderer=FakeRenderer(),
        freespace=free, targets={"o01": target}, run_dir=Path(tmp_path),
        out_dir=Path(tmp_path), scene_state=state, session=session)
    return ctx, state, session


def test_orbit_returns_budget_error_when_no_views_remain(tmp_path):
    ctx, state, session = _ctx(tmp_path, max_views=0)
    result = orbit(ctx, "o01")
    assert result["ok"] is False
    assert result["error"]["code"] == "budget_exhausted"


def test_look_from_returns_budget_error_when_no_views_remain(tmp_path):
    ctx, state, session = _ctx(tmp_path, max_views=0)
    result = look_from(ctx, "o01", azimuth=0, elevation=0)
    assert result["ok"] is False
    assert result["error"]["code"] == "budget_exhausted"


def test_show_depth_needs_two_view_slots(tmp_path):
    ctx, state, session = _ctx(tmp_path, max_views=1)
    result = show_depth(ctx, "s01_v00")
    assert result["ok"] is False
    assert result["error"]["code"] == "budget_exhausted"
    assert result["error"]["remaining_views"] == 1


def test_unknown_target_and_view_are_structured_errors(tmp_path):
    ctx, state, session = _ctx(tmp_path, max_views=4)
    assert orbit(ctx, "o99")["error"]["code"] == "unknown_target"
    assert show_depth(ctx, "s99")["error"]["code"] == "unknown_view"


def test_depth_layers_returns_budget_error_when_no_views_remain(tmp_path):
    ctx, state, session = _ctx(tmp_path, max_views=0)
    result = depth_layers(ctx, "s01_v00", [0, 0, 16, 16])
    assert result["ok"] is False
    assert result["error"]["code"] == "budget_exhausted"
