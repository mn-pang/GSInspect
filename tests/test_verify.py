import numpy as np

from gsinspect.render.camera import camera_pose_look_at
from gsinspect.state import Budget
from gsinspect.tools.base import ToolContext
from gsinspect.tools.verify import verify_view_existence
from gsinspect.tools.views import geometry_visibility
from gsinspect.vlm import VLMResponse


TARGET = {"id": "o01", "name": "cabinet", "kind": "object",
          "center": [0.0, 0.0, 0.5], "extent": [0.2, 0.2, 0.2]}


class FakeSceneState:
    def __init__(self):
        self.budget = Budget(max_scene_api_calls=20)
        self.budget.add_target("o01", max_views=8, max_api_calls=8)
        self.findings = []


class FakeSession:
    target_id = "o01"
    target = TARGET

    def __init__(self):
        self.verify_calls = 0
        self.view_by_id = {}
        self.measurements = {}


class FakeVLM:
    def __init__(self, present=True):
        self.present = present
        self.calls = 0
        self.model = "fake"

    def chat(self, messages, *, schema=None, meta=None, tools=None,
             tool_choice=None):
        self.calls += 1
        return VLMResponse(
            text="", data={"present": self.present, "note": "test reply"},
            model="fake", usage={"total_tokens": 1}, latency_s=0.0)


def _cfg(verify_calls=2):
    return {
        "planning": {"occlusion_visibility_min": 0.5,
                     "occlusion_depth_tol_h": 0.05},
        "tools": {"verify_vlm_calls": verify_calls,
                  "verify_crop_margin": 0.25},
        "render": {"alpha_threshold": 0.05},
    }


def _pose():
    return camera_pose_look_at([0.0, -1.0, 0.5], [0.0, 0.0, 0.5])


def _arrays(depth_value=1.0, alpha_value=1.0):
    width, height = 640, 480
    return {
        "rgb": np.zeros((height, width, 3), dtype=np.float32),
        "depth": np.full((height, width), depth_value, dtype=np.float32),
        "alpha": np.full((height, width), alpha_value, dtype=np.float32),
    }


def _ctx(tmp_path, vlm=None, cfg=None):
    state = FakeSceneState()
    session = FakeSession()
    ctx = ToolContext(
        scene="synthetic", cfg=cfg or _cfg(), renderer=None, freespace=None,
        targets={"o01": TARGET}, run_dir=tmp_path, out_dir=tmp_path,
        scene_state=state, session=session, vlm=vlm)
    return ctx, session, state


def _view(ratio, view_id="o01_v00_e+00"):
    return {
        "id": view_id,
        "geometry_visibility": ratio,
        "target_centre_px": [320.0, 240.0],
        "images": {"rgb": "rgb.png"},
    }


def test_geometry_visibility_clear_and_occluded():
    pose = _pose()
    ratio, centre = geometry_visibility(
        pose, TARGET, _arrays(1.2)["depth"], _arrays(1.0)["alpha"],
        640, 480, 75.0, 0.05, 0.05)
    assert ratio >= 0.9
    assert 0 <= centre[0] < 640 and 0 <= centre[1] < 480
    ratio_occluded, _ = geometry_visibility(
        pose, TARGET, _arrays(0.5)["depth"], _arrays(1.0)["alpha"],
        640, 480, 75.0, 0.05, 0.05)
    assert ratio_occluded == 0.0


def test_geometry_visible_skips_vlm(tmp_path):
    vlm = FakeVLM()
    ctx, session, _ = _ctx(tmp_path, vlm)
    view = _view(1.0)
    warning = verify_view_existence(
        ctx, [view], {view["id"]: _arrays()})
    assert view["target_visible"] is True
    assert view["visible_basis"] == "geometry"
    assert vlm.calls == 0
    assert warning is None


def test_occluded_view_uses_vlm_and_present_overrides(tmp_path):
    vlm = FakeVLM(present=True)
    ctx, session, state = _ctx(tmp_path, vlm)
    view = _view(0.0)
    session.view_by_id[view["id"]] = view
    warning = verify_view_existence(
        ctx, [view], {view["id"]: _arrays()})
    assert vlm.calls == 1
    assert view["target_visible"] is True
    assert view["visible_basis"] == "vlm"
    assert session.verify_calls == 1
    assert state.budget.target("o01").verify_calls_used == 1
    assert warning is None
    assert (tmp_path / view["verify_image"]).exists()


def test_vlm_present_false_keeps_target_invisible(tmp_path):
    vlm = FakeVLM(present=False)
    ctx, session, _ = _ctx(tmp_path, vlm)
    view = _view(0.0)
    warning = verify_view_existence(
        ctx, [view], {view["id"]: _arrays()})
    assert vlm.calls == 1
    assert view["target_visible"] is False
    assert view["visible_basis"] == "vlm"
    assert warning is not None
    assert "not visible in any view" in warning


def test_vlm_budget_exhausted_falls_back_to_geometry(tmp_path):
    vlm = FakeVLM()
    ctx, session, _ = _ctx(tmp_path, vlm, cfg=_cfg(verify_calls=0))
    view = _view(0.0)
    warning = verify_view_existence(
        ctx, [view], {view["id"]: _arrays()})
    assert vlm.calls == 0
    assert view["target_visible"] is False
    assert view["visible_basis"] == "geometry"
    assert warning is not None
