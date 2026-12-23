from pathlib import Path

import numpy as np
from PIL import Image

from gsinspect.calib.crossview import (auto_pairs, direction_check,
                                       same_camera_center)
from gsinspect.render.camera import intrinsics


def _write_view(root: Path, view_id: str, pose, depth_value: float,
                colour=(0.5, 0.5, 0.5), alpha_value: float = 1.0,
                width: int = 64, height: int = 48, fov: float = 75.0):
    folder = root / "views"
    folder.mkdir(parents=True, exist_ok=True)
    depth = np.full((height, width), depth_value, dtype=np.float32)
    alpha = np.full((height, width), alpha_value, dtype=np.float32)
    rgb = np.zeros((height, width, 3), dtype=np.float32)
    rgb[:] = colour
    np.savez_compressed(folder / f"{view_id}_depth.npz", depth=depth)
    Image.fromarray((alpha * 255).astype(np.uint8)).save(
        folder / f"{view_id}_alpha.png")
    Image.fromarray((rgb * 255).astype(np.uint8)).save(
        folder / f"{view_id}_rgb.png")
    return {
        "id": view_id,
        "pose": np.asarray(pose, dtype=float).tolist(),
        "fov": fov,
        "width": width,
        "height": height,
        "images": {
            "depth": f"views/{view_id}_depth.npz",
            "alpha": f"views/{view_id}_alpha.png",
            "rgb": f"views/{view_id}_rgb.png",
        },
    }


def _pose(tx: float = 0.0) -> np.ndarray:
    pose = np.eye(4)
    pose[0, 3] = tx
    return pose


CFG = {
    "cross_view": {"alpha_min": 0.9, "depth_tol_h": 0.02,
                   "depth_tol_rel": 0.02, "min_overlap": 0.3,
                   "min_parallax_deg": 1.0},
    "depth_layers": {"edge_grad_rel": 0.05, "edge_dilate_px": 1},
}


def test_consistent_plane_and_colour_diff(tmp_path):
    a = _write_view(tmp_path, "a", _pose(0.0), 1.0, colour=(1, 0, 0))
    b = _write_view(tmp_path, "b", _pose(0.1), 1.0, colour=(0, 0, 1))
    stats = direction_check(a, b, tmp_path, CFG)
    assert stats["depth_inconsistent_frac"] == 0.0
    assert stats["consistent"] > 0
    assert stats["occluded"] == 0
    assert stats["overlap"] > 0.5
    assert stats["parallax_median_deg"] > 1.0
    assert abs(stats["color_diff_median"] - 2 / 3) < 1e-3


def test_through_and_occluded_are_classified_separately(tmp_path):
    a = _write_view(tmp_path, "a", _pose(0.0), 1.0)
    through = _write_view(tmp_path, "through", _pose(0.1), 1.5)
    occluded = _write_view(tmp_path, "occluded", _pose(0.1), 0.5)
    stats = direction_check(a, through, tmp_path, CFG)
    assert stats["through"] > 0
    assert stats["depth_inconsistent_frac"] == 1.0
    stats = direction_check(a, occluded, tmp_path, CFG)
    assert stats["occluded"] > 0
    assert stats["through"] == 0


def test_same_camera_center_is_rejected_by_auto_pairs(tmp_path):
    a = _write_view(tmp_path, "a", _pose(0.0), 1.0)
    b = _write_view(tmp_path, "b", _pose(0.0), 1.0)
    assert same_camera_center(a, b)
    selected, rejected = auto_pairs(a, {"seen_in": ["b"]}, [b], {"b": b},
                                    tmp_path, CFG)
    assert selected == []
    assert rejected[0]["reason"] == "same_center"


def test_auto_pairs_returns_qualified_views(tmp_path):
    a = _write_view(tmp_path, "a", _pose(0.0), 1.0, colour=(1, 0, 0))
    b = _write_view(tmp_path, "b", _pose(0.1), 1.0, colour=(0, 0, 1))
    selected, rejected = auto_pairs(a, {"seen_in": ["b"]}, [],
                                    {"b": b}, tmp_path, CFG)
    assert len(selected) == 1
    assert selected[0][0]["id"] == "b"
    assert rejected == []


def test_low_overlap_is_rejected(tmp_path):
    a = _write_view(tmp_path, "a", _pose(0.0), 1.0)
    # Move the camera far enough that the projected region is outside.
    far = _pose(20.0)
    b = _write_view(tmp_path, "b", far, 1.0)
    stats = direction_check(a, b, tmp_path, CFG)
    assert stats["overlap"] < 0.3
    selected, rejected = auto_pairs(a, {"seen_in": ["b"]}, [],
                                    {"b": b}, tmp_path, CFG)
    assert selected == []
    assert rejected[0]["reason"] == "low_overlap"


def test_parallelism_and_crop_k():
    K = intrinsics(60.0, 100, 80)
    assert abs(K[0, 2] - 50) < 1e-9


def test_tool_rejects_same_center_pair(tmp_path):
    from gsinspect.agent.session import TargetSession
    from gsinspect.state import Budget
    from gsinspect.tools.base import ToolContext
    from gsinspect.tools.cross_view_check import cross_view_check

    a = _write_view(tmp_path, "a", _pose(0.0), 1.0)
    b = _write_view(tmp_path, "b", _pose(0.0), 1.0)

    class Scene:
        budget = Budget(max_scene_api_calls=10)
        view_index = {"a": a, "b": b}

        def find_view(self, view_id):
            return self.view_index.get(view_id)

        def register_view(self, view):
            return view

    Scene.budget.add_target("o01", max_views=4, max_api_calls=4)
    target = {"id": "o01", "name": "target", "kind": "object",
              "center": [0, 0, 1], "extent": [0.2, 0.2, 0.2]}
    session = TargetSession(target=target,
                            budget=Scene.budget.target("o01"),
                            cfg=CFG, run_dir=tmp_path, out_dir=tmp_path)
    ctx = ToolContext(scene="synthetic", cfg=CFG, renderer=None,
                      freespace=None, targets={"o01": target},
                      run_dir=tmp_path, out_dir=tmp_path,
                      scene_state=Scene(), session=session)
    result = cross_view_check(ctx, "a", [8, 8, 56, 40], "b")
    assert result["ok"] is False
    assert result["error"]["code"] == "insufficient_parallax"
