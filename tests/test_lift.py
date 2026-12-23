import numpy as np
from PIL import Image

from gsinspect.inventory.lift import lift_entry
from gsinspect.inventory.parse import InventoryEntry
from gsinspect.render.camera import camera_pose_look_at


def _view(tmp_path, depth, alpha_fill=255):
    height, width = depth.shape
    np.savez_compressed(tmp_path / "depth.npz", depth=depth.astype(np.float32))
    alpha = np.full((height, width), alpha_fill, dtype=np.uint8)
    Image.fromarray(alpha).save(tmp_path / "alpha.png")
    pose = camera_pose_look_at([0.0, -2.0, 0.0], [0.0, 0.0, 0.0])
    return {
        "id": "v0", "width": width, "height": height, "fov": 75.0,
        "pose": pose.tolist(),
        "images": {"depth": "depth.npz", "alpha": "alpha.png"},
    }


def _entry(bbox=(280, 200, 360, 280)):
    return InventoryEntry(
        view_id="v0", name="box", bbox=list(bbox), materials=[],
        kind_hint="object", anomaly=None, confidence=0.9)


def test_lift_constant_depth(tmp_path):
    depth = np.full((480, 640), 2.0, dtype=np.float32)
    view = _view(tmp_path, depth)
    record = lift_entry(_entry(), view, tmp_path,
                        {"lift_center_frac": 0.5,
                         "lift_min_valid_pixels": 5,
                         "depth_iqr_warn_frac": 0.3})
    assert record["position_confidence"] == "high"
    assert np.allclose(record["center"], [0.0, 0.0, 0.0], atol=1e-6)
    focal = (640 / 2.0) / np.tan(np.radians(75.0) / 2.0)
    expected_w = 80 * 2.0 / focal
    assert abs(record["extent"][0] - expected_w) < 1e-6
    assert record["lift"]["valid_pixels"] == 40 * 40


def test_lift_low_confidence_when_depth_spans_two_surfaces(tmp_path):
    depth = np.full((480, 640), 2.0, dtype=np.float32)
    depth[200:280, 280:320] = 0.5
    depth[200:280, 320:360] = 3.5
    view = _view(tmp_path, depth)
    record = lift_entry(_entry(), view, tmp_path,
                        {"lift_center_frac": 0.5,
                         "lift_min_valid_pixels": 5,
                         "depth_iqr_warn_frac": 0.3})
    assert record["position_confidence"] == "low"
    assert record["lift"]["depth_iqr_ratio"] > 0.3


def test_lift_fails_on_transparent_box(tmp_path):
    depth = np.full((480, 640), 2.0, dtype=np.float32)
    view = _view(tmp_path, depth, alpha_fill=0)
    record = lift_entry(_entry(), view, tmp_path,
                        {"lift_center_frac": 0.5,
                         "lift_min_valid_pixels": 5,
                         "depth_iqr_warn_frac": 0.3})
    assert record["center"] is None
    assert record["position_confidence"] == "failed"
    assert record["lift"]["status"] == "no_valid_pixels"
