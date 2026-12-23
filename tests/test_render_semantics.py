import numpy as np
import pytest

from gsinspect.render.renderer import Renderer
from gsinspect.scene.frame import Frame
from gsinspect.scene.ply import GaussianCloud

torch = pytest.importorskip("torch")

pytestmark = pytest.mark.gpu


def _cloud(means, scales=None, quats=None):
    n = len(means)
    if scales is None:
        scales = np.full((n, 3), 0.1, np.float32)
    if quats is None:
        quats = np.tile(np.array([1.0, 0, 0, 0], np.float32), (n, 1))
    sh = np.full((n, 1, 3), 0.8, np.float32)
    return GaussianCloud(means=np.asarray(means, np.float32),
                         quats=np.asarray(quats, np.float32),
                         scales=np.asarray(scales, np.float32),
                         opacities=np.full(n, 0.99, np.float32),
                         sh=sh)


def _renderer(cloud):
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    cfg = {"device": "cuda", "batch_size": 2, "near_h": 0.01,
           "far_h": 100.0, "alpha_threshold": 0.05}
    return Renderer(cloud, Frame(np.eye(3), np.zeros(3), 1.0), cfg)


def test_center_depth_and_camera_translation():
    r = _renderer(_cloud([[0.0, 0.0, 5.0]]))
    H, W = 128, 128
    pose = np.eye(4)
    out = r.render(pose[None], W, H, 75.0)
    cy, cx = H // 2, W // 2
    assert abs(float(out["depth"][0, cy, cx]) - 5.0) < 0.05
    assert out["alpha"][0, cy, cx] > 0.9

    # Move the camera +x: the object moves to the left of the image.
    pose2 = pose.copy()
    pose2[0, 3] = 0.5
    out2 = r.render(pose2[None], W, H, 75.0)
    peak = int(np.argmax(out2["alpha"][0].max(axis=0)))
    assert peak < cx


def test_quaternion_order_anisotropy():
    r = _renderer(_cloud([[0, 0, 5]], scales=[[0.6, 0.05, 0.05]]))
    H, W = 128, 128
    out = r.render(np.eye(4)[None], W, H, 75.0)
    a = out["alpha"][0]
    h_spread = int((a.sum(axis=0) > 0.05).sum())
    v_spread = int((a.sum(axis=1) > 0.05).sum())
    assert h_spread > 3 * v_spread

    c = np.cos(np.pi / 4)
    s = np.sin(np.pi / 4)
    r2 = _renderer(_cloud([[0, 0, 5]], scales=[[0.6, 0.05, 0.05]],
                          quats=[[c, 0, 0, s]]))
    out2 = r2.render(np.eye(4)[None], W, H, 75.0)
    a2 = out2["alpha"][0]
    h2 = int((a2.sum(axis=0) > 0.05).sum())
    v2 = int((a2.sum(axis=1) > 0.05).sum())
    assert v2 > 3 * h2


def test_batch_matches_single():
    cloud = _cloud([[0, 0, 5], [1, 0.5, 4], [0, -1, 6]])
    r = _renderer(cloud)
    H, W = 96, 96
    poses = np.stack([np.eye(4), np.eye(4), np.eye(4)])
    poses[1, 0, 3] = 0.2
    poses[2, 1, 3] = -0.2
    batch = r.render(poses, W, H, 75.0)
    for i in range(3):
        one = r.render(poses[i:i + 1], W, H, 75.0)
        np.testing.assert_allclose(batch["rgb"][i], one["rgb"][0], atol=1e-6)
        np.testing.assert_allclose(batch["alpha"][i], one["alpha"][0], atol=1e-6)
        np.testing.assert_allclose(batch["depth"][i], one["depth"][0], atol=1e-6)
