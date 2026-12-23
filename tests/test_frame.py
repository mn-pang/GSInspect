import numpy as np
import pytest

from gsinspect.render.camera import camera_pose_from_yaw_pitch
from gsinspect.render.renderer import Renderer
from gsinspect.scene.frame import Frame
from gsinspect.scene.ply import GaussianCloud

from conftest import quat_mul_wxyz, quat_wxyz_from_matrix, random_rotation

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.gpu


def _cloud(means):
    n = len(means)
    return GaussianCloud(
        means=np.asarray(means, np.float32),
        quats=np.tile(np.array([1.0, 0, 0, 0], np.float32), (n, 1)),
        scales=np.full((n, 3), 0.08, np.float32),
        opacities=np.full(n, 0.99, np.float32),
        sh=np.tile(np.array([[[0.2, 0.6, 0.3]]], np.float32), (n, 1, 1)),
    )


def test_canonical_transform_matches_direct_render():
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    rng = np.random.default_rng(3)
    means_c = np.array([[-1, 0, 1], [0, 0, 1], [1, 0, 1], [0, 1, 1], [0, -1, 1]],
                       np.float32)
    cloud_c = _cloud(means_c)
    cfg = {"device": "cuda", "batch_size": 4, "near_h": 0.01,
           "far_h": 100.0, "alpha_threshold": 0.05}
    frame_c = Frame(np.eye(3), np.zeros(3), 1.0)
    r_c = Renderer(cloud_c, frame_c, cfg)
    poses = np.stack([camera_pose_from_yaw_pitch([0, 0, 0], y, 0)
                      for y in (0, 60, 120)])

    R = random_rotation(rng)
    H = 1.7
    o = np.array([0.4, -0.3, 0.8])
    means_r = (R @ (H * means_c.T)).T + o
    # rotate the (identity) gaussian orientations
    qR = quat_wxyz_from_matrix(R)
    qs = []
    for _ in range(len(means_c)):
        qs.append(quat_mul_wxyz(qR, np.array([1.0, 0, 0, 0])))
    cloud_r = GaussianCloud(
        means=means_r.astype(np.float32),
        quats=np.array(qs, np.float32),
        scales=(H * cloud_c.scales).astype(np.float32),
        opacities=cloud_c.opacities.copy(),
        sh=cloud_c.sh.copy(),
    )
    frame_r = Frame(R, o, H)
    r_r = Renderer(cloud_r, frame_r, cfg)

    out_c = r_c.render(poses, 160, 120, 75.0)
    out_r = r_r.render(poses, 160, 120, 75.0)
    np.testing.assert_allclose(out_r["rgb"], out_c["rgb"], atol=2e-4, rtol=0)
    np.testing.assert_allclose(out_r["alpha"], out_c["alpha"], atol=1e-5, rtol=0)
    # Depth is returned in canonical units by both renderers.
    mask = np.isfinite(out_c["depth"]) & np.isfinite(out_r["depth"])
    np.testing.assert_allclose(out_r["depth"][mask], out_c["depth"][mask],
                               atol=2e-3, rtol=0)
