from pathlib import Path

import numpy as np
import torch

from gsinspect.scene.ply import read_ply


def test_gsplat_export_is_readable_by_the_m1_loader(tmp_path):
    from gsplat import export_splats

    n = 7
    torch.manual_seed(0)
    means = torch.randn(n, 3)
    scales = torch.full((n, 3), -4.0)
    quats = torch.nn.functional.normalize(torch.randn(n, 4), dim=-1)
    opacities = torch.full((n,), 1.0)
    sh0 = torch.randn(n, 1, 3)
    shN = torch.randn(n, 15, 3)
    path = tmp_path / "export.ply"
    export_splats(means=means, scales=scales, quats=quats,
                  opacities=opacities, sh0=sh0, shN=shN,
                  format="ply", save_to=str(path))
    cloud = read_ply(path)
    assert len(cloud) == n
    assert cloud.sh.shape == (n, 16, 3)
    assert np.allclose(cloud.means, means.numpy(), atol=1e-6)
    assert np.allclose(cloud.scales, np.exp(-4.0), atol=1e-6)
    assert np.allclose(cloud.opacities, 1.0 / (1.0 + np.exp(-1.0)),
                       atol=1e-6)
