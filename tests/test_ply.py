from pathlib import Path

import numpy as np
import pytest
from plyfile import PlyData, PlyElement

from gsinspect.scene.ply import read_ply

from conftest import DATA


def _make_ply(path, order, n=16, seed=0):
    rng = np.random.default_rng(seed)
    values = {
        "x": rng.normal(size=n).astype(np.float32),
        "y": rng.normal(size=n).astype(np.float32),
        "z": rng.normal(size=n).astype(np.float32),
        "nx": np.zeros(n, np.float32),
        "ny": np.zeros(n, np.float32),
        "nz": np.zeros(n, np.float32),
        "opacity": rng.normal(0, 2, n).astype(np.float32),
        "rot_0": rng.normal(0, 1, n).astype(np.float32),
        "rot_1": rng.normal(0, 1, n).astype(np.float32),
        "rot_2": rng.normal(0, 1, n).astype(np.float32),
        "rot_3": rng.normal(0, 1, n).astype(np.float32),
    }
    for i in range(3):
        values[f"f_dc_{i}"] = rng.normal(0, 1, n).astype(np.float32)
        values[f"scale_{i}"] = rng.normal(0, 0.2, n).astype(np.float32)
    for i in range(45):
        values[f"f_rest_{i}"] = rng.normal(0, 1, n).astype(np.float32)
    dtype = [(name, "f4") for name in order]
    arr = np.zeros(n, dtype=dtype)
    for name in order:
        arr[name] = values[name]
    PlyData([PlyElement.describe(arr, "vertex")], text=False).write(path)
    return values


def test_ply_roundtrip_and_property_order(tmp_path):
    names = (["x", "y", "z"] + ["nx", "ny", "nz"]
             + [f"f_dc_{i}" for i in range(3)]
             + [f"f_rest_{i}" for i in range(45)]
             + ["opacity"] + [f"scale_{i}" for i in range(3)]
             + [f"rot_{i}" for i in range(4)])
    p1, p2 = tmp_path / "a.ply", tmp_path / "b.ply"
    v1 = _make_ply(p1, names, seed=1)
    v2 = _make_ply(p2, list(reversed(names)), seed=1)
    c1, c2 = read_ply(p1), read_ply(p2)
    assert len(c1) == 16
    for a, b in ((c1.means, c2.means), (c1.quats, c2.quats),
                 (c1.scales, c2.scales), (c1.opacities, c2.opacities),
                 (c1.sh, c2.sh)):
        np.testing.assert_allclose(a, b, rtol=0, atol=0)

    # activations match an independent computation
    op = 1.0 / (1.0 + np.exp(-v1["opacity"]))
    np.testing.assert_allclose(c1.opacities, op, rtol=1e-6, atol=1e-6)
    sc = np.exp(np.stack([v1[f"scale_{i}"] for i in range(3)], 1))
    np.testing.assert_allclose(c1.scales, sc, rtol=1e-6, atol=1e-6)
    qn = np.linalg.norm(np.stack([v1[f"rot_{i}"] for i in range(4)], 1), axis=1)
    np.testing.assert_allclose(np.linalg.norm(c1.quats, axis=1), 1.0, atol=1e-6)
    assert np.allclose(np.linalg.norm(c1.quats, axis=1), np.ones(16))

    # SH packing: f_rest is channel-major
    dc = np.stack([v1[f"f_dc_{i}"] for i in range(3)], 1)
    rest = np.stack([v1[f"f_rest_{i}"] for i in range(45)], 1).reshape(16, 3, 15)
    np.testing.assert_allclose(c1.sh[:, 0, :], dc, atol=1e-6)
    np.testing.assert_allclose(c1.sh[:, 1:, :], rest.transpose(0, 2, 1), atol=1e-6)


def test_extreme_inputs_are_finite(tmp_path):
    names = (["x", "y", "z"] + ["nx", "ny", "nz"]
             + [f"f_dc_{i}" for i in range(3)]
             + [f"f_rest_{i}" for i in range(45)]
             + ["opacity"] + [f"scale_{i}" for i in range(3)]
             + [f"rot_{i}" for i in range(4)])
    p = tmp_path / "extreme.ply"
    _make_ply(p, names, n=4, seed=2)
    # Rewrite a few fields to extreme values.
    data = PlyData.read(p)["vertex"].data.copy()
    data["opacity"][:2] = [-1e4, 1e4]
    for i in range(3):
        data[f"scale_{i}"][:2] = [1e4, -1e4]
    for i in range(4):
        data[f"rot_{i}"][2] = 0.0
    PlyData([PlyElement.describe(data, "vertex")], text=False).write(p)
    cloud = read_ply(p)
    for arr in (cloud.means, cloud.quats, cloud.scales, cloud.opacities, cloud.sh):
        assert np.isfinite(arr).all()
    assert np.allclose(np.linalg.norm(cloud.quats[2]), 1.0)


@pytest.mark.realdata
def test_real_example_scene():
    path = Path(__file__).resolve().parents[1] / "examples" / "example_scene" / "example.ply"
    if not path.exists():
        pytest.skip("example.ply not available; run examples/make_toy_scene.py")
    cloud = read_ply(path)
    assert len(cloud) > 1000
    assert 0.0005 <= float(np.median(cloud.scales)) <= 0.1
