import numpy as np

from gsinspect.inventory.risk import compute_risks, risk_table
from gsinspect.scene.frame import Frame
from gsinspect.scene.ply import GaussianCloud
from gsinspect.state import Target


def _cloud():
    n = 130
    means = np.zeros((n, 3), dtype=np.float32)
    scales = np.tile(np.array([0.01, 0.01, 0.01], np.float32), (n, 1))
    scales[100:120] = np.array([1.0, 0.01, 0.01], np.float32)
    scales[120:130] = np.array([0.5, 0.5, 0.5], np.float32)
    opacities = np.full(n, 0.9, dtype=np.float32)
    opacities[100:120] = 0.05
    quats = np.tile(np.array([1.0, 0.0, 0.0, 0.0], np.float32), (n, 1))
    sh = np.zeros((n, 16, 3), dtype=np.float32)
    return GaussianCloud(means=means, quats=quats, scales=scales,
                         opacities=opacities, sh=sh)


def test_primitive_stats_and_ranking():
    cloud = _cloud()
    frame = Frame(R=np.eye(3), origin=np.zeros(3), H=1.0)
    good = Target(id="o01", kind="object", name="bad",
                  center=[0, 0, 0], extent=[0.1, 0.1, 0.1],
                  seen_in=["v1", "v2", "v3"])
    empty = Target(id="o02", kind="object", name="empty",
                   center=[1, 0, 0], extent=[0.1, 0.1, 0.1])
    targets = compute_risks([good, empty], cloud, frame, {})
    stats = targets[0].risk["stats"]
    assert stats["count"] == 130
    assert abs(stats["needle_frac"] - 20 / 130) < 1e-6
    assert abs(stats["low_opacity_frac"] - 20 / 130) < 1e-6
    # Needle Gaussians (max scale 1.0) also exceed the 0.05 oversize
    # threshold, so 20 needle + 10 cube = 30 / 130.
    assert abs(stats["oversize_frac"] - 30 / 130) < 1e-6
    assert targets[0].risk["primitive"] > targets[1].risk["primitive"]
    table = risk_table(targets, "toy", {})
    assert [row["id"] for row in table["rows"]] == ["o01", "o02"]


def test_surface_has_no_semantic_primitive_score():
    cloud = _cloud()
    frame = Frame(R=np.eye(3), origin=np.zeros(3), H=1.0)
    surface = Target(id="w01", kind="surface", name="wall",
                     center=[0, 0, 0], extent=[0.1, 0.1, 0.1])
    compute_risks([surface], cloud, frame, {})
    assert surface.risk["primitive"] == 0.0
    assert surface.risk["coverage"] == 0.0
