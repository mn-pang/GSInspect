#!/usr/bin/env python
"""Create a small synthetic room as a standard 3DGS PLY file.

The scene is a rectangular room with a floor, four walls and a simple table
with a box on it. It is small enough to render in a few seconds and exists so
that the pipeline can be exercised without a large pretrained scene.

Usage:
    python examples/make_toy_scene.py --out data/example.ply
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from plyfile import PlyData, PlyElement

# Fixed field list of a standard 3DGS PLY with degree-3 spherical harmonics.
FIELDS = [
    ("x", "f4"), ("y", "f4"), ("z", "f4"),
    ("nx", "f4"), ("ny", "f4"), ("nz", "f4"),
    ("f_dc_0", "f4"), ("f_dc_1", "f4"), ("f_dc_2", "f4"),
    *[(f"f_rest_{i}", "f4") for i in range(45)],
    ("opacity", "f4"),
    ("scale_0", "f4"), ("scale_1", "f4"), ("scale_2", "f4"),
    ("rot_0", "f4"), ("rot_1", "f4"), ("rot_2", "f4"), ("rot_3", "f4"),
]
SH_C0 = 0.28209479177387814


def _logit(p: float) -> float:
    return float(np.log(p / (1.0 - p)))


def _box_plane(center, u_axis, v_axis, half_u, half_v, spacing,
               scale_uv, scale_n, color, opacity=0.99):
    """Sample a rectangular patch of flattened Gaussians on a plane."""
    usize = int(np.floor(2 * half_u / spacing)) + 1
    vsize = int(np.floor(2 * half_v / spacing)) + 1
    u = np.linspace(-half_u, half_u, max(usize, 2))
    v = np.linspace(-half_v, half_v, max(vsize, 2))
    uu, vv = np.meshgrid(u, v)
    center = np.asarray(center, dtype=np.float32)
    u_axis = np.asarray(u_axis, dtype=np.float32)
    v_axis = np.asarray(v_axis, dtype=np.float32)
    n_axis = np.cross(u_axis, v_axis)
    n_axis = n_axis / max(float(np.linalg.norm(n_axis)), 1e-9)
    means = (center[None, :]
             + uu.reshape(-1, 1) * u_axis[None, :]
             + vv.reshape(-1, 1) * v_axis[None, :])
    n = means.shape[0]
    scales = np.zeros((n, 3), dtype=np.float32)
    # Align the thin axis with the plane normal. All planes here are axis
    # aligned, so the per-axis scale assignment is sufficient.
    axes = np.stack([u_axis, v_axis, n_axis], axis=0)
    for i in range(n):
        for axis_index in range(3):
            # scale along each world axis: thin only along the plane normal
            factor = abs(float(axes[axis_index] @ n_axis))
            scales[i, axis_index] = (scale_n if factor > 0.5 else scale_uv)
    quats = np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
                    (n, 1))
    sh_dc = (np.asarray(color, dtype=np.float32) - 0.5) / SH_C0
    return means, scales, quats, np.tile(sh_dc, (n, 1)), np.full(
        n, opacity, dtype=np.float32)


def build_toy_scene(seed: int = 0) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    parts = []

    def add(center, u, v, hu, hv, spacing, scale_uv, scale_n, color,
            opacity=0.99):
        parts.append(_box_plane(center, u, v, hu, hv, spacing, scale_uv,
                                scale_n, color, opacity))

    spacing = 0.05
    # Room: x in [-1.5, 1.5], y in [-1.0, 1.0], walls up to z = 1.0.
    add((0.0, 0.0, 0.0), (1, 0, 0), (0, 1, 0), 1.5, 1.0,
        spacing, 0.07, 0.02, (0.62, 0.52, 0.40))
    add((-1.5, 0.0, 0.5), (0, 1, 0), (0, 0, 1), 1.0, 0.5,
        spacing, 0.07, 0.02, (0.78, 0.80, 0.84))
    add((1.5, 0.0, 0.5), (0, 1, 0), (0, 0, 1), 1.0, 0.5,
        spacing, 0.07, 0.02, (0.74, 0.82, 0.78))
    add((0.0, -1.0, 0.5), (1, 0, 0), (0, 0, 1), 1.5, 0.5,
        spacing, 0.07, 0.02, (0.85, 0.82, 0.74))
    add((0.0, 1.0, 0.5), (1, 0, 0), (0, 0, 1), 1.5, 0.5,
        spacing, 0.07, 0.02, (0.80, 0.76, 0.70))
    # Table top, four legs and a box on top.
    add((0.0, 0.0, 0.42), (1, 0, 0), (0, 1, 0), 0.42, 0.26,
        0.045, 0.045, 0.015, (0.50, 0.33, 0.18))
    for sx in (-0.36, 0.36):
        for sy in (-0.20, 0.20):
            add((sx, sy, 0.21), (1, 0, 0), (0, 1, 0), 0.025, 0.025,
                0.035, 0.035, 0.025, (0.42, 0.28, 0.15))
    add((-0.10, 0.02, 0.52), (1, 0, 0), (0, 1, 0), 0.12, 0.09,
        0.04, 0.035, 0.02, (0.80, 0.20, 0.18))
    # A chair-like block on the floor.
    add((0.95, -0.55, 0.22), (1, 0, 0), (0, 1, 0), 0.18, 0.18,
        0.045, 0.045, 0.015, (0.2, 0.4, 0.7))
    add((0.95, -0.73, 0.42), (1, 0, 0), (0, 0, 1), 0.18, 0.20,
        0.045, 0.045, 0.015, (0.2, 0.4, 0.7))

    means = np.concatenate([p[0] for p in parts], axis=0)
    scales = np.concatenate([p[1] for p in parts], axis=0)
    quats = np.concatenate([p[2] for p in parts], axis=0)
    sh_dc = np.concatenate([p[3] for p in parts], axis=0)
    opacities = np.concatenate([p[4] for p in parts], axis=0)

    # Small positional jitter so the Gaussian cloud is not perfectly regular.
    means = means + rng.normal(0.0, 0.004, size=means.shape).astype(np.float32)
    n = means.shape[0]
    f_rest = np.zeros((n, 45), dtype=np.float32)
    return {
        "means": means.astype(np.float32),
        "scales": scales.astype(np.float32),
        "quats": quats.astype(np.float32),
        "sh_dc": sh_dc.astype(np.float32),
        "f_rest": f_rest,
        "opacities": opacities.astype(np.float32),
    }


def write_ply(doc: dict[str, np.ndarray], path: str | Path) -> None:
    means = doc["means"]
    n = means.shape[0]
    data = np.zeros(n, dtype=FIELDS)
    data["x"], data["y"], data["z"] = means[:, 0], means[:, 1], means[:, 2]
    data["f_dc_0"] = doc["sh_dc"][:, 0]
    data["f_dc_1"] = doc["sh_dc"][:, 1]
    data["f_dc_2"] = doc["sh_dc"][:, 2]
    for i in range(45):
        data[f"f_rest_{i}"] = doc["f_rest"][:, i]
    data["opacity"] = np.log(doc["opacities"] / (1.0 - doc["opacities"]))
    # The loader applies exp() to scales, so store log-scales.
    data["scale_0"] = np.log(doc["scales"][:, 0])
    data["scale_1"] = np.log(doc["scales"][:, 1])
    data["scale_2"] = np.log(doc["scales"][:, 2])
    data["rot_0"] = doc["quats"][:, 0]
    data["rot_1"] = doc["quats"][:, 1]
    data["rot_2"] = doc["quats"][:, 2]
    data["rot_3"] = doc["quats"][:, 3]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    element = PlyElement.describe(data, "vertex")
    PlyData([element], text=False).write(str(path))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="data/example.ply")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    doc = build_toy_scene(seed=args.seed)
    write_ply(doc, args.out)
    print(f"wrote {args.out} with {doc['means'].shape[0]} Gaussians")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
