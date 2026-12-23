"""PLY reading and 3DGS activation transforms."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from plyfile import PlyData

SH_DEGREE = 3
SH_COEFFS = (SH_DEGREE + 1) ** 2  # 16


@dataclass
class GaussianCloud:
    """Activated Gaussian parameters (float32, numpy)."""

    means: np.ndarray       # (N, 3)
    quats: np.ndarray       # (N, 4), wxyz, normalized
    scales: np.ndarray      # (N, 3), exp of raw
    opacities: np.ndarray   # (N,), sigmoid of raw
    sh: np.ndarray          # (N, 16, 3)
    path: str | None = None

    def __len__(self) -> int:
        return int(self.means.shape[0])


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    out = np.empty_like(x)
    pos = x >= 0
    with np.errstate(over="ignore", under="ignore"):
        out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
        e = np.exp(x[~pos])
        out[~pos] = e / (1.0 + e)
    return out


def _normalize_quats(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float32)
    norm = np.linalg.norm(q, axis=1, keepdims=True)
    bad = ~np.isfinite(norm) | (norm < 1e-12)
    q = q / np.where(bad, 1.0, norm)
    q[bad[:, 0]] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    return q


def _activate_scales(raw: np.ndarray, clip: float = 30.0) -> np.ndarray:
    # The clip only guards against pathological inputs (exp overflow); real
    # pretrained scenes have log-scales around -5, far inside the range.
    return np.exp(np.clip(np.asarray(raw, dtype=np.float32), -clip, clip))


def read_ply(path: str | Path) -> GaussianCloud:
    """Read a standard 3DGS ply by attribute name (not column order)."""
    path = str(path)
    if not Path(path).exists():
        raise FileNotFoundError(path)
    vertices = PlyData.read(path, mmap=True)["vertex"]
    names = set(vertices.data.dtype.names or ())

    def col(name: str) -> np.ndarray:
        if name not in names:
            raise KeyError(f"missing ply attribute {name!r} in {path}")
        return np.asarray(vertices[name], dtype=np.float32)

    means = np.stack([col("x"), col("y"), col("z")], axis=1)
    n = means.shape[0]
    quats = _normalize_quats(np.stack([col("rot_0"), col("rot_1"), col("rot_2"), col("rot_3")], axis=1))
    scales = _activate_scales(np.stack([col("scale_0"), col("scale_1"), col("scale_2")], axis=1))
    opacities = _sigmoid(col("opacity"))

    f_dc = np.stack([col("f_dc_0"), col("f_dc_1"), col("f_dc_2")], axis=1)  # (N, 3)
    f_rest_names = [f"f_rest_{i}" for i in range(45)]
    f_rest = np.stack([col(name) for name in f_rest_names], axis=1)        # (N, 45), channel-major
    f_rest = f_rest.reshape(n, 3, 15).transpose(0, 2, 1)                  # (N, 15, 3)
    sh = np.concatenate([f_dc[:, None, :], f_rest], axis=1)               # (N, 16, 3)
    return GaussianCloud(means=means, quats=quats, scales=scales,
                         opacities=opacities, sh=sh, path=path)
