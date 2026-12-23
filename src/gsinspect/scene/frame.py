"""Canonical-frame <-> reconstruction-frame transform."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class Frame:
    """Canonical frame definition.

    ``R`` is a 3x3 rotation whose columns are the canonical x/y/z axes
    expressed in the reconstruction frame.  ``origin`` is the canonical
    origin in the reconstruction frame (its z coordinate is the floor
    plane).  ``H`` is the floor-to-ceiling (or floor-to-98th-percentile)
    distance in reconstruction units.  The canonical transform is

        p_canon = R^T (p_recon - origin) / H

    so the canonical frame has z up, floor at z=0, and lengths in units of H.
    """

    R: np.ndarray
    origin: np.ndarray
    H: float
    up: np.ndarray | None = None
    floor_t: float | None = None

    def __post_init__(self) -> None:
        self.R = np.asarray(self.R, dtype=np.float64).reshape(3, 3)
        self.origin = np.asarray(self.origin, dtype=np.float64).reshape(3)
        if self.up is not None:
            self.up = np.asarray(self.up, dtype=np.float64).reshape(3)
        if self.floor_t is not None:
            self.floor_t = float(self.floor_t)

    # ---- points -----------------------------------------------------
    def canon_to_recon(self, points: np.ndarray) -> np.ndarray:
        points = np.asarray(points, dtype=np.float64)
        return (self.R @ (self.H * points).T).T + self.origin

    def recon_to_canon(self, points: np.ndarray) -> np.ndarray:
        points = np.asarray(points, dtype=np.float64)
        return (self.R.T @ (points - self.origin).T).T / self.H

    # ---- poses (camera-to-world, canonical -> reconstruction) -------
    def pose_canon_to_recon(self, pose_canon: np.ndarray) -> np.ndarray:
        pose_canon = np.asarray(pose_canon, dtype=np.float64)
        R_cam, C_cam = pose_canon[:3, :3], pose_canon[:3, 3]
        pose = np.eye(4, dtype=np.float64)
        pose[:3, :3] = self.R @ R_cam
        pose[:3, 3] = self.H * (self.R @ C_cam) + self.origin
        return pose

    def pose_recon_to_canon(self, pose_recon: np.ndarray) -> np.ndarray:
        pose_recon = np.asarray(pose_recon, dtype=np.float64)
        R_cam, C_cam = pose_recon[:3, :3], pose_recon[:3, 3]
        pose = np.eye(4, dtype=np.float64)
        pose[:3, :3] = self.R.T @ R_cam
        pose[:3, 3] = (self.R.T @ (C_cam - self.origin)) / self.H
        return pose

    def depth_recon_to_canon(self, depth_recon: np.ndarray) -> np.ndarray:
        return np.asarray(depth_recon, dtype=np.float32) / self.H

    # ---- io ---------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "R": self.R.tolist(),
            "origin": self.origin.tolist(),
            "H": float(self.H),
        }
        if self.up is not None:
            out["up"] = self.up.tolist()
        if self.floor_t is not None:
            out["floor_t"] = float(self.floor_t)
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Frame":
        return cls(
            R=np.asarray(data["R"], dtype=np.float64),
            origin=np.asarray(data["origin"], dtype=np.float64),
            H=float(data["H"]),
            up=data.get("up"),
            floor_t=data.get("floor_t"),
        )
