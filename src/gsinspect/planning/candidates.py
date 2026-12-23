"""Spherical candidate poses around a target."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from ..render.camera import camera_pose_look_at


@dataclass
class Candidate:
    target_id: str
    azimuth_index: int
    azimuth_deg: float
    elevation_deg: float
    radius_factor: float
    distance: float
    center: list[float]
    pose: list[list[float]]
    label: str = ""
    status: str = "candidate"     # accepted | rejected
    reason: str | None = None     # unreachable_freespace | unreachable_z | occluded
    visibility: float | None = None
    radius_attempts: int = 1

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def target_ball_radius(target: dict[str, Any]) -> float:
    extent = target.get("extent")
    if not extent:
        raise ValueError(f"target {target.get('id')} has no extent")
    return 0.5 * float(np.linalg.norm(np.asarray(extent, dtype=np.float64)))


def radius_distances(radius_factor: float, radius_factor_max: float,
                     radius_min: float, ball_radius: float,
                     steps: int) -> list[tuple[float, float]]:
    """Return unique ``(effective_radius_factor, distance)`` retry steps."""
    if steps < 1:
        steps = 1
    factors = np.linspace(float(radius_factor), float(radius_factor_max),
                          max(1, int(steps)))
    seen: set[float] = set()
    out: list[tuple[float, float]] = []
    for factor in factors:
        distance = max(float(factor) * ball_radius, float(radius_min))
        if distance in seen:
            continue
        seen.add(distance)
        out.append((distance / ball_radius if ball_radius > 0 else float(factor),
                    distance))
    return out


def make_candidate(target: dict[str, Any], *, azimuth_index: int,
                   azimuth_deg: float, elevation_deg: float,
                   radius_factor: float, distance: float,
                   label: str) -> Candidate:
    center = np.asarray(target["center"], dtype=np.float64)
    az = math.radians(float(azimuth_deg))
    el = math.radians(float(elevation_deg))
    direction = np.array([math.cos(el) * math.cos(az),
                          math.cos(el) * math.sin(az),
                          math.sin(el)], dtype=np.float64)
    position = center + float(distance) * direction
    pose = camera_pose_look_at(position, center)
    return Candidate(
        target_id=str(target["id"]),
        azimuth_index=int(azimuth_index),
        azimuth_deg=float(azimuth_deg),
        elevation_deg=float(elevation_deg),
        radius_factor=float(radius_factor),
        distance=float(distance),
        center=[float(v) for v in position],
        pose=pose.tolist(),
        label=label,
    )


def elevation_tag(elevation_deg: float) -> str:
    return f"{float(elevation_deg):+03.0f}"
