"""Surface targets derived from the normalization planes."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from ..scene.frame import Frame
from ..scene.freespace import FreeSpace
from ..state import Target


def room_bounds(freespace: FreeSpace) -> tuple[float, float, float, float]:
    ix, iy = np.where(freespace.outline)
    ox, oy = float(freespace.origin[0]), float(freespace.origin[1])
    step = float(freespace.voxel_size)
    return (ox + ix.min() * step, ox + (ix.max() + 1) * step,
            oy + iy.min() * step, oy + (iy.max() + 1) * step)


def free_centroid(freespace: FreeSpace) -> tuple[float, float]:
    ix, iy = np.where(freespace.free)
    ox, oy = float(freespace.origin[0]), float(freespace.origin[1])
    step = float(freespace.voxel_size)
    return (ox + float(ix.mean()) * step, oy + float(iy.mean()) * step)


def _wall_span(normal_c: np.ndarray, bounds) -> float:
    xmin, xmax, ymin, ymax = bounds
    tangent = np.cross(np.array([0.0, 0.0, 1.0]), normal_c)
    norm = np.linalg.norm(tangent)
    if norm < 1e-9:
        return 0.0
    tangent /= norm
    corners = np.array([[xmin, ymin], [xmin, ymax], [xmax, ymin], [xmax, ymax]])
    proj = corners @ tangent[:2]
    return float(proj.max() - proj.min())


def _recenter(normal_c: np.ndarray, offset_c: float,
              entries: list[dict[str, Any]], bounds, tol: float
              ) -> tuple[np.ndarray | None, list[str]]:
    """Choose a visible patch centre from VLM surface observations."""
    xmin, xmax, ymin, ymax = bounds
    margin = 0.2
    matches = []
    for entry in entries:
        if entry.get("center") is None:
            continue
        center = np.asarray(entry["center"], dtype=np.float64)
        if abs(float(normal_c @ center) - offset_c) > tol:
            continue
        if not (xmin - margin <= center[0] <= xmax + margin
                and ymin - margin <= center[1] <= ymax + margin):
            continue
        matches.append(center)
    if not matches:
        return None, []
    center = np.median(np.stack(matches), axis=0)
    center = center - normal_c * (float(normal_c @ center) - offset_c)
    seen = sorted({entry["view_id"] for entry in entries
                   if entry.get("center") is not None
                   and abs(float(normal_c @ np.asarray(entry["center"]))
                           - offset_c) <= tol})
    return center, seen


def build_surface_targets(frame_doc: dict[str, Any],
                          freespace: FreeSpace,
                          cfg: dict[str, Any],
                          surface_entries: list[dict[str, Any]] | None = None
                          ) -> tuple[list[Target], dict[str, Any]]:
    """Register walls from plane candidates plus floor and ceiling.

    VLM surface observations are used only to place a visible local patch and
    to record coverage; they never create extra surface targets.
    """
    inv = cfg["inventory"]
    frame = Frame.from_dict(frame_doc["frame"])
    up = np.asarray(frame_doc["up"], dtype=np.float64)
    up = up / np.linalg.norm(up)
    min_frac = float(inv.get("surface_min_inlier_frac", 0.05))
    vertical_deg = float(inv.get("surface_vertical_deg", 10.0))
    patch = float(inv.get("surface_patch_size_h", 0.4))
    recenter_tol = float(inv.get("surface_recenter_plane_tol_h", 0.10))
    surface_entries = surface_entries or []
    bounds = room_bounds(freespace)
    xmin, xmax, ymin, ymax = bounds
    cx, cy = free_centroid(freespace)

    groups: dict[int, list[dict[str, Any]]] = {}
    for cand in frame_doc.get("candidates", []):
        frac = float(cand.get("inlier_fraction", 0.0))
        if frac < min_frac:
            continue
        normal = np.asarray(cand["normal"], dtype=np.float64)
        normal = normal / np.linalg.norm(normal)
        angle = math.degrees(math.acos(min(1.0, abs(float(normal @ up)))))
        if abs(angle - 90.0) > vertical_deg:
            continue
        groups.setdefault(int(cand.get("group", -1)), []).append(cand)

    targets: list[Target] = []
    diagnostics: list[dict[str, Any]] = []
    for group, candidates in groups.items():
        best = max(candidates, key=lambda c: float(c["inlier_fraction"]))
        normal = np.asarray(best["normal"], dtype=np.float64)
        normal = normal / np.linalg.norm(normal)
        offset = float(best["offset"])
        normal_c = frame.R.T @ normal
        offset_c = float((offset - float(normal @ frame.origin)) / frame.H)
        point = np.array([cx, cy, 0.5])
        fallback = point - normal_c * (float(normal_c @ point) - offset_c)
        wall_entries = [e for e in surface_entries
                        if e.get("kind_hint") == "wall"]
        recentered, seen = _recenter(normal_c, offset_c, wall_entries,
                                     bounds, recenter_tol)
        center = recentered if recentered is not None else fallback
        span = _wall_span(normal_c, bounds)
        # A local patch (not the whole wall) keeps orbit radii inside the room;
        # planarity can use a larger region later.  The thin axis must follow
        # the wall normal, otherwise the sample box cuts through the wall.
        width = max(0.3, min(patch, 0.5 * span))
        if abs(float(normal_c[0])) >= abs(float(normal_c[1])):
            extent = [0.05, width, patch]
        else:
            extent = [width, 0.05, patch]
        target = Target(
            id="", kind="surface", name="wall",
            center=[float(v) for v in center],
            extent=[float(v) for v in extent],
            tags=["wall"], seen_in=seen, position_confidence="high",
            plane={"normal": [float(v) for v in normal_c],
                   "offset": offset_c},
        )
        targets.append(target)
        diagnostics.append({
            "group": group,
            "inlier_fraction": float(best["inlier_fraction"]),
            "offset": offset,
            "angle_to_up_deg": 90.0,
            "span": span,
        })

    floor_entries = [e for e in surface_entries
                     if e.get("kind_hint") == "floor"]
    floor_center, floor_seen = _recenter(
        np.array([0.0, 0.0, 1.0]), 0.0, floor_entries, bounds, recenter_tol)
    if floor_center is None:
        floor_center = np.array([cx, cy, 0.0])
    floor_center[2] = 0.0
    floor = Target(
        id="floor", kind="surface", name="floor",
        center=[float(v) for v in floor_center],
        extent=[patch, patch, 0.02],
        tags=["floor"], seen_in=floor_seen, position_confidence="high",
        plane={"normal": [0.0, 0.0, 1.0], "offset": 0.0},
    )
    targets.append(floor)

    if frame_doc.get("ceiling_found") and frame_doc.get("ceiling_t") is not None:
        floor_t = float(frame_doc["floor_t"])
        z = float((float(frame_doc["ceiling_t"]) - floor_t) / frame.H)
        ceil_entries = [e for e in surface_entries
                        if e.get("kind_hint") == "ceiling"]
        ceil_center, ceil_seen = _recenter(
            np.array([0.0, 0.0, 1.0]), z, ceil_entries, bounds, recenter_tol)
        if ceil_center is None:
            ceil_center = np.array([cx, cy, z])
        ceil_center[2] = z
        targets.append(Target(
            id="ceiling", kind="surface", name="ceiling",
            center=[float(v) for v in ceil_center],
            extent=[patch, patch, 0.02],
            tags=["ceiling"], seen_in=ceil_seen, position_confidence="high",
            plane={"normal": [0.0, 0.0, 1.0], "offset": z},
        ))

    walls = [t for t in targets if t.name == "wall"]
    for index, target in enumerate(walls, 1):
        target.id = f"w{index:02d}"

    return targets, {"walls": diagnostics, "bounds": list(bounds),
                     "centroid": [cx, cy]}
