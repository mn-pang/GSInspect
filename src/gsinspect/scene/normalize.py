"""Scene normalization: up direction, floor, height H, canonical frame.

All randomness is driven by a fixed seed from the configuration.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .frame import Frame
from .ply import GaussianCloud

log = logging.getLogger(__name__)


@dataclass
class Plane:
    normal: np.ndarray          # unit normal, sign arbitrary
    offset: float               # n . p
    inliers: int
    inlier_mask: np.ndarray
    up_normal: np.ndarray | None = None
    majority_frac: float = 0.0
    above_frac: float = 0.0
    below_frac: float = 0.0
    group: int = -1
    group_inliers: int = 0
    sample_size: int = 0

    def as_dict(self) -> dict[str, Any]:
        return {
            "normal": self.normal.tolist(),
            "up_normal": None if self.up_normal is None else self.up_normal.tolist(),
            "offset": float(self.offset),
            "inliers": int(self.inliers),
            "inlier_fraction": (float(self.inliers) / self.sample_size
                                if self.sample_size else 0.0),
            "majority_frac": float(self.majority_frac),
            "above_frac": float(self.above_frac),
            "below_frac": float(self.below_frac),
            "group": int(self.group),
            "group_inliers": int(self.group_inliers),
        }


@dataclass
class Normalization:
    frame: Frame | None
    decision: str                      # auto | manual | manual_pending
    up_source: str | None
    up: np.ndarray | None
    candidates: list[Plane]
    floor_t: float | None = None
    ceiling_found: bool = False
    ceiling_t: float | None = None
    floor_points: np.ndarray | None = None
    sample_points: np.ndarray | None = None
    diagnostics: dict[str, Any] = field(default_factory=dict)


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n < 1e-12:
        raise ValueError("zero-length vector")
    return np.asarray(v, dtype=np.float64) / n


def _fit_single_plane(points: np.ndarray, rng: np.random.Generator,
                      threshold: float, iters: int) -> tuple[np.ndarray, float, np.ndarray] | None:
    """RANSAC plane, then a PCA refinement on the inliers."""
    m = points.shape[0]
    if m < 10:
        return None
    best_count = -1
    best_normal = None
    best_offset = 0.0
    chunk = max(1, min(iters, 256))
    done = 0
    while done < iters:
        k = min(chunk, iters - done)
        idx = rng.integers(0, m, size=(k, 3))
        p = points[idx]
        normals = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
        norms = np.linalg.norm(normals, axis=1)
        valid = norms > 1e-12
        if not valid.any():
            done += k
            continue
        normals = normals[valid] / norms[valid, None]
        offsets = np.einsum("ij,ij->i", normals, p[valid, 0])
        dist = np.abs(points @ normals.T - offsets[None, :])
        counts = (dist < threshold).sum(axis=0)
        j = int(np.argmax(counts))
        if counts[j] > best_count:
            best_count = int(counts[j])
            best_normal = normals[j].astype(np.float64)
            best_offset = float(offsets[j])
        done += k
    if best_normal is None or best_count < 3:
        return None

    normal = best_normal
    offset = best_offset
    for _ in range(2):
        mask = np.abs(points @ normal - offset) < threshold
        if mask.sum() < 3:
            break
        pts = points[mask].astype(np.float64)
        centroid = pts.mean(axis=0)
        cov = (pts - centroid).T @ (pts - centroid) / len(pts)
        _, vecs = np.linalg.eigh(cov)
        normal = vecs[:, 0]
        normal = _unit(normal)
        offset = float(normal @ centroid)
    mask = np.abs(points @ normal - offset) < threshold
    return normal, offset, mask


def _fit_planes(points: np.ndarray, rng: np.random.Generator,
                cfg: dict[str, Any]) -> list[Plane]:
    threshold = float(cfg["distance_threshold"])
    iters = int(cfg["ransac_iters"])
    n_planes = int(cfg["num_planes"])
    min_frac = float(cfg["min_inlier_fraction"])
    remaining = np.arange(points.shape[0])
    planes: list[Plane] = []
    for _ in range(n_planes):
        if remaining.size < 100:
            break
        pts = points[remaining]
        fit = _fit_single_plane(pts, rng, threshold, iters)
        if fit is None:
            break
        normal, offset, mask = fit
        count = int(mask.sum())
        if count < max(3, int(min_frac * points.shape[0])):
            break
        global_mask = np.zeros(points.shape[0], dtype=bool)
        global_mask[remaining[mask]] = True
        planes.append(Plane(normal=normal, offset=offset, inliers=count,
                            inlier_mask=global_mask, sample_size=points.shape[0]))
        remaining = remaining[~mask]
    return planes


def _orient_and_group(planes: list[Plane], points: np.ndarray,
                      cfg: dict[str, Any], span: float) -> None:
    """Orient normals toward the majority side and merge near-parallel planes."""
    for p in planes:
        d = points @ p.normal - p.offset
        outside = ~p.inlier_mask
        above = int(np.sum((d > 0) & outside))
        below = int(np.sum((d < 0) & outside))
        total = above + below
        p.above_frac = above / total if total else 0.0
        p.below_frac = below / total if total else 0.0
        p.majority_frac = max(p.above_frac, p.below_frac)
        p.up_normal = p.normal if above >= below else -p.normal

    merge_angle = np.cos(np.radians(float(cfg["merge_angle_deg"])))
    merge_offset = float(cfg["merge_offset_frac"]) * span
    groups: list[dict[str, Any]] = []
    for p in sorted(planes, key=lambda z: z.inliers, reverse=True):
        placed = False
        for gi, g in enumerate(groups):
            rep = g["rep"]
            dot = float(np.dot(p.normal, rep.normal))
            if abs(dot) >= merge_angle:
                off_p = p.offset if dot >= 0 else -p.offset
                off_rep = rep.offset
                if abs(off_p - off_rep) <= merge_offset:
                    g["inliers"] += p.inliers
                    p.group = gi
                    placed = True
                    break
        if not placed:
            p.group = len(groups)
            groups.append({"rep": p, "inliers": p.inliers})
    for gi, g in enumerate(groups):
        g["rep"].group = gi
        for p in planes:
            if p.group == gi:
                p.group_inliers = int(g["inliers"])
    return groups


def _auto_select(planes: list[Plane], groups: list[dict[str, Any]],
                 cfg: dict[str, Any], n_points: int,
                 points: np.ndarray) -> tuple[Plane | None, dict[str, Any]]:
    side_min = float(cfg["side_fraction_min"])
    perp_min = int(cfg["perpendicular_min"])
    perp_cos = np.cos(np.radians(float(cfg["perpendicular_angle_deg"])))
    large_frac = float(cfg["large_plane_frac"])
    dominance = float(cfg["dominance_ratio"])
    offset_max = float(cfg["floor_offset_max_frac"])

    eligible = [p for p in planes if p.majority_frac >= side_min]
    diag: dict[str, Any] = {"eligible": []}
    if not eligible:
        diag["reason"] = "no plane has >= side_fraction_min of non-inlier points on one side"
        return None, diag

    # Choose the largest eligible plane that is also near the low end along
    # its own up-normal (the ground assumption).
    best = None
    best_score = -1.0
    for p in eligible:
        up = p.up_normal
        t = points @ up
        t_min = float(np.percentile(t, 0.5))
        t_max = float(np.percentile(t, 99.5))
        off = p.offset if float(np.dot(p.normal, up)) >= 0 else -p.offset
        low_ok = (off - t_min) <= offset_max * max(t_max - t_min, 1e-12)
        perp = 0
        for g in groups:
            rep = g["rep"]
            if rep.group == p.group:
                continue
            if g["inliers"] < large_frac * n_points:
                continue
            if abs(float(np.dot(rep.up_normal if rep.up_normal is not None else rep.normal,
                                p.up_normal))) <= perp_cos:
                perp += 1
        others = [q.group_inliers for q in eligible if q.group != p.group]
        second = max(others) if others else 0
        dom_ok = p.group_inliers >= dominance * second if second > 0 else True
        ok = perp >= perp_min and dom_ok and low_ok
        diag["eligible"].append({
            "normal": p.normal.tolist(),
            "up_normal": p.up_normal.tolist(),
            "majority_frac": p.majority_frac,
            "inliers": p.inliers,
            "group_inliers": p.group_inliers,
            "low_end_ok": bool(low_ok),
            "perpendicular_large_planes": perp,
            "second_group_inliers": second,
            "dominance_ok": bool(dom_ok),
            "ok": bool(ok),
        })
        score = p.group_inliers if ok else -1.0
        if score > best_score:
            best_score = score
            best = p
    if best is None:
        diag["reason"] = "largest side-dominant plane lacks perpendicular planes, dominance, or is not low"
        return None, diag
    diag["selected"] = best.as_dict()
    return best, diag


def _robust_span(points: np.ndarray) -> float:
    lo = np.percentile(points, 2, axis=0)
    hi = np.percentile(points, 98, axis=0)
    return float(np.mean(hi - lo))


def _detect_floor(t: np.ndarray, cfg: dict[str, Any]) -> float:
    t_min, t_max = float(np.percentile(t, 0.5)), float(np.percentile(t, 99.5))
    span = t_max - t_min
    if span <= 0:
        raise RuntimeError("degenerate scene: zero extent along up direction")
    bin_w = max(span * float(cfg["floor_bin_frac"]), 1e-9)
    nbins = max(1, int(np.ceil(span / bin_w)))
    hist, edges = np.histogram(t, bins=nbins, range=(t_min, t_max))
    low_n = max(1, int(len(hist) * float(cfg["floor_low_frac"])))
    low = hist[:low_n]
    if low.max() == 0:
        raise RuntimeError("cannot find a floor peak (empty low region)")
    peak_i = int(np.argmax(low))
    peak = int(low[peak_i])
    median = float(np.median(low)) if low.size else 0.0
    if peak < float(cfg["floor_peak_ratio"]) * max(median, 1.0):
        raise RuntimeError(
            f"cannot find a floor peak: peak={peak}, median_low={median:.1f}"
        )
    sel = t[(t >= edges[peak_i]) & (t <= edges[peak_i + 1])]
    if sel.size == 0:
        raise RuntimeError("floor bin is empty")
    return float(np.median(sel))


def _build_frame(points: np.ndarray, planes: list[Plane], up: np.ndarray,
                 cfg: dict[str, Any], threshold: float) -> tuple[Frame, float, bool, float | None, np.ndarray]:
    up = _unit(up)
    t = points @ up
    t_min, t_max = float(np.percentile(t, 0.5)), float(np.percentile(t, 99.5))
    floor_t = _detect_floor(t, cfg)

    ceiling_cos = np.cos(np.radians(float(cfg["ceiling_angle_deg"])))
    t_top = float(np.percentile(t, 98))
    ceiling_t = None
    ceiling_plane = None
    min_ceiling = float(cfg["ceiling_min_height_frac"]) * (t_top - floor_t)
    for p in planes:
        n = p.normal if np.dot(p.normal, up) >= 0 else -p.normal
        off = p.offset if np.dot(p.normal, up) >= 0 else -p.offset
        # "high end" means close to the top of the projected distribution, not
        # merely above the middle: furniture tops must not be mistaken for a
        # ceiling when the scene has none.
        if abs(float(np.dot(n, up))) >= ceiling_cos and off >= floor_t + min_ceiling:
            if ceiling_plane is None or p.inliers > ceiling_plane[0]:
                ceiling_plane = (p.inliers, p, float(off))
    if ceiling_plane is not None:
        _, p, off = ceiling_plane
        n = p.normal if np.dot(p.normal, up) >= 0 else -p.normal
        # refine using the inliers' median projection
        pts = points[p.inlier_mask]
        if pts.size:
            off = float(np.median(pts @ up))
        ceiling_t = off
        H = ceiling_t - floor_t
        if H <= 0:
            ceiling_t = None
            H = float(t_top - floor_t)
    else:
        H = float(t_top - floor_t)
    if not np.isfinite(H) or H <= 0:
        raise RuntimeError(f"invalid H={H}")

    # x axis: largest wall-like plane, projected to the horizontal plane.
    walls = []
    for p in planes:
        if abs(float(np.dot(p.normal, up))) < np.cos(np.radians(float(cfg["wall_angle_deg"]))):
            walls.append(p)
    ref_axes = [np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]),
                np.array([0.0, 0.0, 1.0])]
    if walls:
        wall = max(walls, key=lambda p: p.inliers)
        n = wall.normal
        x_h = n - float(np.dot(n, up)) * up
        x_h = _unit(x_h)
    else:
        x_h = None
        for ref in ref_axes:
            v = ref - float(np.dot(ref, up)) * up
            if np.linalg.norm(v) > 1e-6:
                x_h = _unit(v)
                break
        if x_h is None:
            raise RuntimeError("cannot construct a horizontal x axis")
    # Deterministic sign: prefer positive dot with the reconstruction x axis,
    # then y, then z.
    for ref in ref_axes:
        d = float(np.dot(x_h, ref))
        if abs(d) > 1e-8:
            if d < 0:
                x_h = -x_h
            break
    z = up
    y = np.cross(z, x_h)
    x = np.cross(y, z)
    x = _unit(x)
    y = _unit(y)
    R = np.stack([x, y, z], axis=1)
    if np.linalg.det(R) < 0:
        x = -x
        R = np.stack([x, y, z], axis=1)

    # Origin: floor-inlier centroid projected onto the floor plane.
    floor_pts = points[np.abs(t - floor_t) <= threshold]
    if floor_pts.shape[0] < 10:
        floor_mask = np.zeros(len(points), dtype=bool)
        for p in planes:
            n = p.normal if np.dot(p.normal, up) >= 0 else -p.normal
            off = p.offset if np.dot(p.normal, up) >= 0 else -p.offset
            if abs(float(np.dot(n, up))) >= ceiling_cos and abs(off - floor_t) <= threshold:
                floor_mask |= p.inlier_mask
        floor_pts = points[floor_mask]
    if floor_pts.shape[0] == 0:
        raise RuntimeError("cannot find floor inlier points")
    centroid = floor_pts.mean(axis=0)
    origin = centroid - (float(np.dot(centroid, up)) - floor_t) * up
    frame = Frame(R=R, origin=origin, H=H, up=up, floor_t=floor_t)
    return frame, floor_t, ceiling_t is not None, ceiling_t, floor_pts


def _top_candidates(planes: list[Plane], k: int, min_angle_deg: float) -> list[Plane]:
    selected: list[Plane] = []
    for p in sorted(planes, key=lambda z: z.inliers, reverse=True):
        if all(abs(float(np.dot(p.normal, q.normal))) <= np.cos(np.radians(min_angle_deg))
               for q in selected):
            selected.append(p)
        if len(selected) >= k:
            break
    return selected


def write_strip(renderer, median_center: np.ndarray, planes: list[Plane],
                cfg: dict[str, Any], path: str | Path) -> None:
    """Render the 6-row candidate-up contact sheet used for manual confirmation."""
    from PIL import Image, ImageDraw

    from ..render.camera import camera_pose_from_yaw_pitch

    res = cfg["strip"]["resolution"]
    width, height = int(res[0]), int(res[1])
    rows = []
    candidates = _top_candidates(planes, int(cfg["strip"]["num_candidates"]),
                                 float(cfg["strip"]["min_angle_deg"]))
    for ci, p in enumerate(candidates):
        for sign in (1.0, -1.0):
            up = _unit(sign * p.normal)
            x_ref = np.array([1.0, 0.0, 0.0]) - float(np.dot([1.0, 0.0, 0.0], up)) * up
            if np.linalg.norm(x_ref) < 1e-6:
                x_ref = np.array([0.0, 1.0, 0.0]) - float(np.dot([0.0, 1.0, 0.0], up)) * up
            x = _unit(x_ref)
            # deterministic sign
            if float(np.dot(x, [1.0, 0.0, 0.0])) < -1e-8:
                x = -x
            y = np.cross(up, x)
            R = np.stack([x, y, up], axis=1)
            temp_frame = Frame(R=R, origin=np.asarray(median_center, dtype=np.float64),
                               H=1.0, up=up)
            poses = [camera_pose_from_yaw_pitch(np.zeros(3), yaw, 0.0)
                     for yaw in (0.0, 90.0, 180.0, 270.0)]
            out = renderer.render(np.stack(poses), width, height,
                                  float(cfg["rendering_fov_deg"]), frame_override=temp_frame)
            imgs = [Image.fromarray((rgb * 255).astype(np.uint8)) for rgb in out["rgb"]]
            row = Image.new("RGB", (width * 4, height))
            for i, im in enumerate(imgs):
                row.paste(im, (i * width, 0))
            draw = ImageDraw.Draw(row)
            label = f"cand {ci} {'+' if sign > 0 else '-'} up=[{up[0]:.2f},{up[1]:.2f},{up[2]:.2f}]"
            draw.rectangle([2, 2, 8 * len(label) + 8, 18], fill=(0, 0, 0))
            draw.text((5, 4), label, fill=(255, 255, 0))
            rows.append(row)
    if not rows:
        raise RuntimeError("no plane candidates for strip.png")
    sheet = Image.new("RGB", (width * 4, height * len(rows)), (0, 0, 0))
    for i, row in enumerate(rows):
        sheet.paste(row, (0, i * height))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path)


def normalize_scene(cloud: GaussianCloud, cfg: dict[str, Any],
                    renderer=None, strip_path: str | Path | None = None) -> Normalization:
    """Estimate up, floor, H and the canonical frame.

    ``cfg`` is the ``normalize`` section of the merged config plus keys
    ``seed``, ``rendering_fov_deg`` and ``strip``.
    """
    rng = np.random.default_rng(int(cfg["seed"]))
    op = cloud.opacities
    idx = np.flatnonzero(op >= float(cfg["opacity_threshold"]))
    if idx.size == 0:
        raise RuntimeError("no gaussians above the opacity threshold")
    max_sample = int(cfg["sample_max"])
    if idx.size > max_sample:
        idx = rng.choice(idx, size=max_sample, replace=False)
        idx.sort()
    points = cloud.means[idx].astype(np.float32)
    log.info("normalization sample: %d gaussians", len(points))

    span = _robust_span(points)
    threshold = max(1e-6, float(cfg["distance_threshold_frac"]) * span)
    cfg = dict(cfg)
    cfg["distance_threshold"] = threshold
    planes = _fit_planes(points, rng, cfg)
    log.info("fitted %d planes (threshold %.5f)", len(planes), threshold)
    if not planes:
        raise RuntimeError("no planes found")
    groups = _orient_and_group(planes, points, cfg, span)

    manual_up = cfg.get("manual_up")
    decision = "manual" if manual_up is not None else "auto"
    selected = None
    diag: dict[str, Any] = {}
    if manual_up is not None:
        up = _unit(np.asarray(manual_up, dtype=np.float64))
        up_source = "manual"
    else:
        selected, diag = _auto_select(planes, groups, cfg, len(points), points)
        if selected is None:
            decision = "manual_pending"
            up = None
            up_source = None
        else:
            up = _unit(selected.up_normal)
            up_source = "auto"

    median_center = np.median(cloud.means[idx], axis=0)
    if renderer is not None and strip_path is not None:
        write_strip(renderer, median_center, planes, cfg, strip_path)

    if decision == "manual_pending":
        return Normalization(
            frame=None, decision=decision, up_source=up_source, up=None,
            candidates=planes, sample_points=points,
            diagnostics={"auto": diag, "span": span, "threshold": threshold},
        )

    frame, floor_t, ceiling_found, ceiling_t, floor_pts = _build_frame(
        points, planes, up, cfg, threshold
    )
    log.info("up=%s source=%s floor_t=%.4f H=%.4f ceiling=%s",
             np.round(up, 4).tolist(), up_source, floor_t, frame.H, ceiling_found)
    return Normalization(
        frame=frame, decision=decision, up_source=up_source, up=up,
        candidates=planes, floor_t=floor_t, ceiling_found=ceiling_found,
        ceiling_t=ceiling_t, floor_points=floor_pts, sample_points=points,
        diagnostics={"auto": diag, "span": span, "threshold": threshold,
                     "manual": manual_up is not None},
    )
