"""Orbit planning and rendering around a target."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

import numpy as np
from PIL import Image

from ..naming import safe_filename_component
from .candidates import (Candidate, elevation_tag, make_candidate,
                         radius_distances, target_ball_radius)
from .occlusion import visibility_ratio
from .reachability import check_reachable, check_reachable_detail


def evaluate_target(target: dict[str, Any], cfg: dict[str, Any],
                    freespace, render_fn: Callable[..., dict[str, np.ndarray]],
                    *, azimuths_deg: list[float],
                    elevations_deg: list[float],
                    radius_factor: float | None = None,
                    label_style: str = "index",
                    attempt_sink: Callable[[dict[str, Any]], None] | None = None,
                    probe_fn: Callable[..., dict[str, Any]] | None = None,
                    ) -> tuple[list[Candidate], list[Candidate],
                               dict[str, int]]:
    """Generate candidates, apply reachability and occlusion checks.

    Optional hooks let callers record every radius attempt (``attempt_sink``)
    and run a cached, support-counting probe (``probe_fn``) without changing
    selection rules.
    """
    planning = cfg["planning"]
    ball_radius = target_ball_radius(target)
    radius_min = float(planning.get("min_distance_h", 0.15))
    radius_0 = float(radius_factor if radius_factor is not None
                     else planning["radius_factor"])
    radius_max = float(planning["radius_factor_range"][1])
    steps = int(planning.get("radius_retry_steps", 5))
    z_range = [float(v) for v in planning["reach_z_range_h"]]
    width, height = (int(v) for v in planning["occlusion_render_resolution"])
    fov = float(cfg["render"]["fov_deg"])
    tol = float(planning["occlusion_depth_tol_h"])
    vis_min = float(planning["occlusion_visibility_min"])
    alpha_threshold = float(cfg["render"].get("alpha_threshold", 0.05))
    distances = radius_distances(radius_0, radius_max, radius_min, ball_radius,
                                 steps)

    accepted: list[Candidate] = []
    entries: list[Candidate] = []
    counts = {"accepted": 0, "unreachable_freespace": 0,
              "unreachable_z": 0, "occluded": 0}

    def attempt_record(candidate: Candidate, azimuth_index: int,
                       azimuth_deg: float, elevation_deg: float,
                       attempt: int, distance: float,
                       effective_factor: float, detail: dict[str, Any]
                       ) -> dict[str, Any]:
        record = {
            "candidate_obj": candidate,
            "label": candidate.label,
            "azimuth_index": int(azimuth_index),
            "azimuth_deg": float(azimuth_deg),
            "elevation_deg": float(elevation_deg),
            "radius_index": int(attempt),
            "distance": float(distance),
            "radius_factor": float(effective_factor),
            "free_ok": bool(detail.get("free_ok")),
            "height_ok": bool(detail.get("height_ok")),
            "reachability_reason": detail.get("reason"),
            "reachability_legacy_reason": detail.get("legacy_reason"),
            "reachable": bool(detail.get("ok")),
            "probe_executed": False,
            "probe_error": False,
            "visibility": None,
            "status": "unchecked",
            "reason": None,
            "selected": False,
        }
        return record

    for azimuth_index, azimuth_deg in enumerate(azimuths_deg):
        for elevation_deg in elevations_deg:
            if label_style == "index":
                label = (f"v{azimuth_index:02d}_"
                         f"e{elevation_tag(elevation_deg)}")
            else:
                label = (f"a{float(azimuth_deg):03.0f}_"
                         f"e{elevation_tag(elevation_deg)}")
            chosen: Candidate | None = None
            chosen_attempt: dict[str, Any] | None = None
            last: Candidate | None = None
            reason: str | None = None
            for attempt, (effective_factor, distance) in enumerate(
                    distances, 1):
                candidate = make_candidate(
                    target, azimuth_index=azimuth_index,
                    azimuth_deg=azimuth_deg, elevation_deg=elevation_deg,
                    radius_factor=effective_factor, distance=distance,
                    label=label)
                candidate.radius_attempts = attempt
                detail = check_reachable_detail(
                    candidate.center, freespace, z_range)
                ok = bool(detail["ok"])
                candidate_reason = detail["legacy_reason"]
                record = attempt_record(
                    candidate, azimuth_index, azimuth_deg, elevation_deg,
                    attempt, distance, effective_factor, detail)
                last = candidate
                if ok:
                    chosen = candidate
                    chosen_attempt = record
                    break
                reason = candidate_reason
                record["status"] = "rejected"
                record["reason"] = detail["reason"]
                if attempt_sink is not None:
                    attempt_sink(record)
            if chosen is None:
                assert last is not None
                last.status = "rejected"
                last.reason = reason
                counts[reason or "unreachable_freespace"] += 1
                entries.append(last)
                continue

            if probe_fn is None:
                visibility = visibility_ratio(
                    np.asarray(chosen.pose, dtype=np.float64), target,
                    render_fn, width, height, fov, tol, alpha_threshold)
                probe_result: dict[str, Any] = {
                    "visibility": float(visibility), "probe_error": False,
                }
                probe_error = False
            else:
                try:
                    probe_result = probe_fn(
                        chosen, target, render_fn,
                        width=width, height=height, fov=fov,
                        depth_tol=tol, alpha_threshold=alpha_threshold)
                    if not isinstance(probe_result, dict):
                        raise TypeError("probe_fn must return a dict")
                except Exception as exc:
                    probe_result = {
                        "visibility": None, "probe_error": True,
                        "error_code": "probe_error",
                        "error_message": f"{type(exc).__name__}: {exc}",
                    }
                visibility = probe_result.get("visibility")
                probe_error = bool(probe_result.get("probe_error")
                                   or visibility is None)

            assert chosen_attempt is not None
            chosen_attempt.update(probe_result)
            chosen_attempt["probe_executed"] = True
            chosen_attempt["probe_error"] = bool(probe_error)
            if probe_error:
                chosen.visibility = None
                chosen.status = "rejected"
                chosen.reason = "probe_error"
                counts["probe_error"] = counts.get("probe_error", 0) + 1
                chosen_attempt["status"] = "rejected"
                chosen_attempt["reason"] = "probe_error"
                chosen_attempt["selected"] = False
            else:
                visibility = float(visibility)
                chosen.visibility = visibility
                if visibility < vis_min:
                    chosen.status = "rejected"
                    chosen.reason = "occluded"
                    counts["occluded"] += 1
                    chosen_attempt["status"] = "rejected"
                    chosen_attempt["reason"] = "occluded"
                    chosen_attempt["selected"] = False
                else:
                    chosen.status = "accepted"
                    counts["accepted"] += 1
                    accepted.append(chosen)
                    chosen_attempt["status"] = "accepted"
                    chosen_attempt["reason"] = None
                    chosen_attempt["selected"] = True
                chosen_attempt["visibility"] = visibility
            if attempt_sink is not None:
                attempt_sink(chosen_attempt)
            entries.append(chosen)

    return accepted, entries, counts


def render_orbit_views(accepted: list[Candidate], target_id: str,
                       cfg: dict[str, Any], renderer,
                       out_dir: str | Path, run_dir: str | Path) -> list[dict]:
    if not accepted:
        return []
    planning = cfg["planning"]
    width = int(planning["orbit_render_width"])
    height = int(planning["orbit_render_height"])
    fov = float(cfg["render"]["fov_deg"])
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_dir = Path(run_dir)
    poses = np.stack([np.asarray(c.pose, dtype=np.float64)
                      for c in accepted])
    rendered = renderer.render(poses, width, height, fov)
    views: list[dict] = []
    for index, candidate in enumerate(accepted):
        name = f"{safe_filename_component(candidate.label)}.png"
        path = out_dir / name
        Image.fromarray((np.clip(rendered["rgb"][index], 0, 1) * 255)
                        .astype(np.uint8)).save(path)
        try:
            rel = str(path.relative_to(run_dir))
        except ValueError:
            rel = str(path)
        views.append({
            "id": f"{target_id}_{candidate.label}",
            "pose": candidate.pose,
            "fov": fov,
            "purpose": "orbit",
            "target_id": target_id,
            "images": {"rgb": rel},
            "width": width,
            "height": height,
            "azimuth_deg": candidate.azimuth_deg,
            "elevation_deg": candidate.elevation_deg,
            "radius_factor": candidate.radius_factor,
            "distance": candidate.distance,
            "visibility": candidate.visibility,
        })
    return views


def write_plan(path: str | Path, scene: str, cfg: dict[str, Any],
               targets_plan: dict[str, Any]) -> None:
    doc = {
        "scene": scene,
        "settings": {
            "orbit_n_azimuth": cfg["planning"]["orbit_n_azimuth"],
            "orbit_elevations_deg": cfg["planning"]["orbit_elevations_deg"],
            "radius_factor": cfg["planning"]["radius_factor"],
            "radius_factor_range": cfg["planning"]["radius_factor_range"],
            "min_distance_h": cfg["planning"].get("min_distance_h", 0.15),
            "reach_z_range_h": cfg["planning"]["reach_z_range_h"],
            "occlusion_visibility_min":
                cfg["planning"]["occlusion_visibility_min"],
            "occlusion_depth_tol_h":
                cfg["planning"]["occlusion_depth_tol_h"],
            "occlusion_render_resolution":
                cfg["planning"]["occlusion_render_resolution"],
        },
        "targets": targets_plan,
    }
    Path(path).write_text(json.dumps(doc, ensure_ascii=False, indent=2),
                          encoding="utf-8")
