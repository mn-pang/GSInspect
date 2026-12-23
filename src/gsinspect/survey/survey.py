"""Survey stage: render survey views from selected stations."""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from ..naming import safe_filename_component
from ..render.camera import camera_pose_from_yaw_pitch
from ..render.renderer import Renderer
from ..scene.frame import Frame
from ..scene.freespace import FreeSpace, draw_overview
from ..scene.occupancy import Occupancy
from .contact_sheet import make_contact_sheet
from .stations import StationCandidate, station_candidates

log = logging.getLogger(__name__)


def _view_poses(center: np.ndarray, survey_cfg: dict[str, Any],
                down_pitch: float) -> tuple[list[np.ndarray], list[float], list[float]]:
    poses: list[np.ndarray] = []
    yaws: list[float] = []
    pitches: list[float] = []
    n_horizontal = 360 // int(survey_cfg["yaw_step_deg"])
    for i in range(n_horizontal):
        yaw = i * float(survey_cfg["yaw_step_deg"])
        poses.append(camera_pose_from_yaw_pitch(center, yaw, 0.0))
        yaws.append(yaw)
        pitches.append(0.0)
    for yaw in survey_cfg["down_yaws"]:
        poses.append(camera_pose_from_yaw_pitch(center, float(yaw), down_pitch))
        yaws.append(float(yaw))
        pitches.append(down_pitch)
    return poses, yaws, pitches


def _station_metrics(rgb: np.ndarray, depth: np.ndarray, alpha: np.ndarray,
                     alpha_threshold: float) -> tuple[list[dict[str, Any]], float, float]:
    n = rgb.shape[0]
    records = []
    transparent = []
    depths = []
    for i in range(n):
        trans = float((alpha[i] < alpha_threshold).mean())
        d = depth[i][np.isfinite(depth[i])]
        med = float(np.median(d)) if d.size else 0.0
        records.append({"transparent_fraction": trans, "median_depth_h": med})
        transparent.append(trans)
        depths.append(d)
    # The validity rule is defined on the eight horizontal views combined.
    n_h = min(8, len(transparent))
    horiz_alpha = alpha[:n_h]
    combined_transparent = float((horiz_alpha < alpha_threshold).mean())
    hd = np.concatenate(depths[:n_h]) if n_h else np.array([])
    combined_median = float(np.median(hd)) if hd.size else 0.0
    return records, combined_transparent, combined_median


def run_survey(cloud, frame: Frame, renderer: Renderer, occ: Occupancy,
               freespace: FreeSpace, cfg: dict[str, Any], run_dir: str | Path,
               scene: str) -> dict[str, Any]:
    run_dir = Path(run_dir)
    survey_cfg = cfg["survey"]
    render_cfg = cfg["render"]
    width, height = (int(v) for v in render_cfg["resolution"])
    fov = float(render_cfg["fov_deg"])
    alpha_threshold = float(render_cfg["alpha_threshold"])
    down_pitch = float(survey_cfg["down_pitch_deg"])
    # Canonical lengths are already in units of H, so 0.55 means 0.55 H.
    cam_h = float(survey_cfg["camera_height_h"])

    candidates, n_target = station_candidates(freespace, survey_cfg)
    log.info("station candidates=%d, target=%d", len(candidates), n_target)
    max_attempts = min(len(candidates),
                       n_target + int(survey_cfg["max_invalid_attempts"]))
    accepted: list[dict[str, Any]] = []
    invalid_attempts: list[dict[str, Any]] = []
    views: list[dict[str, Any]] = []
    attempt = 0

    views_root = run_dir / "01_survey"
    views_root.mkdir(parents=True, exist_ok=True)
    (views_root / "views").mkdir(exist_ok=True)
    (views_root / "contact_sheets").mkdir(exist_ok=True)
    for cand in candidates:
        if len(accepted) >= n_target or attempt >= max_attempts:
            break
        attempt += 1
        center = np.array([cand.xy[0], cand.xy[1], cam_h], dtype=np.float64)
        poses, yaws, pitches = _view_poses(center, survey_cfg, down_pitch)
        out = renderer.render(np.stack(poses), width, height, fov)
        metrics, trans, med = _station_metrics(out["rgb"], out["depth"],
                                               out["alpha"], alpha_threshold)
        valid = (trans <= float(survey_cfg["invalid_transparent_frac"])
                 and med >= float(survey_cfg["invalid_median_depth_h"]))
        if not valid:
            reason = []
            if trans > float(survey_cfg["invalid_transparent_frac"]):
                reason.append("transparent")
            if med < float(survey_cfg["invalid_median_depth_h"]):
                reason.append("too_close")
            invalid_attempts.append({
                "attempt": attempt, "order": cand.order,
                "position": [float(cand.xy[0]), float(cand.xy[1]), float(cam_h)],
                "transparent_fraction": trans, "median_depth_h": med,
                "valid": False, "reason": "+".join(reason), "views": metrics,
            })
            log.info("station attempt %d invalid (%s, transparent=%.3f, median=%.3f H)",
                     attempt, "+".join(reason), trans, med)
            continue

        sid = f"s{len(accepted) + 1:02d}"
        station_dir = views_root / "views" / sid
        station_dir.mkdir(parents=True, exist_ok=True)
        station_rec = {
            "id": sid, "position": [float(v) for v in center],
            "valid": True, "refill": bool(cand.order >= n_target),
            "order": int(cand.order), "distance_to_previous": float(cand.distance),
            "transparent_fraction": trans, "median_depth_h": med,
            "views": [],
        }
        for i, (pose, yaw, pitch) in enumerate(zip(poses, yaws, pitches)):
            vid = f"{sid}_v{i:02d}"
            rel = Path("01_survey") / "views" / sid
            rgb_path = station_dir / f"v{i:02d}_rgb.png"
            depth_path = station_dir / f"v{i:02d}_depth.npz"
            alpha_path = station_dir / f"v{i:02d}_alpha.png"
            Image.fromarray((np.clip(out["rgb"][i], 0, 1) * 255).astype(np.uint8)).save(rgb_path)
            np.savez_compressed(depth_path, depth=out["depth"][i].astype(np.float32))
            Image.fromarray((np.clip(out["alpha"][i], 0, 1) * 255).astype(np.uint8)).save(alpha_path)
            rec = {
                "id": vid,
                "station": sid,
                "yaw": float(yaw),
                "pitch": float(pitch),
                "pose": pose.tolist(),
                "fov": fov,
                "purpose": "survey",
                "target_id": None,
                "images": {
                    "rgb": str(rel / f"v{i:02d}_rgb.png"),
                    "depth": str(rel / f"v{i:02d}_depth.npz"),
                    "alpha": str(rel / f"v{i:02d}_alpha.png"),
                },
                "width": width, "height": height,
                **metrics[i],
            }
            views.append(rec)
            station_rec["views"].append({"id": vid, **metrics[i]})
        make_contact_sheet(list(out["rgb"]),
                           [{"id": f"{sid}_v{i:02d}", "yaw": yaws[i], "pitch": pitches[i]}
                            for i in range(len(poses))],
                           views_root / "contact_sheets"
        / f"{safe_filename_component(sid)}.png",
                           survey_cfg["contact_sheet"])
        accepted.append(station_rec)
        log.info("station %s accepted at order %d (transparent=%.3f, median=%.3f H)",
                 sid, cand.order, trans, med)

    area = float(freespace.free.sum() * freespace.voxel_size ** 2)
    stations_doc = {
        "scene": scene,
        "free_area_h2": area,
        "n_target": n_target,
        "camera_height_h": float(survey_cfg["camera_height_h"]),
        "invalid_thresholds": {
            "transparent_fraction": float(survey_cfg["invalid_transparent_frac"]),
            "median_depth_h": float(survey_cfg["invalid_median_depth_h"]),
        },
        "stations": accepted,
        "invalid_attempts": invalid_attempts,
    }
    (views_root / "stations.json").write_text(
        json.dumps(stations_doc, indent=2, ensure_ascii=False), encoding="utf-8")
    (views_root / "views.json").write_text(
        json.dumps(views, indent=2, ensure_ascii=False), encoding="utf-8")
    draw_overview(run_dir / "00_normalize" / "overview.png", occ, freespace,
                  stations=accepted, scene=scene)
    log.info("survey done: %d stations accepted, %d invalid attempts, %d views",
             len(accepted), len(invalid_attempts), len(views))
    return stations_doc
