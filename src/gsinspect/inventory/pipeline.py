"""Stage 2 pipeline: per-station VLM inventory to 3D target list."""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np

from ..naming import safe_filename_component
from ..config import dump_config
from ..scene.frame import Frame
from ..scene.freespace import FreeSpace
from ..scene.occupancy import Occupancy
from ..scene.ply import read_ply
from ..state import Target, write_inventory
from ..vlm import DeepSeekVLM
from .lift import lift_entries
from .merge import merge_entries
from .overlay import draw_annotated_overview, draw_bbox_overlays
from .parse import _empty_stats, validate_entries
from .prompt import station_messages
from .risk import compute_risks, risk_table
from .surfaces import build_surface_targets

log = logging.getLogger(__name__)


def _add_usage(dst: dict[str, Any], src: dict[str, Any]) -> None:
    for key, value in (src or {}).items():
        if value is None:
            continue
        if isinstance(value, dict):
            dst.setdefault(key, {})
            if isinstance(dst[key], dict):
                _add_usage(dst[key], value)
        elif isinstance(value, (int, float)) and not isinstance(value, bool):
            dst[key] = dst.get(key, 0) + value


def _load_survey(run_dir: Path):
    views = json.loads((run_dir / "01_survey" / "views.json").read_text(
        encoding="utf-8"))
    stations_doc = json.loads((run_dir / "01_survey" / "stations.json").read_text(
        encoding="utf-8"))
    return views, stations_doc


def _load_occupancy(run_dir: Path):
    data = np.load(run_dir / "00_normalize" / "occupancy.npz")
    occ = Occupancy(occupied=data["occupied"], opacity_sum=data["opacity_sum"],
                    origin=data["origin"],
                    voxel_size=float(data["voxel_size"]))
    free = FreeSpace(free=data["free"], outline=data["outline"],
                     obstacles=data["obstacles"],
                     discarded_cells=int(data["discarded_cells"]),
                     origin=data["origin"],
                     voxel_size=float(data["voxel_size"]))
    return occ, free


def _choose_overlay_stations(stations: list[dict[str, Any]]) -> list[str]:
    if not stations:
        return []
    first = stations[0]["id"]
    rest = [s for s in stations if s["id"] != first]
    if not rest:
        return [first]
    second = min(rest, key=lambda s: float(s.get("median_depth_h", 1e9)))
    return [first, second["id"]]


def run_inventory(run_dir: str | Path, cfg: dict[str, Any], *,
                  no_cache: bool = False,
                  station_filter: list[str] | None = None,
                  output_dir: str | Path | None = None,
                  vlm: Any = None) -> dict[str, Any]:
    run_dir = Path(run_dir)
    scene = str(cfg["scene"])
    out_dir = (Path(output_dir) if output_dir is not None
               else run_dir / "02_inventory")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "raw").mkdir(exist_ok=True)
    dump_config(cfg, out_dir / "config_snapshot.yaml")

    views, stations_doc = _load_survey(run_dir)
    stations = stations_doc["stations"]
    all_ids = [s["id"] for s in stations]
    if station_filter:
        missing = [s for s in station_filter if s not in all_ids]
        if missing:
            raise ValueError(f"stations not in survey: {missing}")
        selected = [s for s in all_ids if s in station_filter]
    else:
        selected = list(all_ids)

    views_by_station: dict[str, list[dict[str, Any]]] = {}
    for view in views:
        views_by_station.setdefault(view["station"], []).append(view)
    for station_views in views_by_station.values():
        station_views.sort(key=lambda v: v["id"])
    views_by_id = {v["id"]: v for v in views}

    if vlm is None:
        vlm = DeepSeekVLM(cfg["vlm"], call_log_dir=out_dir / "vlm_calls",
                          use_cache=not no_cache)
    all_entries = []
    parse_total = _empty_stats()
    usage_total: dict[str, Any] = {}
    per_station: dict[str, Any] = {}
    vlm_requests = 0
    cached_calls = 0
    started = time.time()

    for sid in selected:
        station_views = views_by_station[sid]
        t0 = time.time()
        log.info("inventory station %s (%d views)", sid, len(station_views))
        response = vlm.chat(station_messages(station_views, run_dir),
                            schema={"type": "object"},
                            meta=f"inventory/{scene}/{sid}")
        (out_dir / "raw"
         / f"{safe_filename_component(sid)}.json").write_text(json.dumps({
            "station": sid,
            "model": response.model,
            "text": response.text,
            "data": response.data,
            "usage": response.usage,
            "latency_s": response.latency_s,
            "cached": response.cached,
            "n_requests": response.n_requests,
        }, ensure_ascii=False, indent=2), encoding="utf-8")

        entries, stats = validate_entries(
            response.data, {v["id"]: v for v in station_views},
            cfg["inventory"])
        all_entries.extend(entries)
        for key in parse_total:
            parse_total[key] += stats.get(key, 0)
        _add_usage(usage_total, response.usage)
        vlm_requests += response.n_requests
        if response.cached:
            cached_calls += 1
        reported_views = {e.view_id for e in entries}
        surfaces_reported = [e.name for e in entries
                             if e.kind_hint in ("wall", "floor", "ceiling")]
        per_station[sid] = {
            "views": len(station_views),
            "views_with_entries": len(reported_views),
            "entries": len(entries),
            "parse": stats,
            "surfaces_reported": sorted(set(surfaces_reported)),
            "vlm": {
                "latency_s": response.latency_s,
                "cached": response.cached,
                "n_requests": response.n_requests,
                "usage": response.usage,
            },
        }
        log.info("station %s: %d entries in %.1fs (cached=%s)",
                 sid, len(entries), time.time() - t0, response.cached)

    lifted, lift_stats = lift_entries(all_entries, views_by_id, run_dir,
                                      cfg["inventory"])
    (out_dir / "entries.json").write_text(
        json.dumps(lifted, ensure_ascii=False, indent=2), encoding="utf-8")

    vlm_surface_entries = [e for e in lifted
                           if e["kind_hint"] in ("wall", "floor", "ceiling")]
    region_entries = [e for e in lifted if e["kind_hint"] == "region"]
    object_entries = [e for e in lifted if e["kind_hint"] == "object"]

    object_targets = merge_entries(object_entries, cfg["inventory"], "o")
    region_targets = merge_entries(region_entries, cfg["inventory"], "r")
    for target in region_targets:
        target.kind = "region"

    frame_doc = json.loads((run_dir / "00_normalize" / "frame.json").read_text(
        encoding="utf-8"))
    if frame_doc.get("frame") is None:
        raise RuntimeError("run has no canonical frame; normalize first")
    occ, free = _load_occupancy(run_dir)
    surface_targets, surface_diag = build_surface_targets(
        frame_doc, free, cfg, surface_entries=vlm_surface_entries)

    targets: list[Target] = surface_targets + object_targets + region_targets
    cloud = read_ply(cfg["ply"])
    frame = Frame.from_dict(frame_doc["frame"])
    compute_risks(targets, cloud, frame, cfg)

    selected_view_ids = {v["id"] for sid in selected
                         for v in views_by_station[sid]}
    with_entries = {e["view_id"] for e in lifted} & selected_view_ids
    per_station_text = []
    for sid in selected:
        station_views = views_by_station[sid]
        reported = {e["view_id"] for e in lifted if e["view_id"] in
                    {v["id"] for v in station_views}}
        per_station_text.append(f"{sid} {len(reported)}/{len(station_views)}")
    coverage_text = (f"view coverage {len(with_entries)}/{len(selected_view_ids)}"
                     f" ({', '.join(per_station_text)}); "
                     f"objects {len(object_targets)}, regions {len(region_targets)}, "
                     f"surfaces {len(surface_targets)}")

    counts = {
        "stations": len(selected),
        "views": len(selected_view_ids),
        "entries_reported": parse_total["reported"],
        "entries_valid": len(lifted),
        "objects_before_merge": len(object_entries),
        "objects": len(object_targets),
        "regions_before_merge": len(region_entries),
        "regions": len(region_targets),
        "surfaces": len(surface_targets),
        "unlifted": lift_stats["unlifted"],
        "low_confidence": lift_stats["low_confidence"],
        "vlm_surface_entries": len(vlm_surface_entries),
    }
    stats = {
        "parse": parse_total,
        "lift": lift_stats,
        "vlm": {
            "requests": vlm_requests,
            "cached_station_calls": cached_calls,
            "usage": usage_total,
        },
        "stations": per_station,
        "merge": {
            "objects_before": len(object_entries),
            "objects_after": len(object_targets),
            "regions_before": len(region_entries),
            "regions_after": len(region_targets),
        },
        "coverage": {
            "views_with_entries": len(with_entries),
            "views_total": len(selected_view_ids),
            "per_station": per_station_text,
        },
        "surfaces": {
            "plane_diagnostics": surface_diag,
            "vlm_surface_entries": len(vlm_surface_entries),
            "vlm_surface_names": sorted({e["name"] for e in vlm_surface_entries}),
        },
        "bbox_overlay_stations": _choose_overlay_stations(
            [s for s in stations if s["id"] in selected]),
        "elapsed_s": time.time() - started,
    }
    write_inventory(out_dir / "inventory.json", scene, counts, stats, targets)
    table = risk_table(targets, scene, cfg)
    (out_dir / "risk_table.json").write_text(
        json.dumps(table, ensure_ascii=False, indent=2), encoding="utf-8")

    draw_annotated_overview(
        out_dir / "annotated_overview.png", occ, free,
        [t.to_dict() for t in targets], scene, coverage_text,
        cfg["inventory"])
    for sid in stats["bbox_overlay_stations"]:
        draw_bbox_overlays(views_by_station[sid], lifted, run_dir,
                           out_dir / "bbox_overlay" / sid, cfg["inventory"])

    summary = {
        "run_dir": str(run_dir),
        "scene": scene,
        "stations": len(selected),
        "views": len(selected_view_ids),
        "entries_valid": len(lifted),
        "objects": len(object_targets),
        "regions": len(region_targets),
        "surfaces": len(surface_targets),
        "vlm_requests": vlm_requests,
        "usage": usage_total,
        "elapsed_s": stats["elapsed_s"],
    }
    log.info("inventory done: %s", json.dumps(summary, ensure_ascii=False))
    return summary
