#!/usr/bin/env python
"""Stage 2b: plan and render orbit views for selected inventory targets."""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gsinspect.config import load_scene_config, load_yaml  # noqa: E402
from gsinspect.planning.orbit import (evaluate_target,  # noqa: E402
                                      render_orbit_views, write_plan)
from gsinspect.render.renderer import Renderer  # noqa: E402
from gsinspect.scene.frame import Frame  # noqa: E402
from gsinspect.scene.freespace import FreeSpace  # noqa: E402
from gsinspect.scene.ply import read_ply  # noqa: E402
from gsinspect.state import read_inventory  # noqa: E402

log = logging.getLogger("run_orbit")


def _setup_logging(run_dir: Path) -> None:
    fmt = "%(asctime)s %(levelname)s %(name)s: %(message)s"
    logging.basicConfig(
        level=logging.INFO, format=fmt,
        handlers=[logging.FileHandler(run_dir / "run.log", mode="a",
                                      encoding="utf-8"),
                  logging.StreamHandler()],
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--targets", required=True,
                    help="comma-separated target ids from inventory.json")
    ap.add_argument("--radius-factor", type=float, default=None,
                    help="override planning.radius_factor for debugging")
    args = ap.parse_args()

    run_dir = Path(args.run).resolve()
    _setup_logging(run_dir)
    snapshot = load_yaml(run_dir / "config_snapshot.yaml")
    scene = str(snapshot["scene"])
    cfg = load_scene_config(scene)

    frame_doc = json.loads((run_dir / "00_normalize" / "frame.json").read_text(
        encoding="utf-8"))
    frame = Frame.from_dict(frame_doc["frame"])
    cloud = read_ply(cfg["ply"])
    renderer = Renderer(cloud, frame, cfg["render"])
    data = np.load(run_dir / "00_normalize" / "occupancy.npz")
    free = FreeSpace(free=data["free"], outline=data["outline"],
                     obstacles=data["obstacles"],
                     discarded_cells=int(data["discarded_cells"]),
                     origin=data["origin"],
                     voxel_size=float(data["voxel_size"]))

    inventory = read_inventory(run_dir / "02_inventory" / "inventory.json")
    targets = {t["id"]: t for t in inventory["targets"]}
    target_ids = [t.strip() for t in args.targets.split(",") if t.strip()]
    missing = [tid for tid in target_ids if tid not in targets]
    if missing:
        log.error("unknown targets: %s", missing)
        return 2

    planning = cfg["planning"]
    n_azimuth = int(planning["orbit_n_azimuth"])
    elevations = [float(v) for v in planning["orbit_elevations_deg"]]
    azimuths = [i * 360.0 / n_azimuth for i in range(n_azimuth)]

    out_dir = run_dir / "03_orbit"
    out_dir.mkdir(parents=True, exist_ok=True)
    plan: dict = {}
    all_views: list[dict] = []
    started = time.time()
    for target_id in target_ids:
        target = targets[target_id]
        if target.get("center") is None or target.get("extent") is None:
            log.warning("target %s has no 3D centre/extent; skipped", target_id)
            continue
        t0 = time.time()
        accepted, entries, counts = evaluate_target(
            target, cfg, free, renderer.render,
            azimuths_deg=azimuths, elevations_deg=elevations,
            radius_factor=args.radius_factor)
        views = render_orbit_views(accepted, target_id, cfg, renderer,
                                   out_dir / target_id, run_dir)
        all_views.extend(views)
        plan[target_id] = {
            "name": target.get("name"),
            "kind": target.get("kind"),
            "center": target.get("center"),
            "extent": target.get("extent"),
            "counts": counts,
            "views": [v["id"] for v in views],
            "candidates": [entry.to_dict() for entry in entries],
        }
        log.info("target %s (%s): accepted=%d, rejected=%s, %.1fs",
                 target_id, target.get("name"), counts["accepted"],
                 {k: v for k, v in counts.items() if k != "accepted"},
                 time.time() - t0)

    write_plan(out_dir / "orbit_plan.json", scene, cfg, plan)
    (out_dir / "orbit_views.json").write_text(
        json.dumps(all_views, ensure_ascii=False, indent=2), encoding="utf-8")
    try:
        import torch
        log.info("cuda max memory: %.1f MiB",
                 torch.cuda.max_memory_allocated() / 2 ** 20)
    except Exception:
        pass
    summary = {"run_dir": str(run_dir), "scene": scene,
               "targets": len(plan), "views": len(all_views),
               "elapsed_s": time.time() - started}
    log.info("orbit done: %s", json.dumps(summary, ensure_ascii=False))
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
