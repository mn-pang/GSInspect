#!/usr/bin/env python
"""Stage 1: survey a normalized scene and write stations, views and contact sheets."""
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

from gsinspect.config import load_yaml  # noqa: E402
from gsinspect.render.renderer import Renderer  # noqa: E402
from gsinspect.scene.frame import Frame  # noqa: E402
from gsinspect.scene.freespace import FreeSpace  # noqa: E402
from gsinspect.scene.occupancy import Occupancy  # noqa: E402
from gsinspect.scene.ply import read_ply  # noqa: E402
from gsinspect.survey.survey import run_survey  # noqa: E402

log = logging.getLogger("run_survey")


def _setup_logging(run_dir: Path) -> None:
    fmt = "%(asctime)s %(levelname)s %(name)s: %(message)s"
    logging.basicConfig(
        level=logging.INFO, format=fmt,
        handlers=[logging.FileHandler(run_dir / "run.log", mode="a", encoding="utf-8"),
                  logging.StreamHandler()],
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="run directory from run_normalize.py")
    args = ap.parse_args()
    run_dir = Path(args.run).resolve()
    _setup_logging(run_dir)
    cfg = load_yaml(run_dir / "config_snapshot.yaml")
    scene = cfg["scene"]
    norm_dir = run_dir / "00_normalize"
    frame_doc = json.loads((norm_dir / "frame.json").read_text(encoding="utf-8"))
    if frame_doc.get("frame") is None:
        log.error("run is not normalized (decision=%s). Provide a manual up first.",
                  frame_doc.get("decision"))
        return 2
    frame = Frame.from_dict(frame_doc["frame"])
    log.info("scene=%s run=%s H=%.4f", scene, run_dir, frame.H)

    t0 = time.time()
    cloud = read_ply(cfg["ply"])
    log.info("loaded %d gaussians in %.2fs", len(cloud), time.time() - t0)
    renderer = Renderer(cloud, frame, cfg["render"])

    data = np.load(norm_dir / "occupancy.npz")
    occ = Occupancy(occupied=data["occupied"], opacity_sum=data["opacity_sum"],
                    origin=data["origin"], voxel_size=float(data["voxel_size"]))
    free = FreeSpace(free=data["free"], outline=data["outline"],
                     obstacles=data["obstacles"],
                     discarded_cells=int(data["discarded_cells"]),
                     origin=data["origin"], voxel_size=float(data["voxel_size"]))
    t0 = time.time()
    summary = run_survey(cloud, frame, renderer, occ, free, cfg, run_dir, scene)
    log.info("survey finished in %.2fs", time.time() - t0)
    try:
        import torch
        log.info("cuda max memory: %.1f MiB",
                 torch.cuda.max_memory_allocated() / 2 ** 20)
    except Exception:
        pass
    print(json.dumps({"run_dir": str(run_dir),
                      "stations": len(summary["stations"]),
                      "views": sum(len(s["views"]) for s in summary["stations"])},
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
