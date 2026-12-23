#!/usr/bin/env python
"""Stage 0: load a scene and normalize it (up, floor, H, occupancy, free space)."""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gsinspect.config import REPO_ROOT, dump_config, load_scene_config  # noqa: E402
from gsinspect.render.renderer import Renderer  # noqa: E402
from gsinspect.scene.freespace import build_freespace, draw_overview  # noqa: E402
from gsinspect.scene.normalize import normalize_scene  # noqa: E402
from gsinspect.scene.occupancy import build_occupancy  # noqa: E402
from gsinspect.scene.ply import read_ply  # noqa: E402

log = logging.getLogger("run_normalize")


def _new_run_dir(scene: str, out_root: Path) -> Path:
    base = out_root / scene
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    path = base / stamp
    i = 1
    while path.exists():
        path = base / f"{stamp}-{i}"
        i += 1
    path.mkdir(parents=True)
    return path


def _setup_logging(run_dir: Path) -> None:
    fmt = "%(asctime)s %(levelname)s %(name)s: %(message)s"
    logging.basicConfig(
        level=logging.INFO, format=fmt,
        handlers=[logging.FileHandler(run_dir / "run.log", encoding="utf-8"),
                  logging.StreamHandler()],
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--config-dir", default=str(REPO_ROOT / "configs"))
    ap.add_argument("--up", nargs=3, type=float, default=None,
                    metavar=("X", "Y", "Z"),
                    help="manual up direction in the reconstruction frame")
    ap.add_argument("--out-root", default=str(REPO_ROOT / "data" / "runs"),
                    help="root directory for run outputs")
    args = ap.parse_args()

    cfg = load_scene_config(args.scene, config_dir=args.config_dir,
                            cli_up=args.up)
    run_dir = _new_run_dir(args.scene, Path(args.out_root))
    _setup_logging(run_dir)
    log.info("scene=%s ply=%s", args.scene, cfg["ply"])
    log.info("run dir: %s", run_dir)
    dump_config(cfg, run_dir / "config_snapshot.yaml")

    t0 = time.time()
    cloud = read_ply(cfg["ply"])
    log.info("loaded %d gaussians in %.2fs", len(cloud), time.time() - t0)

    renderer = Renderer(cloud, None, cfg["render"])
    norm_cfg = dict(cfg["normalize"])
    norm_cfg.update({
        "seed": cfg["seed"],
        "rendering_fov_deg": cfg["render"]["fov_deg"],
        "strip": cfg["strip"],
        "manual_up": cfg.get("up"),
    })
    norm_dir = run_dir / "00_normalize"
    norm_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    norm = normalize_scene(cloud, norm_cfg, renderer=renderer,
                           strip_path=norm_dir / "strip.png")
    log.info("normalization finished in %.2fs (decision=%s)", time.time() - t0,
             norm.decision)

    frame_doc = {
        "scene": args.scene,
        "ply": cfg["ply"],
        "n_gaussians": len(cloud),
        "seed": cfg["seed"],
        "decision": norm.decision,
        "up_source": norm.up_source,
        "up": None if norm.up is None else norm.up.tolist(),
        "candidates": [p.as_dict() for p in norm.candidates],
        "diagnostics": norm.diagnostics,
        "floor_t": norm.floor_t,
        "ceiling_found": norm.ceiling_found,
        "ceiling_t": norm.ceiling_t,
        "frame": None if norm.frame is None else norm.frame.to_dict(),
    }
    (norm_dir / "frame.json").write_text(
        json.dumps(frame_doc, indent=2, ensure_ascii=False), encoding="utf-8")

    if norm.decision == "manual_pending":
        log.error("automatic up-direction decision failed. Inspect %s, choose a "
                  "row, then rerun with --up X Y Z or add 'up: [x, y, z]' to "
                  "the scene entry in configs/scenes.yaml.", norm_dir / "strip.png")
        return 2

    renderer.frame = norm.frame
    t0 = time.time()
    occ = build_occupancy(cloud, norm.frame, cfg["occupancy"])
    free = build_freespace(occ, norm.floor_points, norm.frame, cfg["freespace"])
    log.info("occupancy + free space in %.2fs: %d occupied voxels, %d free cells, "
             "%d cells discarded", time.time() - t0, int(occ.occupied.sum()),
             int(free.free.sum()), free.discarded_cells)
    np.savez_compressed(
        norm_dir / "occupancy.npz",
        occupied=occ.occupied,
        opacity_sum=occ.opacity_sum,
        origin=occ.origin,
        voxel_size=occ.voxel_size,
        free=free.free,
        outline=free.outline,
        obstacles=free.obstacles,
        discarded_cells=free.discarded_cells,
    )
    draw_overview(norm_dir / "overview.png", occ, free, scene=args.scene)

    log.info("up=%s source=%s H=%.4f floor_t=%.4f ceiling_found=%s strip=%s",
             None if norm.up is None else np.round(norm.up, 4).tolist(),
             norm.up_source, norm.frame.H, norm.floor_t, norm.ceiling_found,
             norm_dir / "strip.png")
    try:
        import torch
        log.info("cuda max memory: %.1f MiB",
                 torch.cuda.max_memory_allocated() / 2 ** 20)
    except Exception:
        pass
    print(f"RUN_DIR={run_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
