#!/usr/bin/env python
"""Compute the scene baseline before any agent run (no VLM)."""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gsinspect.calib.baseline import (compute_scene_baseline,  # noqa: E402
                                      write_scene_baseline)
from gsinspect.config import dump_config, load_scene_config, load_yaml  # noqa: E402
from gsinspect.env import write_env_snapshot  # noqa: E402

log = logging.getLogger("run_baseline")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="run directory from run_normalize/run_survey")
    ap.add_argument("--scene", default=None,
                    help="scene name (default: read config_snapshot.yaml)")
    ap.add_argument("--overwrite", action="store_true",
                    help="recompute even if scene_baseline.json exists")
    args = ap.parse_args()

    run_dir = Path(args.run).resolve()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[logging.FileHandler(run_dir / "run.log", mode="a",
                                      encoding="utf-8"),
                  logging.StreamHandler()])
    snapshot = load_yaml(run_dir / "config_snapshot.yaml")
    scene = args.scene or str(snapshot["scene"])
    # The baseline always uses the current repository configuration, not the
    # previous snapshot (which may contain old absolute paths).
    cfg = load_scene_config(scene)
    out_dir = run_dir / "04_agent"
    out_dir.mkdir(parents=True, exist_ok=True)
    baseline_path = out_dir / "scene_baseline.json"
    if baseline_path.exists() and not args.overwrite:
        log.info("baseline exists: %s (use --overwrite to recompute)",
                 baseline_path)
        print(json.dumps({"run_dir": str(run_dir),
                          "scene_baseline": str(baseline_path),
                          "skipped": True}, ensure_ascii=False))
        return 0

    dump_config(cfg, out_dir / "config_snapshot.yaml")
    write_env_snapshot(out_dir / "env_snapshot.json", cfg)
    document = compute_scene_baseline(run_dir, cfg)
    path = write_scene_baseline(run_dir, cfg, document)
    log.info("baseline written: %s (elapsed %.1fs)", path,
             document.get("elapsed_s", 0.0))
    print(json.dumps({
        "run_dir": str(run_dir),
        "scene_baseline": str(path),
        "elapsed_s": document.get("elapsed_s"),
        "object_targets": len(document.get("object_stats", {}).get("rows", {})),
        "depth_tiles": document.get("depth_spread", {}).get("n_tiles"),
        "cross_pairs_accepted": document.get("cross_view", {}).get(
            "pairs_accepted"),
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
