#!/usr/bin/env python
"""Stage 2: build the checklist from survey views with the VLM backend."""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gsinspect.config import load_scene_config, load_yaml  # noqa: E402
from gsinspect.inventory.pipeline import run_inventory  # noqa: E402

log = logging.getLogger("run_inventory")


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
    ap.add_argument("--run", required=True, help="run directory from run_normalize/run_survey")
    ap.add_argument("--no-cache", action="store_true",
                    help="ignore the VLM response cache")
    ap.add_argument("--stations", default=None,
                    help="comma-separated station ids (debug / checkpoint)")
    args = ap.parse_args()

    run_dir = Path(args.run).resolve()
    _setup_logging(run_dir)
    snapshot = load_yaml(run_dir / "config_snapshot.yaml")
    scene = str(snapshot["scene"])
    cfg = load_scene_config(scene)
    station_filter = None
    if args.stations:
        station_filter = [s.strip() for s in args.stations.split(",") if s.strip()]

    summary = run_inventory(run_dir, cfg, no_cache=args.no_cache,
                            station_filter=station_filter)
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
