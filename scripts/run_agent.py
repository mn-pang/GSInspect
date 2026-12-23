#!/usr/bin/env python
"""Stage 3-4: consolidate inventory, build queue, inspect targets."""
from __future__ import annotations

import argparse
import json
import logging
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gsinspect.agent import run_agent_scene  # noqa: E402
from gsinspect.config import load_scene_config, load_yaml  # noqa: E402

log = logging.getLogger("run_agent")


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
    ap.add_argument("--scene", default=None,
                    help="scene name (default: read config_snapshot.yaml)")
    ap.add_argument("--targets", default=None,
                    help="comma-separated target ids for a debug run")
    ap.add_argument("--no-cache", action="store_true",
                    help="ignore the VLM response cache")
    ap.add_argument("--max-objects", type=int, default=None,
                    help="override queue.max_objects")
    args = ap.parse_args()

    run_dir = Path(args.run).resolve()
    _setup_logging(run_dir)
    snapshot = load_yaml(run_dir / "config_snapshot.yaml")
    scene = args.scene or str(snapshot["scene"])
    cfg = load_scene_config(scene)
    random.seed(int(cfg.get("seed", 0)))
    np.random.seed(int(cfg.get("seed", 0)))
    target_filter = None
    if args.targets:
        target_filter = [value.strip() for value in args.targets.split(",")
                         if value.strip()]

    summary = run_agent_scene(
        run_dir, cfg, no_cache=args.no_cache,
        target_filter=target_filter, max_objects=args.max_objects)
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
