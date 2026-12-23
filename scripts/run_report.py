#!/usr/bin/env python
"""Stage 5: generate the single-file HTML report from 04_agent/."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gsinspect.config import load_scene_config, load_yaml  # noqa: E402
from gsinspect.report.generate import generate_report  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="run directory with 04_agent/")
    ap.add_argument("--scene", default=None,
                    help="scene name (default: read config_snapshot.yaml)")
    ap.add_argument("--output", default=None,
                    help="output directory (default: <run>/05_report)")
    args = ap.parse_args()

    run_dir = Path(args.run).resolve()
    snapshot = load_yaml(run_dir / "config_snapshot.yaml")
    scene = args.scene or str(snapshot["scene"])
    # Prefer the agent-run config snapshot so the report settings match the
    # inspection that produced 04_agent/.
    agent_snapshot = run_dir / "04_agent" / "config_snapshot.yaml"
    if agent_snapshot.exists():
        cfg = load_yaml(agent_snapshot)
        cfg["scene"] = scene
        # Report presentation (prices, widths, title) follows the current
        # configs/default.yaml; the inspection map still comes from 04_agent/.
        current = load_scene_config(scene)
        cfg["report"] = current.get("report", cfg.get("report", {}))
    else:
        cfg = load_scene_config(scene)
    summary = generate_report(run_dir, cfg, output_dir=args.output)
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
