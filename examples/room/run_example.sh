#!/usr/bin/env bash
# Run the full inspection pipeline on the room example scene.
# Requirements:
#   - data/room.ply: standard 3DGS PLY for the room scene
#   - DEEPSEEK_API_KEY exported, or configs/deepseek.env configured
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

PYTHON="${PYTHON:-python}"
SCENE="${SCENE:-room}"

if [ ! -f "data/${SCENE}.ply" ]; then
  echo "error: data/${SCENE}.ply not found." >&2
  echo "Place the standard 3DGS PLY for the ${SCENE} scene at data/${SCENE}.ply" >&2
  echo "and keep its entry in configs/scenes.yaml." >&2
  exit 1
fi

NORMALIZE_OUT="$("$PYTHON" scripts/run_normalize.py --scene "$SCENE" | tee /dev/stderr)"
RUN_DIR="$(printf '%s\n' "$NORMALIZE_OUT" | sed -n 's/^RUN_DIR=//p' | tail -n 1)"
if [ -z "$RUN_DIR" ]; then
  echo "error: could not determine RUN_DIR from run_normalize.py" >&2
  exit 1
fi

"$PYTHON" scripts/run_survey.py --run "$RUN_DIR"
"$PYTHON" scripts/run_inventory.py --run "$RUN_DIR"
"$PYTHON" scripts/run_baseline.py --run "$RUN_DIR"
"$PYTHON" scripts/run_agent.py --run "$RUN_DIR"
"$PYTHON" scripts/run_report.py --run "$RUN_DIR"

echo "Done. Run directory: $RUN_DIR"
