#!/usr/bin/env bash
# Run the non-VLM stages (normalize + survey) on the synthetic toy scene.
# After this, set DEEPSEEK_API_KEY and continue with inventory/baseline/agent/report.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON="${PYTHON:-python}"

[ -f examples/example_scene/example.ply ] || "$PYTHON" examples/make_toy_scene.py --out examples/example_scene/example.ply

NORMALIZE_OUT="$("$PYTHON" scripts/run_normalize.py --scene example | tee /dev/stderr)"
RUN_DIR="$(printf '%s\n' "$NORMALIZE_OUT" | sed -n 's/^RUN_DIR=//p' | tail -n 1)"
if [ -z "$RUN_DIR" ]; then
  echo "error: could not determine RUN_DIR from run_normalize.py" >&2
  exit 1
fi

"$PYTHON" scripts/run_survey.py --run "$RUN_DIR"

cat <<EOF

Stages 0-1 finished. Run directory: $RUN_DIR

Next steps (require DEEPSEEK_API_KEY or configs/deepseek.env):
  $PYTHON scripts/run_inventory.py --run "$RUN_DIR"
  $PYTHON scripts/run_baseline.py --run "$RUN_DIR"
  $PYTHON scripts/run_agent.py --run "$RUN_DIR"
  $PYTHON scripts/run_report.py --run "$RUN_DIR"
EOF
