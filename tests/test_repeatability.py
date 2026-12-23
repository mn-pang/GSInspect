import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from conftest import DATA, ROOT

EXAMPLE_PLY = ROOT / "examples" / "example_scene" / "example.ply"

pytestmark = [pytest.mark.realdata, pytest.mark.gpu, pytest.mark.slow]


def test_run_normalize_repeatable(tmp_path):
    if not EXAMPLE_PLY.exists():
        pytest.skip("example scene not available")
    try:
        import torch
        if not torch.cuda.is_available():
            pytest.skip("CUDA not available")
    except Exception:
        pytest.skip("torch not available")
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "src")
    for _ in range(2):
        subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "run_normalize.py"),
             "--scene", "example", "--out-root", str(tmp_path)],
            check=True, env=env, capture_output=True, text=True,
        )
    runs = sorted((tmp_path / "example").iterdir())
    assert len(runs) == 2
    frames = [json.loads((r / "00_normalize" / "frame.json").read_text()) for r in runs]
    a, b = frames
    assert a["decision"] == b["decision"]
    assert a["up"] == b["up"]
    assert a["floor_t"] == b["floor_t"]
    assert a["ceiling_found"] == b["ceiling_found"]
    assert a["ceiling_t"] == b["ceiling_t"]
    assert a["frame"] == b["frame"]
    ca = [{k: c[k] for k in ("normal", "offset", "inliers", "majority_frac", "group")}
          for c in a["candidates"]]
    cb = [{k: c[k] for k in ("normal", "offset", "inliers", "majority_frac", "group")}
          for c in b["candidates"]]
    assert ca == cb
