import json
import os
from pathlib import Path

import numpy as np
import pytest

from gsinspect.config import load_scene_config
from gsinspect.inventory.pipeline import run_inventory
from gsinspect.state import read_inventory
from gsinspect.vlm import VLMResponse
from gsinspect.vlm.deepseek import DeepSeekVLM

ROOT = Path(__file__).resolve().parents[1]
PAYLOAD = {
    "objects": [
        {"view_id": "s01_v00", "name": "shelf",
         "bbox": [10, 20, 200, 300], "materials": ["wood"],
         "kind_hint": "object", "anomaly": None, "confidence": 0.9},
        {"view_id": "s01_v00", "name": "desk",
         "bbox": [250, 300, 500, 420], "materials": ["wood", "metal"],
         "kind_hint": "object", "anomaly": None, "confidence": 0.8},
    ]
}


def _example_run() -> Path | None:
    configured = os.environ.get("GSINSPECT_RUN_DIR")
    if configured:
        path = Path(configured)
        return path if path.exists() else None
    root = ROOT / "data" / "runs" / "example"
    if root.exists():
        runs = sorted(path for path in root.iterdir() if path.is_dir())
        if runs:
            return runs[-1]
    committed = ROOT / "examples" / "walkthrough" / "example_run"
    return committed if committed.exists() else None


@pytest.mark.realdata
@pytest.mark.slow
def test_inventory_json_is_repeatable(monkeypatch, tmp_path):
    run = _example_run()
    if run is None or not (ROOT / "examples/example_scene/example.ply").exists():
        pytest.skip("example run/data not available; run the quickstart first")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")

    def fake_chat(self, messages, *, schema=None, meta=None):
        return VLMResponse(text=json.dumps(PAYLOAD, ensure_ascii=False),
                           data=PAYLOAD, model="fake",
                           usage={"prompt_tokens": 1, "completion_tokens": 1,
                                  "total_tokens": 2},
                           latency_s=0.0)

    monkeypatch.setattr(DeepSeekVLM, "chat", fake_chat)
    cfg = load_scene_config("example")
    out1, out2 = tmp_path / "inv1", tmp_path / "inv2"
    run_inventory(run, cfg, station_filter=["s01"], output_dir=out1)
    run_inventory(run, cfg, station_filter=["s01"], output_dir=out2)

    doc1 = json.loads((out1 / "inventory.json").read_text())
    doc2 = json.loads((out2 / "inventory.json").read_text())
    doc1["stats"].pop("elapsed_s", None)
    doc2["stats"].pop("elapsed_s", None)
    assert doc1 == doc2
    table1 = json.loads((out1 / "risk_table.json").read_text())
    table2 = json.loads((out2 / "risk_table.json").read_text())
    assert table1 == table2


@pytest.mark.gpu
@pytest.mark.realdata
def test_orbit_plan_is_repeatable():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    from gsinspect.planning.orbit import evaluate_target
    from gsinspect.render.renderer import Renderer
    from gsinspect.scene.frame import Frame
    from gsinspect.scene.freespace import FreeSpace
    from gsinspect.scene.ply import read_ply

    run = _example_run()
    if run is None or not (ROOT / "examples/example_scene/example.ply").exists():
        pytest.skip("example run/data not available; run the quickstart first")
    cfg = load_scene_config("example")
    frame_doc = json.loads(
        (run / "00_normalize/frame.json").read_text(encoding="utf-8"))
    frame = Frame.from_dict(frame_doc["frame"])
    cloud = read_ply(cfg["ply"])
    renderer = Renderer(cloud, frame, cfg["render"])
    data = np.load(run / "00_normalize/occupancy.npz")
    free = FreeSpace(free=data["free"], outline=data["outline"],
                     obstacles=data["obstacles"],
                     discarded_cells=int(data["discarded_cells"]),
                     origin=data["origin"],
                     voxel_size=float(data["voxel_size"]))
    inventory_path = run / "02_inventory/inventory.json"
    if not inventory_path.exists():
        pytest.skip("inventory not available for this example run")
    inventory = read_inventory(inventory_path)
    objects = [t for t in inventory["targets"] if t.get("kind") == "object"]
    if not objects:
        pytest.skip("no object targets in inventory")
    target = objects[0]
    kwargs = dict(azimuths_deg=[0.0, 90.0, 180.0, 270.0],
                  elevations_deg=[0.0])
    first = evaluate_target(target, cfg, free, renderer.render, **kwargs)
    second = evaluate_target(target, cfg, free, renderer.render,
                             **kwargs)
    assert [entry.to_dict() for entry in first[1]] == \
           [entry.to_dict() for entry in second[1]]
