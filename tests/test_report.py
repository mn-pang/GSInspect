import base64
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from gsinspect.report.generate import generate_report


def _write(path: Path, doc) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")


def _make_run(tmp_path):
    run = tmp_path / "run"
    (run / "00_normalize").mkdir(parents=True)
    nx = ny = 24
    free = np.zeros((nx, ny), dtype=bool)
    free[4:20, 4:20] = True
    outline = free.copy()
    obstacles = ~free
    np.savez_compressed(run / "00_normalize" / "occupancy.npz",
                        free=free, outline=outline, obstacles=obstacles,
                        origin=np.array([0.0, 0.0, 0.0]),
                        voxel_size=0.05, discarded_cells=0)
    _write(run / "00_normalize" / "frame.json", {
        "frame": {"R": np.eye(3).tolist(), "origin": [0, 0, 0],
                  "H": 2.5},
    })
    (run / "01_survey").mkdir()
    image_path = run / "01_survey" / "s01_v00.png"
    Image.fromarray(np.full((80, 100, 3), 180, dtype=np.uint8)).save(image_path)
    _write(run / "01_survey" / "views.json", [{
        "id": "s01_v00", "pose": np.eye(4).tolist(), "fov": 75,
        "purpose": "survey", "target_id": None,
        "images": {"rgb": "01_survey/s01_v00.png"},
        "width": 100, "height": 80, "yaw": 0, "pitch": 0,
    }])
    _write(run / "01_survey" / "stations.json", {
        "stations": [{"id": "s01", "position": [0.4, 0.4, 0.55]}],
    })
    agent = run / "04_agent"
    (agent / "views" / "o01").mkdir(parents=True)
    evidence_path = agent / "views" / "o01" / "v00.png"
    Image.fromarray(np.full((80, 100, 3), 90, dtype=np.uint8)).save(
        evidence_path)
    target = {
        "id": "o01", "kind": "object", "name": "cabinet", "family": "cabinet",
        "center": [0.4, 0.4, 0.3], "extent": [0.2, 0.2, 0.4],
        "tags": ["wood"], "seen_in": ["s01_v00"], "risk": {"total": 0.5},
        "position_confidence": "high",
        "observations": [{"view_id": "s01_v00", "bbox": [20, 20, 60, 70],
                          "name": "cabinet"}],
        "anomaly": [], "plane": None,
    }
    region = {
        "id": "r01", "kind": "region", "name": "blurry region", "family": "",
        "center": [0.5, 0.5, 0.3], "extent": [0.1, 0.1, 0.1],
        "tags": [], "seen_in": [], "risk": {"total": 0.2},
        "position_confidence": "high", "observations": [], "anomaly": [],
        "plane": None,
    }
    floor = {
        "id": "floor", "kind": "surface", "name": "floor", "family": "",
        "center": [0.4, 0.4, 0.0], "extent": [0.4, 0.4, 0.02],
        "tags": ["floor"], "seen_in": [], "risk": {},
        "position_confidence": "high", "observations": [], "anomaly": [],
        "plane": None,
    }
    _write(agent / "inventory_merged.json", {
        "scene": "synthetic",
        "targets": [target, region, floor]})
    items = [
        {"id": "o01", "name": "cabinet", "kind": "object", "family": "cabinet",
         "adjusted_score": 0.5, "center": target["center"]},
        {"id": "r01", "name": "blurry region", "kind": "region", "family": "",
         "adjusted_score": 0.2, "center": region["center"]},
        {"id": "floor", "name": "floor", "kind": "surface", "family": "",
         "adjusted_score": 0.0, "center": floor["center"]},
    ]
    _write(agent / "queue.json", {
        "scene": "synthetic", "items": items,
        "counts": {"excluded_total": 2, "family_cap_skipped": 1,
                   "below_top30": 1, "objects_selected": 1},
        "excluded": [{"id": "o02", "name": "chair", "reason": "family_cap_skip"}],
    })
    findings = [{
        "id": "F001", "target_id": "o01", "type": "blur", "severity": "medium",
        "location": [0.4, 0.4, 0.3], "status": "suspected",
        "evidence_views": ["o01_v00"], "hypothesis": "test hypothesis",
        "measurements": [],
    }]
    _write(agent / "findings.json", {"scene": "synthetic",
                                     "findings": findings})
    _write(agent / "target_states.json", {"scene": "synthetic", "states": [
        {"target_id": "o01", "name": "cabinet", "kind": "object",
         "status": "suspected", "verdict": "suspected",
         "termination_reason": "close_target", "finding_ids": ["F001"],
         "directions_checked": [
             {"azimuth_deg": 0, "elevation_deg": 0, "view_id": "o01_v00"},
             {"azimuth_deg": 90, "elevation_deg": 0, "view_id": "o01_v01"},
         ],
         "views_used": 2, "api_calls_used": 3, "summary": "blurry"},
        {"target_id": "r01", "name": "blurry region", "kind": "region",
         "status": "not_inspected", "termination_reason": "budget_exhausted",
         "finding_ids": [], "directions_checked": [], "views_used": 0,
         "api_calls_used": 0, "summary": ""},
        {"target_id": "floor", "name": "floor", "kind": "surface",
         "status": "not_inspected", "termination_reason": "skipped",
         "finding_ids": [], "directions_checked": [], "views_used": 0,
         "api_calls_used": 0, "summary": ""},
    ]})
    _write(agent / "budget.json", {
        "max_scene_api_calls": 400, "scene_api_calls_used": 3,
        "targets": {
            "o01": {"max_views": 8, "views_used": 2,
                    "max_api_calls": 12, "api_calls_used": 3},
            "r01": {"max_views": 8, "views_used": 0,
                    "max_api_calls": 12, "api_calls_used": 0},
            "floor": {"max_views": 8, "views_used": 0,
                      "max_api_calls": 12, "api_calls_used": 0},
        },
    })
    _write(agent / "views.json", [{
        "id": "o01_v00", "pose": np.eye(4).tolist(), "fov": 75,
        "purpose": "orbit", "target_id": "o01",
        "images": {"rgb": "04_agent/views/o01/v00.png"},
        "width": 100, "height": 80, "azimuth_deg": 0, "elevation_deg": 0,
    }])
    _write(agent / "run_summary.json", {
        "scene": "synthetic", "model": "fake",
        "usage": {"prompt_tokens": 100, "completion_tokens": 20,
                  "total_tokens": 120},
        "tool_counts": {"orbit": 1, "close_target": 1},
    })
    return run, findings


CFG = {"report": {"title_prefix": "Test Report",
                  "glossary_file": "report/glossary.yaml",
                  "image_max_width": 320,
                  "contrast_side_by_side": True},
       "agent": {"model": "fake"}}


def test_report_has_all_sections_cards_and_embedded_images(tmp_path):
    run, findings = _make_run(tmp_path)
    out = tmp_path / "out"
    summary = generate_report(run, CFG, output_dir=out)
    html = (out / "report.html").read_text(encoding="utf-8")
    for title in ("1. Scene overview", "2. Checklist", "3. Finding cards",
                  "4. Surface checks", "5. Suspected unobserved regions",
                  "6. Coverage notes", "7. Appendix"):
        assert title in html
    assert html.count('class="card"') == len(findings)
    assert summary["n_findings"] == len(findings)
    data_urls = [chunk.split('"')[0] for chunk in
                 html.split("data:image/png;base64,")[1:]]
    assert data_urls
    base64.b64decode(data_urls[0].split('"')[0])
    assert (out / "assets" / "overview_map.png").exists()


def test_unknown_glossary_type_raises(tmp_path):
    run, findings = _make_run(tmp_path)
    findings[0]["type"] = "nonexistent_defect"
    _write(run / "04_agent" / "findings.json",
           {"scene": "synthetic", "findings": findings})
    with pytest.raises(ValueError, match="defect_types"):
        generate_report(run, CFG, output_dir=tmp_path / "out")


def test_measurements_are_resolved_per_target(tmp_path):
    run, findings = _make_run(tmp_path)
    findings[0]["measurements"] = ["m01"]
    _write(run / "04_agent" / "findings.json",
           {"scene": "synthetic", "findings": findings})
    logs = run / "04_agent" / "target_logs"
    _write(logs / "o01.json", {
        "target": {"id": "o01"},
        "events": [{"role": "tool", "name": "primitive_stats",
                    "result": {"measurement_id": "m01",
                               "stats": {"count": 123,
                                         "needle_frac": 0.5}}}],
    })
    _write(logs / "o02.json", {
        "target": {"id": "o02"},
        "events": [{"role": "tool", "name": "primitive_stats",
                    "result": {"measurement_id": "m01",
                               "stats": {"count": 999,
                                         "needle_frac": 0.9}}}],
    })
    out = tmp_path / "out"
    generate_report(run, CFG, output_dir=out)
    html = (out / "report.html").read_text(encoding="utf-8")
    assert "count=123" in html
    assert "count=999" not in html


def _strip_timestamp(html: str) -> str:
    import re
    return re.sub(r"Generated automatically from the inspection map &middot; [^<]+", "Generated automatically from the inspection map", html)


def test_report_is_repeatable_except_timestamp(tmp_path):
    run, _findings = _make_run(tmp_path)
    generate_report(run, CFG, output_dir=tmp_path / "out1")
    generate_report(run, CFG, output_dir=tmp_path / "out2")
    first = _strip_timestamp(
        (tmp_path / "out1" / "report.html").read_text(encoding="utf-8"))
    second = _strip_timestamp(
        (tmp_path / "out2" / "report.html").read_text(encoding="utf-8"))
    assert first == second

