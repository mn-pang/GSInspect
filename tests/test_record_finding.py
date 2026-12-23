from pathlib import Path

import numpy as np
from PIL import Image

from gsinspect.report.glossary import load_glossary
from gsinspect.tools.base import ToolContext
from gsinspect.tools.record_finding import record_finding


class FakeSceneState:
    def __init__(self):
        self.glossary = load_glossary({})
        self.findings = []
        self._seq = 0

    def next_finding_id(self):
        self._seq += 1
        return f"F{self._seq:03d}"

    def add_finding(self, finding):
        self.findings.append(finding)


def _write_view_files(tmp_path):
    depth = np.full((48, 64), 0.5, dtype=np.float32)
    alpha = np.ones((48, 64), dtype=np.uint8) * 255
    (tmp_path / "depth.npz").parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(tmp_path / "depth.npz", depth=depth)
    Image.fromarray(alpha).save(tmp_path / "alpha.png")
    Image.fromarray(np.zeros((48, 64, 3), dtype=np.uint8)).save(tmp_path / "rgb.png")


class FakeSession:
    def __init__(self, tmp_path):
        self.target_id = "o01"
        self.target = {"id": "o01", "name": "y", "kind": "object",
                       "center": [0.1, 0.2, 0.5]}
        self.view_by_id = {
            "o01_v00_e+00": {
                "id": "o01_v00_e+00", "pose": np.eye(4).tolist(),
                "fov": 75.0, "width": 64, "height": 48,
                "images": {"depth": "depth.npz", "alpha": "alpha.png",
                           "rgb": "rgb.png"}},
            "o01_v01_e+00": {"id": "o01_v01_e+00"},
            "o01_invisible": {"id": "o01_invisible",
                              "target_visible": False},
        }
        self.measurements = {
            "m01": {"id": "m01", "tool": "show_depth",
                    "data": {"flags": ["alpha_hole"]}},
            "m02": {"id": "m02", "tool": "primitive_stats",
                    "data": {"flags": ["oversize_abnormal"]}},
            "m03": {"id": "m03", "tool": "primitive_stats",
                    "data": {"flags": ["needle_abnormal"]}},
            "m04": {"id": "m04", "tool": "cross_view_check",
                    "data": {"flags": ["depth_inconsistent"]}},
        }
        self.finding_ids = []


def _ctx(tmp_path):
    _write_view_files(tmp_path)
    state = FakeSceneState()
    session = FakeSession(tmp_path)
    ctx = ToolContext(
        scene="synthetic", cfg={}, renderer=None, freespace=None,
        targets={"o01": session.target}, run_dir=Path(tmp_path),
        out_dir=Path(tmp_path), scene_state=state, session=session)
    return ctx, state, session


def _call(ctx, **overrides):
    args = dict(
        target_id="o01", type="blur", severity="medium", status="suspected",
        evidence_views=["o01_v00_e+00"], hypothesis="test hypothesis",
        measurements=None, bbox=None)
    args.update(overrides)
    return record_finding(ctx, **args)


def test_valid_suspected_finding_is_written(tmp_path):
    ctx, state, session = _ctx(tmp_path)
    result = _call(ctx)
    assert result["ok"] is True
    assert result["finding_id"] == "F001"
    assert len(state.findings) == 1
    assert state.findings[0].status == "suspected"
    assert state.findings[0].location == [0.1, 0.2, 0.5]
    assert session.finding_ids == ["F001"]


def test_invalid_type_is_rejected_with_allowed_values(tmp_path):
    ctx, state, _ = _ctx(tmp_path)
    result = _call(ctx, type="nonexistent_type")
    assert result["ok"] is False
    assert "type" in result["error"]["invalid_fields"]
    assert "blur" in result["error"]["allowed_values"]["type"]
    assert state.findings == []


def test_confirmed_requires_measurement(tmp_path):
    ctx, state, _ = _ctx(tmp_path)
    result = _call(ctx, status="confirmed")
    assert result["ok"] is False
    assert "measurements" in result["error"]["missing_fields"]
    assert state.findings == []


def test_confirmed_rejects_unknown_measurement(tmp_path):
    ctx, state, _ = _ctx(tmp_path)
    result = _call(ctx, status="confirmed", measurements=["m99"])
    assert result["ok"] is False
    assert "measurements" in result["error"]["invalid_fields"]
    assert state.findings == []


def test_confirmed_rejects_unsupported_flag(tmp_path):
    ctx, state, _ = _ctx(tmp_path)
    result = _call(ctx, status="confirmed", measurements=["m01"])
    assert result["ok"] is False
    assert result["error"]["code"] == "evidence_not_supported"
    assert "oversize_abnormal" in result["error"]["required_flags"]
    assert state.findings == []


def test_confirmed_accepts_supported_flag(tmp_path):
    ctx, state, _ = _ctx(tmp_path)
    result = _call(ctx, status="confirmed", measurements=["m02"])
    assert result["ok"] is True
    assert state.findings[0].measurement_flags == ["oversize_abnormal"]


def test_confirmed_rejects_type_without_any_flag(tmp_path):
    ctx, state, _ = _ctx(tmp_path)
    for defect_type in ("implausible_object", "suspected_unobserved_region"):
        result = _call(ctx, type=defect_type, status="confirmed",
                       measurements=["m02"])
        assert result["ok"] is False
        assert result["error"]["code"] == "evidence_not_supported"
    assert state.findings == []


def test_evidence_must_come_from_this_session(tmp_path):
    ctx, state, _ = _ctx(tmp_path)
    result = _call(ctx, evidence_views=["s01_v00"])
    assert result["ok"] is False
    assert "evidence_views" in result["error"]["invalid_fields"]
    assert state.findings == []


def test_evidence_cannot_be_only_invisible_views(tmp_path):
    ctx, state, _ = _ctx(tmp_path)
    result = _call(ctx, evidence_views=["o01_invisible"])
    assert result["ok"] is False
    assert "evidence_views" in result["error"]["invalid_fields"]
    assert state.findings == []


def test_location_comes_from_bbox_backprojection(tmp_path):
    ctx, state, _ = _ctx(tmp_path)
    result = _call(ctx, bbox=[16, 12, 48, 36])
    assert result["ok"] is True
    assert result["location_basis"] == "bbox_backprojection"
    assert np.allclose(result["location"], [0.0, 0.0, 0.5], atol=1e-6)
    assert state.findings[0].evidence_bbox == [16, 12, 48, 36]


def test_bad_bbox_and_empty_hypothesis_are_rejected(tmp_path):
    ctx, state, _ = _ctx(tmp_path)
    result = _call(ctx, bbox=[0.0, 0.0], hypothesis="")
    assert result["ok"] is False
    assert "bbox" in result["error"]["invalid_fields"]
    assert "hypothesis" in result["error"]["missing_fields"]
    result = _call(ctx, bbox=[0.0, float("nan"), 0.0, 1.0])
    assert result["ok"] is False
    assert "bbox" in result["error"]["invalid_fields"]
    assert state.findings == []
