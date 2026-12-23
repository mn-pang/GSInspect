import pytest

from gsinspect.inventory.parse import validate_entries
from gsinspect.vlm.json_parse import JSONParseError, extract_json


def _views():
    return {
        "s01_v00": {"id": "s01_v00", "width": 640, "height": 480},
        "s01_v01": {"id": "s01_v01", "width": 640, "height": 480},
    }


def test_extract_plain_object():
    assert extract_json('{"a": 1}') == {"a": 1}


def test_extract_fenced_object():
    text = '```json\n{"objects": [{"name": "shelf"}]}\n```'
    assert extract_json(text)["objects"][0]["name"] == "shelf"


def test_extract_prose_around_object():
    text = 'Result: {"a": {"b": 2}} hope this helps.'
    assert extract_json(text) == {"a": {"b": 2}}


def test_extract_handles_braces_in_strings():
    assert extract_json('prefix {"s": "a } b"} suffix') == {"s": "a } b"}


def test_extract_rejects_invalid_and_non_object():
    with pytest.raises(JSONParseError):
        extract_json("this is not JSON")
    with pytest.raises(JSONParseError):
        extract_json("[1, 2, 3]")
    with pytest.raises(JSONParseError):
        extract_json("")


def test_validate_entries_valid_clip_and_unknown_material():
    payload = {"objects": [
        {"view_id": "s01_v00", "name": "shelf",
         "bbox": [10, 20, 100, 200], "materials": ["wood", "unknown"],
         "kind_hint": "object", "anomaly": None, "confidence": 0.9},
        {"view_id": "s01_v00", "name": "whole wall",
         "bbox": [-10, -10, 700, 500], "materials": [],
         "kind_hint": "wall", "anomaly": None, "confidence": 0.8},
    ]}
    entries, stats = validate_entries(payload, _views(),
                                      {"bbox_min_size_px": 8})
    assert len(entries) == 2
    assert entries[0].materials == ["wood"]
    assert stats["unknown_material"] == 1
    assert entries[1].bbox == [0, 0, 640, 480]
    assert stats["coords_clipped"] == 1


def test_validate_entries_drops_and_counts():
    payload = {"objects": [
        {"view_id": "bad", "name": "x", "bbox": [0, 0, 50, 50]},
        {"view_id": "s01_v00", "name": "x", "bbox": [0, 0, 5, 5]},
        {"view_id": "s01_v00", "name": "", "bbox": [0, 0, 50, 50]},
        {"view_id": "s01_v00", "name": "y", "bbox": [0, 0]},
        {"view_id": "s01_v01", "name": "ok", "bbox": [0, 0, 50, 50]},
    ]}
    entries, stats = validate_entries(payload, _views(),
                                      {"bbox_min_size_px": 8})
    assert len(entries) == 1
    assert stats["reported"] == 5
    assert stats["dropped_unknown_view"] == 1
    assert stats["dropped_small"] == 1
    assert stats["dropped_invalid"] == 2


def test_validate_entries_normalises_anomaly_and_kind():
    payload = {"objects": [
        {"view_id": "s01_v00", "name": "a", "bbox": [0, 0, 50, 50],
         "kind_hint": "not_a_kind", "anomaly": "ghosting", "confidence": 2},
        {"view_id": "s01_v00", "name": "b", "bbox": [0, 0, 50, 50],
         "kind_hint": "region",
         "anomaly": {"type": "weird", "description": "explanation"},
         "confidence": -1},
    ]}
    entries, stats = validate_entries(payload, _views(),
                                      {"bbox_min_size_px": 8})
    assert entries[0].kind_hint == "object"
    assert entries[0].anomaly == {"type": "ghosting", "description": ""}
    assert entries[0].confidence == 1.0
    assert entries[1].anomaly == {"type": "other", "description": "explanation"}
    assert entries[1].confidence == 0.0
    assert stats["unknown_kind"] == 1
    assert stats["unknown_anomaly_type"] == 1


def test_validate_entries_requires_objects_list():
    with pytest.raises(ValueError):
        validate_entries({"nope": []}, _views(), {"bbox_min_size_px": 8})


def test_validate_entries_unwraps_json_object_wrapper():
    payload = {"type": "json_object", "content": {"objects": [
        {"view_id": "s01_v00", "name": "shelf", "bbox": [10, 20, 100, 200],
         "materials": ["wood"], "kind_hint": "object", "anomaly": None,
         "confidence": 0.9},
    ]}}
    entries, stats = validate_entries(payload, _views(),
                                      {"bbox_min_size_px": 8})
    assert len(entries) == 1
    assert entries[0].name == "shelf"
    assert stats["kept"] == 1
