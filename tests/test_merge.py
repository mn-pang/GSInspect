import numpy as np

from gsinspect.inventory.merge import merge_entries, normalise_name, names_match

CFG = {"merge_max_distance_h": 0.20, "merge_size_ratio": [0.5, 2.0]}


def _entry(name, center, extent=(0.1, 0.1, 0.1), view_id="v1",
           confidence="high"):
    return {
        "name": name, "center": list(center), "extent": list(extent),
        "view_id": view_id, "position_confidence": confidence,
        "materials": [], "anomaly": None, "bbox": [0, 0, 10, 10],
        "confidence": 0.9,
    }


def test_name_normalisation_and_substring():
    assert normalise_name(" white shelf ") == "whiteshelf"
    assert names_match("shelf", "white shelf")
    assert not names_match("shelf", "desk")


def test_same_name_close_merges():
    entries = [_entry("shelf", [0, 0, 0], view_id="v1"),
               _entry("shelf", [0.05, 0, 0], view_id="v2")]
    targets = merge_entries(entries, CFG, "o")
    assert len(targets) == 1
    assert targets[0].seen_in == ["v1", "v2"]
    assert targets[0].center == [0.025, 0.0, 0.0]


def test_same_name_far_stays_separate():
    entries = [_entry("shelf", [0, 0, 0], view_id="v1"),
               _entry("shelf", [1.0, 0, 0], view_id="v2")]
    assert len(merge_entries(entries, CFG, "o")) == 2


def test_substring_merge_uses_most_frequent_name():
    entries = [_entry("shelf", [0, 0, 0], view_id="v1"),
               _entry("white shelf", [0.03, 0, 0], view_id="v2"),
               _entry("white shelf", [0.04, 0, 0], view_id="v3")]
    targets = merge_entries(entries, CFG, "o")
    assert len(targets) == 1
    assert targets[0].name == "white shelf"


def test_size_ratio_blocks_merge():
    entries = [_entry("shelf", [0, 0, 0], extent=(0.1, 0.1, 0.1)),
               _entry("shelf", [0.05, 0, 0], extent=(2.0, 2.0, 2.0))]
    assert len(merge_entries(entries, CFG, "o")) == 2


def test_different_names_do_not_merge():
    entries = [_entry("shelf", [0, 0, 0]), _entry("desk", [0.05, 0, 0])]
    assert len(merge_entries(entries, CFG, "o")) == 2


def test_failed_lift_stays_singleton():
    entries = [dict(_entry("shelf", [0, 0, 0]), center=None,
                    position_confidence="failed"),
               _entry("shelf", [0.05, 0, 0])]
    targets = merge_entries(entries, CFG, "o")
    assert len(targets) == 2
    assert any(t.position_confidence == "failed" for t in targets)
    assert all(t.id.startswith("o") for t in targets)
