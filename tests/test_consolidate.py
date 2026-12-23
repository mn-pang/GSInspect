import copy

from gsinspect.inventory.consolidate import (aabb_iou, consolidate_inventory,
                                             family_name, normalise_name)


CFG = {
    "consolidate": {
        "name_prefix_strip": ["white", "black", "small"],
        "name_suffix_strip": ["chair", "seat", "stool"],
        "merge_distance_h": 0.25,
        "merge_size_ratio": [0.4, 2.5],
        "merge_aabb_iou": 0.2,
    }
}


def _target(target_id, name, center, extent=(0.1, 0.1, 0.1),
            seen=("v1",), kind="object"):
    return {
        "id": target_id, "kind": kind, "name": name,
        "center": list(center), "extent": list(extent),
        "tags": [], "seen_in": list(seen), "risk": {},
        "position_confidence": "high", "observations": [], "anomaly": [],
        "plane": None,
    }


def _inventory(*targets):
    return {"scene": "synthetic", "counts": {}, "stats": {},
            "targets": list(targets)}


def test_same_name_nearby_merges_and_map_is_total():
    inventory = _inventory(
        _target("o01", "white chair", (0.0, 0.0, 0.3), seen=("v1", "v2")),
        _target("o02", "chair", (0.05, 0.0, 0.3), seen=("v3",)),
        _target("o03", "wood chair", (1.0, 1.0, 0.3)),
    )
    merged, map_doc = consolidate_inventory(inventory, CFG)
    objects = [target for target in merged["targets"]
               if target["kind"] == "object"]
    assert len(objects) == 2
    first = map_doc["map"]["o01"]
    assert map_doc["map"]["o02"] == first
    assert map_doc["map"]["o03"] != first
    assert set(map_doc["map"]) == {"o01", "o02", "o03"}
    assert len({item["new_id"] for item in map_doc["groups"]}) == 2
    merged_target = [target for target in objects if target["id"] == first][0]
    assert set(merged_target["seen_in"]) == {"v1", "v2", "v3"}
    assert {alias["id"] for alias in merged_target["aliases"]} == {"o01", "o02"}


def test_far_same_name_does_not_merge():
    inventory = _inventory(
        _target("o01", "rug", (0.0, 0.0, 0.0)),
        _target("o02", "rug", (1.0, 0.0, 0.0)),
    )
    merged, map_doc = consolidate_inventory(inventory, CFG)
    assert merged["counts"]["objects_after_consolidate"] == 2
    assert map_doc["map"]["o01"] != map_doc["map"]["o02"]


def test_overlapping_boxes_with_different_names_do_not_merge():
    inventory = _inventory(
        _target("o01", "dining table", (0.0, 0.0, 0.4), extent=(0.5, 0.5, 0.3)),
        _target("o02", "desk", (0.02, 0.0, 0.4), extent=(0.5, 0.5, 0.3)),
    )
    merged, _ = consolidate_inventory(inventory, CFG)
    assert merged["counts"]["objects_after_consolidate"] == 2


def test_size_ratio_prevents_merge():
    inventory = _inventory(
        _target("o01", "cabinet", (0.0, 0.0, 0.3), extent=(0.1, 0.1, 0.1)),
        _target("o02", "cabinet", (0.05, 0.0, 0.3), extent=(1.0, 1.0, 1.0)),
    )
    merged, _ = consolidate_inventory(inventory, CFG)
    assert merged["counts"]["objects_after_consolidate"] == 2


def test_family_names_cover_synonyms_and_prefixes():
    assert normalise_name("white small chair", CFG["consolidate"]) == "chair"
    assert family_name("wood chair", CFG["consolidate"]) == "chair"
    assert family_name("white chair", CFG["consolidate"]) == "chair"
    assert family_name("dining chair", CFG["consolidate"]) == "chair"
    assert family_name("seat", CFG["consolidate"]) == "chair"
    assert family_name("stool", CFG["consolidate"]) == "stool"
    assert family_name("dining table", CFG["consolidate"]) == "diningtable"


def test_union_extent_and_surfaces_untouched():
    inventory = _inventory(
        _target("o01", "cardboard box", (0.0, 0.0, 0.3), extent=(0.2, 0.2, 0.2)),
        _target("o02", "cardboard box", (0.15, 0.0, 0.3), extent=(0.2, 0.2, 0.2)),
        _target("w01", "wall", (0.5, 0.0, 0.5), kind="surface"),
    )
    merged, map_doc = consolidate_inventory(inventory, CFG)
    boxes = [target for target in merged["targets"]
             if target["name"] == "cardboard box"]
    assert len(boxes) == 1
    extent = boxes[0]["extent"]
    assert abs(extent[0] - 0.35) < 1e-9  # union of [-0.1,0.1] and [0.05,0.25]
    surface = [target for target in merged["targets"]
               if target["id"] == "w01"][0]
    assert surface["kind"] == "surface"
    assert map_doc["map"]["w01"] == "w01"
    assert "family" in surface


def test_consolidation_is_deterministic():
    inventory = _inventory(
        _target("o01", "white chair", (0.0, 0.0, 0.3)),
        _target("o02", "chair", (0.05, 0.0, 0.3)),
        _target("o03", "wood chair", (1.0, 1.0, 0.3)),
    )
    first, first_map = consolidate_inventory(inventory, CFG)
    second, second_map = consolidate_inventory(inventory, CFG)
    assert first == second
    assert first_map == second_map


def test_aabb_iou_basic():
    a = (_target("o01", "x", (0, 0, 0), (1, 1, 1)),)
    from gsinspect.inventory.consolidate import _aabb
    box_a = _aabb(a[0])
    assert aabb_iou(box_a, box_a) == 1.0
    shifted = copy.deepcopy(a[0])
    shifted["center"] = [3, 0, 0]
    assert aabb_iou(box_a, _aabb(shifted)) == 0.0
