from gsinspect.agent.queue import build_queue


CFG = {
    "consolidate": {"family_cap": 3},
    "queue": {"max_objects": 4, "coverage_bonus": 0.10,
              "min_views_for_bonus": 2,
              "force_include_surfaces": True,
              "force_include_regions": True},
    "agent": {"max_views_per_target": 8, "max_api_calls_per_target": 12,
              "max_scene_api_calls": 400},
}


def _target(target_id, name, kind="object", family="", seen=(), total=0.0):
    return {
        "id": target_id, "kind": kind, "name": name,
        "family": family, "center": [0, 0, 0.5], "extent": [0.1, 0.1, 0.1],
        "seen_in": list(seen), "risk": {"total": total},
    }


def _inventory():
    return {"scene": "synthetic", "targets": [
        _target("o01", "chair", family="chair", seen=("v1",), total=0.9),
        _target("o02", "wood chair", family="chair", seen=("v1", "v2"), total=0.8),
        _target("o03", "dining chair", family="chair", seen=("v1",), total=0.7),
        _target("o04", "stool", family="chair", seen=("v1",), total=0.65),
        _target("o05", "table", family="table", seen=("v1", "v2"), total=0.5),
        _target("r01", "blurry region", kind="region", total=0.75),
        _target("floor", "floor", kind="surface", total=0.0),
    ]}


def _risk_table():
    return {"rows": [
        {"id": "old1", "total": 0.5},
        {"id": "old2", "total": 0.9},
        {"id": "old3", "total": 0.8},
        {"id": "old4", "total": 0.7},
        {"id": "old5", "total": 0.65},
        {"id": "old6", "total": 0.5},
        {"id": "r01", "total": 0.75},
    ]}


def _map():
    return {"map": {
        "old1": "o01", "old2": "o01", "old3": "o02",
        "old4": "o03", "old5": "o04", "old6": "o05",
        "r01": "r01", "floor": "floor",
    }}


def test_risk_sorting_coverage_bonus_and_forced_targets():
    queue = build_queue(_inventory(), _risk_table(), _map(), CFG)
    ids = [item["id"] for item in queue["items"]]
    # o01 takes the max fragment risk 0.9; o05 gets the coverage bonus.
    assert queue["items"][0]["id"] == "o01"
    assert "coverage_bonus" in queue["items"][0]["score"]
    o05 = [item for item in queue["items"] if item["id"] == "o05"][0]
    assert abs(o05["score"]["coverage_bonus"] - 0.10) < 1e-9
    assert abs(o05["adjusted_score"] - 0.60) < 1e-9
    assert "r01" in ids and "floor" in ids
    assert queue["counts"]["regions_selected"] == 1
    assert queue["counts"]["surfaces_selected"] == 1


def test_family_cap_skips_fourth_same_family_object():
    queue = build_queue(_inventory(), _risk_table(), _map(), CFG)
    selected_families = [item["family"] for item in queue["items"]
                         if item["kind"] == "object"]
    assert selected_families.count("chair") == 3
    excluded = {item["id"]: item for item in queue["excluded"]}
    assert excluded["o04"]["reason"] == "family_cap_skip"
    assert queue["counts"]["family_cap_skipped"] == 1


def test_queue_is_deterministic():
    first = build_queue(_inventory(), _risk_table(), _map(), CFG)
    second = build_queue(_inventory(), _risk_table(), _map(), CFG)
    assert first == second


def test_must_check_adds_semantic_targets_outside_topk():
    cfg = {
        "consolidate": {"family_cap": 3},
        "queue": {"max_objects": 2, "coverage_bonus": 0.0,
                  "min_views_for_bonus": 2,
                  "force_include_surfaces": True,
                  "force_include_regions": True,
                  "must_check": {"names": ["door", "dining table"], "per_family": 1,
                                 "max_extra": 2}},
        "agent": {"max_views_per_target": 8, "max_api_calls_per_target": 12,
                  "max_scene_api_calls": 400},
    }
    inventory = {"scene": "synthetic", "targets": [
        _target("o01", "white door", seen=("v1",), total=0.1),
        _target("o02", "metal door latch", seen=("v1", "v2"), total=0.2),
        _target("o03", "dining table", seen=("v1",), total=0.05),
        _target("o04", "nightstand", seen=("v1", "v2"), total=0.3),
        _target("o05", "cabinet", seen=("v1",), total=0.4),
    ]}
    risk = {"rows": [{"id": name, "total": score}
                     for name, score in [("o01", 0.1), ("o02", 0.2),
                                         ("o03", 0.05), ("o04", 0.3),
                                         ("o05", 0.4)]]}
    mapping = {"map": {name: name for name in
                       ["o01", "o02", "o03", "o04", "o05"]}}
    queue = build_queue(inventory, risk, mapping, cfg)
    ids = [item["id"] for item in queue["items"]]
    assert "o01" in ids
    assert "o03" in ids
    assert "o02" not in ids
    assert queue["counts"]["must_check_selected"] == 2
    for item in queue["items"]:
        if item["id"] in ("o01", "o03"):
            assert "must_check" in item["reasons"]
