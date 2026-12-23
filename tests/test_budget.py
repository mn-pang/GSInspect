from gsinspect.state import Budget, TargetBudget


def _budget():
    budget = Budget(max_scene_api_calls=10)
    budget.add_target("o01", max_views=3, max_api_calls=4)
    budget.add_target("o02", max_views=2, max_api_calls=2)
    return budget


def test_view_and_call_reservations_are_exact():
    budget = _budget()
    assert budget.remaining_views("o01") == 3
    assert budget.reserve_views("o01", 2) is True
    assert budget.remaining_views("o01") == 1
    assert budget.reserve_views("o01", 2) is False
    assert budget.remaining_views("o01") == 1
    assert budget.reserve_calls("o01", 3) is True
    assert budget.scene_api_calls_used == 3
    assert budget.remaining_calls("o01") == 1
    assert budget.reserve_calls("o01", 2) is False
    assert budget.scene_api_calls_used == 3


def test_scene_limit_applies_across_targets():
    budget = _budget()
    assert budget.reserve_calls("o01", 4) is True
    assert budget.scene_api_calls_used == 4
    assert budget.reserve_calls("o02", 2) is True
    assert budget.scene_api_calls_used == 6
    assert budget.reserve_calls("o02", 2) is False  # target budget remains 0
    assert budget.reserve_calls("o01", 5) is False  # scene limit 10 not enough
    assert budget.scene_api_calls_used == 6


def test_verify_calls_are_tracked_separately():
    budget = _budget()
    assert budget.reserve_calls("o01", 2, verify=True) is True
    entry = budget.target("o01")
    assert entry.verify_calls_used == 2
    assert entry.api_calls_used == 2
    assert budget.totals()["verify_calls"] == 2


def test_serialisation_round_trip():
    budget = _budget()
    budget.reserve_views("o01", 1)
    budget.reserve_calls("o02", 1, verify=True)
    doc = budget.to_dict()
    restored = Budget.from_dict(doc)
    assert restored.max_scene_api_calls == 10
    assert restored.scene_api_calls_used == 1
    assert restored.target("o01").views_used == 1
    assert restored.target("o02").verify_calls_used == 1
    assert TargetBudget.from_dict(doc["targets"]["o01"]).remaining_views == 2
