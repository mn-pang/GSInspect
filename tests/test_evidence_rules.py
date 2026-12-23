from gsinspect.evidence import (check_confirmed, load_evidence_rules,
                                measurement_flags)


class Session:
    def __init__(self, measurements):
        self.measurements = measurements


def _session(flags):
    return Session({"m01": {"id": "m01", "tool": "x",
                            "data": {"flags": flags}}})


def test_every_type_requires_its_supported_flags():
    rules = load_evidence_rules({})
    assert rules["version"]
    for defect_type, allowed in rules["types"].items():
        supported = _session(allowed) if allowed else _session(["unrelated"])
        ok, extra = check_confirmed(supported, defect_type, ["m01"], rules)
        if allowed:
            assert ok, defect_type
        else:
            assert not ok
            assert extra["required_flags"] == []
    unsupported = _session(["unrelated"])
    for defect_type, allowed in rules["types"].items():
        if not allowed:
            continue
        ok, extra = check_confirmed(unsupported, defect_type, ["m01"], rules)
        assert not ok
        assert extra["required_flags"] == allowed


def test_measurement_flags_reads_dict_and_list():
    assert measurement_flags({"data": {"flags": ["a", "b"]}}) == ["a", "b"]
    assert measurement_flags({"data": {"flags": {"a": True, "b": False}}}) == ["a"]
