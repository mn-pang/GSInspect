import json
from pathlib import Path

import pytest

from gsinspect.agent import loop as loop_module
from gsinspect.agent.loop import _finalize_state, run_conversation
from gsinspect.agent.session import TargetSession
from gsinspect.report.glossary import load_glossary
from gsinspect.state import Budget, Finding
from gsinspect.tools.base import ToolContext
from gsinspect.vlm import VLMResponse


TARGET = {"id": "o01", "name": "cabinet", "kind": "object",
          "center": [0, 0, 0.5], "extent": [0.2, 0.2, 0.2]}


class FakeSceneState:
    def __init__(self, max_views=8, max_calls=12):
        self.budget = Budget(max_scene_api_calls=200)
        self.budget.add_target("o01", max_views=max_views,
                               max_api_calls=max_calls)
        self.findings = []
        self.queue = {"items": [{"id": "o01"}]}
        self.target_states = {}
        self.glossary = load_glossary({})
        self.scene = "synthetic"

    def remaining_queue_ids(self, current_id=None):
        return []


class ScriptedVLM:
    model = "fake"

    def __init__(self, calls):
        self.calls = list(calls)
        self.n = 0

    def chat(self, messages, *, schema=None, meta=None, tools=None,
             tool_choice=None):
        if self.n < len(self.calls):
            call = self.calls[self.n]
        else:
            call = self.calls[-1]
        self.n += 1
        return VLMResponse(
            text=call.get("text", ""), data=None, model="fake",
            usage={"total_tokens": 5}, latency_s=0.0,
            tool_calls=call.get("tool_calls", []), n_requests=1)


def _call(name, **arguments):
    return {"id": f"call_{name}", "name": name,
            "arguments": json.dumps(arguments, ensure_ascii=False)}


def _make_ctx(tmp_path, max_views=8, max_calls=12):
    state = FakeSceneState(max_views=max_views, max_calls=max_calls)
    session = TargetSession(target=TARGET,
                            budget=state.budget.target("o01"),
                            cfg={}, run_dir=Path(tmp_path),
                            out_dir=Path(tmp_path))
    ctx = ToolContext(
        scene="synthetic", cfg={"agent": {"max_rounds_per_target": 6}},
        renderer=None, freespace=None, targets={"o01": TARGET},
        run_dir=Path(tmp_path), out_dir=Path(tmp_path),
        scene_state=state, session=session)
    messages = [
        {"role": "system", "content": "system"},
        {"role": "user", "content": [{"type": "text", "text": "user"}]},
    ]
    return ctx, session, state, messages


def _install_dispatch(monkeypatch, session, state, *, error=False,
                      record_finding=False, spend_view=False):
    def fake_dispatch(ctx, name, arguments):
        if spend_view and name == "orbit":
            ctx.budget().reserve_views("o01", 1)
        if error:
            return {"ok": False, "error": {"code": "tool_error",
                                           "message": "boom"}}
        if name == "record_finding":
            state.findings.append(Finding(
                id="F001", target_id="o01", type="blur", severity="medium",
                location=[0, 0, 0.5], status="confirmed",
                evidence_views=["v1"], hypothesis="test", measurements=["m1"]))
            session.finding_ids.append("F001")
            return {"ok": True, "finding_id": "F001"}
        if name == "close_target":
            return {"ok": True, "verdict": arguments.get("verdict")}
        if name == "orbit":
            return {"ok": True, "views": [{"id": "v1"}]}
        return {"ok": True}

    monkeypatch.setattr(loop_module, "dispatch_tool", fake_dispatch)


def test_normal_pass_trajectory(monkeypatch, tmp_path):
    ctx, session, state, messages = _make_ctx(tmp_path)
    _install_dispatch(monkeypatch, session, state)
    vlm = ScriptedVLM([
        {"tool_calls": [_call("orbit", target_id="o01")]},
        {"tool_calls": [_call("close_target", target_id="o01",
                              verdict="pass", summary="no issue")]},
    ])
    run_conversation(ctx, session, messages, vlm, ctx.cfg)
    assert session.closed is True
    assert session.termination_reason == "close_target"
    final = _finalize_state(session, state, state.glossary)
    assert final.status == "pass"
    assert session.rounds == 2


def test_finding_trajectory_is_archived(monkeypatch, tmp_path):
    ctx, session, state, messages = _make_ctx(tmp_path)
    _install_dispatch(monkeypatch, session, state, record_finding=True)
    vlm = ScriptedVLM([
        {"tool_calls": [_call("orbit", target_id="o01")]},
        {"tool_calls": [_call("record_finding", target_id="o01",
                              type="blur")]},
        {"tool_calls": [_call("close_target", target_id="o01",
                              verdict="defect", summary="blurry")]},
    ])
    run_conversation(ctx, session, messages, vlm, ctx.cfg)
    final = _finalize_state(session, state, state.glossary)
    assert final.status == "defect"
    assert final.finding_ids == ["F001"]
    assert final.verdict == "defect"


def test_budget_exhausted_trajectory(monkeypatch, tmp_path):
    # One API call is available; the first response consumes it, so the loop
    # cannot issue a second model call.
    ctx, session, state, messages = _make_ctx(
        tmp_path, max_views=8, max_calls=1)
    _install_dispatch(monkeypatch, session, state)
    vlm = ScriptedVLM([
        {"tool_calls": [_call("orbit", target_id="o01")]},
    ])
    run_conversation(ctx, session, messages, vlm, ctx.cfg)
    assert session.termination_reason == "budget_exhausted"
    assert vlm.n == 1
    final = _finalize_state(session, state, state.glossary)
    assert final.status == "not_inspected"


def test_spent_view_budget_still_allows_close_target(monkeypatch, tmp_path):
    ctx, session, state, messages = _make_ctx(
        tmp_path, max_views=1, max_calls=5)
    _install_dispatch(monkeypatch, session, state, spend_view=True)
    vlm = ScriptedVLM([
        {"tool_calls": [_call("orbit", target_id="o01")]},
        {"tool_calls": [_call("close_target", target_id="o01",
                              verdict="pass", summary="checked the views within budget")]},
    ])
    run_conversation(ctx, session, messages, vlm, ctx.cfg)
    assert session.closed is True
    assert session.verdict == "pass"
    final = _finalize_state(session, state, state.glossary)
    assert final.status == "pass"


def test_consecutive_tool_errors_stop_the_loop(monkeypatch, tmp_path):
    ctx, session, state, messages = _make_ctx(tmp_path)
    _install_dispatch(monkeypatch, session, state, error=True)
    vlm = ScriptedVLM([
        {"tool_calls": [_call("orbit", target_id="o01")]},
        {"tool_calls": [_call("orbit", target_id="o01")]},
    ])
    run_conversation(ctx, session, messages, vlm, ctx.cfg)
    assert session.termination_reason == "consecutive_errors"
    assert vlm.n == 2
    final = _finalize_state(session, state, state.glossary)
    assert final.status == "error"


def test_max_rounds_stops_the_loop(monkeypatch, tmp_path):
    ctx, session, state, messages = _make_ctx(
        tmp_path, max_views=20, max_calls=20)
    _install_dispatch(monkeypatch, session, state)
    vlm = ScriptedVLM([
        {"tool_calls": [_call("orbit", target_id="o01")]},
    ])
    run_conversation(ctx, session, messages, vlm, ctx.cfg)
    assert session.termination_reason == "max_rounds"
    assert vlm.n == 6
    final = _finalize_state(session, state, state.glossary)
    assert final.status == "not_inspected"


def test_two_no_tool_call_rounds_stop_the_loop(monkeypatch, tmp_path):
    ctx, session, state, messages = _make_ctx(tmp_path)
    _install_dispatch(monkeypatch, session, state)
    vlm = ScriptedVLM([{"text": "I am just saying something"}])
    run_conversation(ctx, session, messages, vlm, ctx.cfg)
    assert session.termination_reason == "no_tool_call"
    assert vlm.n == 2
    final = _finalize_state(session, state, state.glossary)
    assert final.status == "error"


def test_unobserved_region_finding_is_not_counted_as_defect(tmp_path):
    ctx, session, state, _messages = _make_ctx(tmp_path)
    state.findings.append(Finding(
        id="F009", target_id="o01", type="suspected_unobserved_region", severity="medium",
        location=[0, 0, 0.5], status="confirmed",
        evidence_views=["v1"], hypothesis="capture did not cover this area", measurements=["m01"]))
    session.finding_ids.append("F009")
    final = _finalize_state(session, state, state.glossary)
    assert final.status == "suspected"


def test_evidence_rejection_then_suspected_is_archived(monkeypatch, tmp_path):
    ctx, session, state, messages = _make_ctx(tmp_path)

    def fake_dispatch(ctx, name, arguments):
        if name == "record_finding":
            if arguments.get("status") == "confirmed":
                return {"ok": False, "error": {
                    "code": "evidence_not_supported",
                    "required_flags": ["multi_layer"],
                    "current_flags": {"m01": []}}}
            state.findings.append(Finding(
                id="F001", target_id="o01", type="blur", severity="medium",
                location=[0, 0, 0.5], status="suspected",
                evidence_views=["v1"], hypothesis="test", measurements=[]))
            session.finding_ids.append("F001")
            return {"ok": True, "finding_id": "F001"}
        if name == "close_target":
            return {"ok": True, "verdict": arguments.get("verdict")}
        return {"ok": True}

    monkeypatch.setattr(loop_module, "dispatch_tool", fake_dispatch)
    vlm = ScriptedVLM([
        {"tool_calls": [_call("record_finding", target_id="o01",
                              status="confirmed")]},
        {"tool_calls": [_call("record_finding", target_id="o01",
                              status="suspected")]},
        {"tool_calls": [_call("close_target", target_id="o01",
                              verdict="suspected", summary="changed to suspected")]},
    ])
    run_conversation(ctx, session, messages, vlm, ctx.cfg)
    final = _finalize_state(session, state, state.glossary)
    assert final.status == "suspected"
    assert final.finding_ids == ["F001"]
    assert any(
        event.get("role") == "tool"
        and (event.get("result") or {}).get("error", {}).get("code")
        == "evidence_not_supported"
        for event in session.events)


def test_states_are_archived_to_target_states_json(monkeypatch, tmp_path):
    from gsinspect.agent.loop import _write_target_states
    from gsinspect.state import TargetState

    class StateDoc:
        scene = "synthetic"
        out_dir = Path(tmp_path)
        target_states = {
            "o01": TargetState(target_id="o01", name="cabinet",
                               status="pass", verdict="pass",
                               termination_reason="close_target"),
            "o02": TargetState(target_id="o02", name="chair",
                               status="error",
                               termination_reason="api_error"),
        }

    _write_target_states(StateDoc())
    doc = json.loads((Path(tmp_path) / "target_states.json").read_text())
    assert doc["scene"] == "synthetic"
    assert [state["status"] for state in doc["states"]] == ["pass", "error"]
    assert doc["states"][0]["verdict"] == "pass"
