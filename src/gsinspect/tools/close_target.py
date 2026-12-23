"""``close_target`` tool: end one target's inspection session."""

from __future__ import annotations

from typing import Any

from .base import ToolContext, tool_error

CLOSE_TARGET_SCHEMA = {
    "name": "close_target",
    "description": ("End the inspection of the current target. verdict is one of "
                    "pass / defect / suspected / unreachable / error; summary is "
                    "one or two English sentences. Returns remaining budget and "
                    "the next targets in the queue."),
    "parameters": {
        "type": "object",
        "properties": {
            "target_id": {"type": "string"},
            "verdict": {"type": "string",
                        "enum": ["pass", "defect", "suspected",
                                 "unreachable", "error"]},
            "summary": {"type": "string", "description": "English summary"},
        },
        "required": ["target_id", "verdict", "summary"],
    },
}


def close_target(ctx: ToolContext, target_id: str, verdict: str,
                 summary: str) -> dict[str, Any]:
    if ctx.scene_state is None or ctx.session is None:
        return tool_error("no_session", "close_target requires an active inspection session")
    session = ctx.session
    if str(target_id) != session.target_id:
        return tool_error("wrong_target",
                          f"this session can only close {session.target_id}, "
                          f"got {target_id!r}")
    if verdict not in {"pass", "defect", "suspected", "unreachable", "error"}:
        return tool_error("invalid_verdict",
                          f"invalid verdict {verdict!r}",
                          allowed=["pass", "defect", "suspected",
                                   "unreachable", "error"])
    session.closed = True
    session.verdict = verdict
    session.summary = str(summary).strip()
    session.termination_reason = "close_target"
    warning = None
    if verdict == "pass" and session.finding_ids:
        warning = ("findings were registered but the target closed as pass; "
                   "the report will classify it by the actual finding statuses.")
    return {
        "ok": True,
        "target_id": session.target_id,
        "verdict": verdict,
        "summary": session.summary,
        "finding_ids": list(session.finding_ids),
        "remaining_views": ctx.budget().remaining_views(session.target_id),
        "remaining_calls": ctx.budget().remaining_calls(session.target_id),
        "next_targets": ctx.scene_state.remaining_queue_ids(session.target_id),
        "warning": warning,
        "message": "Inspection closed.",
    }
