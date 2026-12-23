"""Per-target agent loop and scene orchestration."""

from __future__ import annotations

import copy
import json
import logging
import shutil
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from ..config import dump_config
from ..inventory.consolidate import consolidate_inventory
from ..naming import safe_filename_component
from ..inventory.prompt import image_data_url
from ..report.glossary import load_glossary
from ..state import (Budget, Finding, TargetState, read_inventory, write_json)
from ..tools import ToolContext, dispatch_tool, openai_tools, tool_error
from ..vlm import DeepSeekVLM
from .prompts import build_target_messages, load_agent_prompts
from .queue import build_queue
from .session import SceneState, TargetSession, build_budget

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _add_usage(dst: dict[str, Any], src: dict[str, Any]) -> None:
    for key, value in (src or {}).items():
        if value is None:
            continue
        if isinstance(value, dict):
            dst.setdefault(key, {})
            if isinstance(dst[key], dict):
                _add_usage(dst[key], value)
        elif isinstance(value, (int, float)) and not isinstance(value, bool):
            dst[key] = dst.get(key, 0) + value


def _charge_calls(budget: Budget, target_id: str, count: int) -> None:
    """Reserve calls; if the model overshoots, record the truth anyway."""
    count = int(count)
    if count <= 0:
        return
    if not budget.reserve_calls(target_id, count):
        entry = budget.target(target_id)
        entry.api_calls_used += count
        budget.scene_api_calls_used += count


def _collect_images(result: dict[str, Any]) -> list[tuple[str, str]]:
    """Return ``(relative_path, caption)`` pairs from a tool result."""
    pairs: list[tuple[str, str]] = []
    seen: set[str] = set()

    def add(path: Any, caption: str) -> None:
        if not path:
            return
        text = str(path)
        if text in seen:
            return
        seen.add(text)
        pairs.append((text, caption))

    for view in result.get("views", []) or []:
        if isinstance(view, dict):
            add(view.get("image"), str(view.get("id", "view")))
    view = result.get("view")
    if isinstance(view, dict):
        add(view.get("image"), str(view.get("id", "view")))
    view_full = result.get("view_full")
    if isinstance(view_full, dict):
        add(view_full.get("image"), str(view_full.get("id", "view")))
    for image in result.get("images", []) or []:
        if isinstance(image, dict):
            add(image.get("path") or image.get("image"),
                str(image.get("caption", "image")))
        else:
            add(image, "image")
    return pairs


def _tool_message(tool_call_id: str, result: dict[str, Any],
                  run_dir: Path, hint: str | None = None) -> dict[str, Any]:
    message = str(result.get("message", "")).strip()
    text = json.dumps(result, ensure_ascii=False)
    if message:
        text = message + "\n" + text
    if hint:
        text = hint + "\n" + text
    content: list[dict[str, Any]] = [{"type": "text", "text": text}]
    for path, caption in _collect_images(result):
        full = Path(path)
        if not full.is_absolute():
            full = run_dir / full
        if not full.exists():
            continue
        content.append({"type": "text", "text": f"Image: {caption}"})
        content.append({"type": "image_url",
                        "image_url": {"url": image_data_url(full)}})
    return {"role": "tool", "tool_call_id": tool_call_id, "content": content}


def _assistant_message(response) -> dict[str, Any]:
    message: dict[str, Any] = {
        "role": "assistant",
        "content": response.text or "",
    }
    if response.tool_calls:
        message["tool_calls"] = [{
            "id": call["id"],
            "type": "function",
            "function": {
                "name": call["name"],
                "arguments": call["arguments"],
            },
        } for call in response.tool_calls]
    return message


def _round_hint(budget: Budget, target_id: str, round_index: int,
                max_rounds: int) -> str:
    remaining_rounds = max(0, max_rounds - round_index - 1)
    remaining_views = budget.remaining_views(target_id)
    remaining_calls = budget.remaining_calls(target_id)
    hint = (f"[Progress] completed round {round_index + 1}/{max_rounds}; "
            f"remaining rounds {remaining_rounds}, remaining views {remaining_views}, "
            f"remaining calls {remaining_calls}.")
    if remaining_views <= 0:
        hint += " View budget is exhausted; do not request more renders. Call record_finding or close_target directly."
    elif remaining_rounds <= 2:
        hint += " Few rounds remain; call close_target now if you already know the answer."
    return hint


def _initial_events(session: TargetSession, messages: list[dict[str, Any]],
                    image_refs: list[dict[str, str]]) -> None:
    system = messages[0]["content"]
    user_content = messages[1]["content"]
    text_parts = [part.get("text", "") for part in user_content
                  if part.get("type") == "text"]
    session.events.append({"role": "system", "text": system})
    session.events.append({"role": "user", "text": "\n".join(text_parts),
                           "images": image_refs})


# ---------------------------------------------------------------------------
# Conversation loop
# ---------------------------------------------------------------------------


def run_conversation(ctx: ToolContext, session: TargetSession,
                     messages: list[dict[str, Any]], vlm: Any,
                     cfg: dict[str, Any]) -> None:
    """Drive one target's tool-calling conversation to a stop condition."""
    agent_cfg = cfg.get("agent", {})
    max_rounds = int(agent_cfg.get("max_rounds_per_target", 6))
    budget = ctx.budget()
    scene_state = ctx.scene_state
    target_id = session.target_id
    tools = openai_tools()

    for round_index in range(max_rounds):
        if session.closed:
            break
        # A spent view budget does not end the conversation by itself: the
        # agent must still be able to register findings from the views it has
        # and close the target.  Rendering tools return structured budget
        # errors once no views remain.
        if (budget.remaining_calls(target_id) <= 0
                or budget.remaining_scene_calls <= 0):
            session.termination_reason = "budget_exhausted"
            session.events.append({"role": "control", "round": round_index,
                                   "text": "Call budget exhausted; script terminated the conversation"})
            break

        try:
            response = vlm.chat(
                messages, tools=tools,
                meta=f"agent/{ctx.scene}/{target_id}/r{round_index}")
        except Exception as exc:
            session.termination_reason = "api_error"
            session.events.append({
                "role": "control", "round": round_index,
                "text": f"VLM call failed: {type(exc).__name__}: {exc}",
            })
            log.exception("target %s: VLM call failed", target_id)
            break

        _charge_calls(budget, target_id, int(response.n_requests))
        _add_usage(session.usage, response.usage or {})
        session.model = session.model or response.model
        session.rounds = round_index + 1

        assistant = _assistant_message(response)
        messages.append(assistant)
        session.events.append({
            "role": "assistant",
            "round": round_index,
            "text": response.text or "",
            "reasoning": response.reasoning,
            "tool_calls": response.tool_calls,
        })

        hint = _round_hint(budget, target_id, round_index, max_rounds)
        if not response.tool_calls:
            session.consecutive_error_rounds += 1
            nudge = (hint + " You did not call a tool. Call one tool as instructed "
                     "by the system prompt (for example orbit or close_target); "
                     "do not output text only.")
            messages.append({"role": "user", "content": nudge})
            session.events.append({"role": "control", "round": round_index,
                                   "text": nudge})
            if session.consecutive_error_rounds >= 2:
                session.termination_reason = "no_tool_call"
                break
            continue

        round_error = False
        for call in response.tool_calls:
            name = str(call.get("name", ""))
            try:
                arguments = json.loads(call.get("arguments") or "{}")
            except json.JSONDecodeError as exc:
                arguments = None
                result = tool_error("invalid_arguments",
                                    f"tool arguments are not valid JSON: {exc}")
            if arguments is not None:
                result = dispatch_tool(ctx, name, arguments)
            session.tool_counts[name] = session.tool_counts.get(name, 0) + 1
            if not result.get("ok", False):
                round_error = True
            tool_message = _tool_message(str(call.get("id", "")), result,
                                         Path(ctx.run_dir), hint=hint)
            messages.append(tool_message)
            session.events.append({
                "role": "tool",
                "round": round_index,
                "name": name,
                "arguments": arguments,
                "ok": bool(result.get("ok", False)),
                "result": result,
                "hint": hint,
                "images": [path for path, _caption in _collect_images(result)],
            })
            if result.get("ok") and name == "close_target":
                session.closed = True
                if isinstance(arguments, dict):
                    session.verdict = arguments.get("verdict")
                    session.summary = str(arguments.get("summary", "")).strip()
        session.consecutive_error_rounds = (
            session.consecutive_error_rounds + 1 if round_error else 0)
        if session.consecutive_error_rounds >= 2:
            session.termination_reason = "consecutive_errors"
            break
        if session.closed:
            break
    else:
        session.termination_reason = "max_rounds"

    if session.closed:
        session.termination_reason = "close_target"


def _finalize_state(session: TargetSession, scene_state: SceneState,
                    glossary: dict[str, Any]) -> TargetState:
    findings = [finding for finding in scene_state.findings
                if finding.id in session.finding_ids]
    # "suspected_unobserved_region" is reported but explicitly not counted as a defect.
    confirmed = [finding for finding in findings
                 if finding.status == "confirmed"
                 and finding.type != "suspected_unobserved_region"]
    suspected = [finding for finding in findings
                 if finding.status == "suspected"
                 or finding.type == "suspected_unobserved_region"]
    verdict_status = glossary.get("verdict_status", {})
    if confirmed:
        status = "defect"
    elif suspected:
        status = "suspected"
    elif session.closed:
        if session.verdict in ("defect", "suspected"):
            status = "suspected"
        else:
            status = verdict_status.get(str(session.verdict), "not_inspected")
    elif session.termination_reason in ("api_error", "consecutive_errors",
                                        "no_tool_call"):
        status = "error"
    else:
        status = "not_inspected"
    entry = scene_state.budget.target(session.target_id)
    return TargetState(
        target_id=session.target_id,
        name=str(session.target.get("name", "")),
        kind=str(session.target.get("kind", "")),
        status=status,
        verdict=session.verdict,
        termination_reason=session.termination_reason,
        finding_ids=list(session.finding_ids),
        directions_checked=list(session.directions),
        views_used=int(entry.views_used),
        api_calls_used=int(entry.api_calls_used),
        summary=session.summary,
    )


def _write_target_log(scene_state: SceneState, session: TargetSession) -> None:
    log_dir = Path(scene_state.out_dir) / "target_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    doc = {
        "scene": scene_state.scene,
        "target": {
            "id": session.target_id,
            "name": session.target.get("name"),
            "kind": session.target.get("kind"),
            "family": session.target.get("family", ""),
            "center": session.target.get("center"),
            "extent": session.target.get("extent"),
        },
        "model": session.model,
        "rounds": session.rounds,
        "termination_reason": session.termination_reason,
        "verdict": session.verdict,
        "summary": session.summary,
        "finding_ids": list(session.finding_ids),
        "directions_checked": list(session.directions),
        "tool_counts": dict(sorted(session.tool_counts.items())),
        "usage": session.usage,
        "budget": scene_state.budget.target(session.target_id).to_dict(),
        "started_at": session.started_at,
        "elapsed_s": session.elapsed_s,
        "events": session.events,
    }
    write_json(log_dir / f"{safe_filename_component(session.target_id)}.json",
               doc)


def _write_target_states(scene_state: SceneState) -> None:
    states = [scene_state.target_states[target_id].to_dict()
              for target_id in scene_state.target_states]
    write_json(Path(scene_state.out_dir) / "target_states.json", {
        "scene": scene_state.scene,
        "states": states,
    })


# ---------------------------------------------------------------------------
# Scene orchestration
# ---------------------------------------------------------------------------


def _load_freespace(run_dir: Path):
    from ..scene.freespace import FreeSpace
    data = np.load(run_dir / "00_normalize" / "occupancy.npz")
    return FreeSpace(
        free=data["free"], outline=data["outline"],
        obstacles=data["obstacles"],
        discarded_cells=int(data["discarded_cells"]),
        origin=data["origin"], voxel_size=float(data["voxel_size"]))


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _reset_outputs(out_dir: Path) -> None:
    """Clear agent-produced files before a full scene run.

    Debug runs with ``--targets`` keep previous results so that a single
    target can be replayed without losing the rest of the scene.
    """
    for name in ("views.json", "findings.json", "target_states.json",
                 "budget.json", "run_summary.json"):
        path = out_dir / name
        if path.exists():
            path.unlink()
    log_dir = out_dir / "target_logs"
    if log_dir.exists():
        for path in log_dir.glob("*.json"):
            path.unlink()
    views_dir = out_dir / "views"
    if views_dir.exists():
        shutil.rmtree(views_dir)
    views_dir.mkdir(parents=True, exist_ok=True)


def run_agent_scene(run_dir: str | Path, cfg: dict[str, Any], *,
                    no_cache: bool = False,
                    target_filter: list[str] | None = None,
                    max_objects: int | None = None,
                    vlm: Any = None) -> dict[str, Any]:
    """Run consolidate -> queue -> per-target inspections for one scene."""
    run_dir = Path(run_dir).resolve()
    scene = str(cfg["scene"])
    out_dir = run_dir / "04_agent"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "target_logs").mkdir(exist_ok=True)
    (out_dir / "views").mkdir(exist_ok=True)
    (out_dir / "vlm_calls").mkdir(exist_ok=True)
    dump_config(cfg, out_dir / "config_snapshot.yaml")
    from ..env import write_env_snapshot
    write_env_snapshot(out_dir / "env_snapshot.json", cfg)
    if not target_filter:
        _reset_outputs(out_dir)

    started = time.time()
    survey = json.loads((run_dir / "01_survey" / "views.json").read_text(
        encoding="utf-8"))
    survey_by_id = {str(view["id"]): view for view in survey}

    inventory = read_inventory(run_dir / "02_inventory" / "inventory.json")
    risk_table = json.loads((run_dir / "02_inventory" / "risk_table.json")
                            .read_text(encoding="utf-8"))
    merged, consolidate_map = consolidate_inventory(inventory, cfg)
    write_json(out_dir / "inventory_merged.json", merged)
    write_json(out_dir / "consolidate_map.json", consolidate_map)

    queue_cfg = copy.deepcopy(cfg)
    if max_objects is not None:
        queue_cfg.setdefault("queue", {})["max_objects"] = int(max_objects)
    queue = build_queue(merged, risk_table, consolidate_map, queue_cfg)
    write_json(out_dir / "queue.json", queue)

    targets = {str(target.get("id")): target
               for target in merged.get("targets", [])}
    budget = build_budget(cfg, queue)
    if target_filter and (out_dir / "budget.json").exists():
        existing_budget = Budget.from_dict(
            json.loads((out_dir / "budget.json").read_text(encoding="utf-8")))
        for target_id, entry in existing_budget.targets.items():
            budget.targets[target_id] = entry
        budget.scene_api_calls_used = max(
            budget.scene_api_calls_used,
            existing_budget.scene_api_calls_used)
    glossary = load_glossary(cfg)
    system_prompt, target_prompt = load_agent_prompts(cfg)

    if vlm is None:
        vlm_cfg = dict(cfg.get("vlm", {}))
        agent_cfg = cfg.get("agent", {})
        vlm_cfg["model"] = agent_cfg.get("model", vlm_cfg.get("model"))
        vlm_cfg["temperature"] = agent_cfg.get(
            "temperature", vlm_cfg.get("temperature", 0))
        vlm = DeepSeekVLM(vlm_cfg, call_log_dir=out_dir / "vlm_calls",
                          use_cache=not no_cache)
    write_env_snapshot(out_dir / "env_snapshot.json", cfg, vlm=vlm)

    # Load the renderer only after the queue is built, so debug runs that
    # fail on config do not pay the ply-loading cost.
    from ..render.renderer import Renderer
    from ..scene.frame import Frame
    from ..scene.ply import read_ply
    frame_doc = json.loads((run_dir / "00_normalize" / "frame.json").read_text(
        encoding="utf-8"))
    frame = Frame.from_dict(frame_doc["frame"])
    cloud = read_ply(cfg["ply"])
    renderer = Renderer(cloud, frame, cfg["render"])
    freespace = _load_freespace(run_dir)

    scene_state = SceneState(
        scene=scene, cfg=cfg, run_dir=run_dir, out_dir=out_dir,
        targets=targets, queue=queue, budget=budget, vlm=vlm,
        cloud=cloud, frame=frame, renderer=renderer, freespace=freespace,
        glossary=glossary)
    scene_state.persist_views()
    scene_state.persist_findings()
    scene_state.persist_budget()

    if target_filter:
        requested = [str(value) for value in target_filter]
        missing = [value for value in requested if value not in targets]
        if missing:
            raise ValueError(f"unknown targets for --targets: {missing}")
        run_ids = requested
    else:
        run_ids = [str(item["id"]) for item in queue.get("items", [])]

    for item in queue.get("items", []):
        target_id = str(item["id"])
        if target_id not in budget.targets:
            budget.add_target(
                target_id,
                int(item.get("initial_budget", {}).get(
                    "max_views", cfg["agent"]["max_views_per_target"])),
                int(item.get("initial_budget", {}).get(
                    "max_api_calls",
                    cfg["agent"]["max_api_calls_per_target"])))

    def mark_state(target_id: str, status: str, reason: str,
                   summary: str = "") -> None:
        scene_state.target_states[target_id] = TargetState(
            target_id=target_id,
            name=str(targets.get(target_id, {}).get("name", "")),
            kind=str(targets.get(target_id, {}).get("kind", "")),
            status=status,
            termination_reason=reason,
            summary=summary,
        )

    run_set = set(run_ids)
    for item in queue.get("items", []):
        target_id = str(item["id"])
        if target_id not in run_set and target_id not in scene_state.target_states:
            mark_state(target_id, "not_inspected", "skipped", "not selected by --targets")

    for target_id in run_ids:
        target = targets.get(target_id)
        if target is None:
            continue
        if budget.remaining_scene_calls <= 0:
            remaining = [value for value in run_ids
                         if value not in scene_state.target_states]
            for value in remaining:
                mark_state(value, "not_inspected", "budget_exhausted",
                           "scene API-call budget exhausted")
            break
        if target.get("center") is None or target.get("extent") is None:
            mark_state(target_id, "unreachable", "no_geometry",
                       "target has no 3D centre/extent")
            continue
        if target_id not in budget.targets:
            budget.add_target(
                target_id,
                int(cfg["agent"].get("max_views_per_target", 8)),
                int(cfg["agent"].get("max_api_calls_per_target", 12)))

        session = TargetSession(
            target=target, budget=budget.target(target_id), cfg=cfg,
            run_dir=run_dir, out_dir=out_dir)
        session.started_at = _now_iso()
        ctx = ToolContext(
            scene=scene, cfg=cfg, renderer=renderer, freespace=freespace,
            targets=targets, run_dir=run_dir, out_dir=out_dir,
            frame=frame, cloud=cloud, scene_state=scene_state,
            session=session, vlm=vlm)
        target_started = time.time()
        log.info("target %s (%s) start", target_id, target.get("name"))
        try:
            messages, image_refs = build_target_messages(
                scene_state, session, cfg, system_prompt, target_prompt,
                survey_by_id)
            _initial_events(session, messages, image_refs)
            run_conversation(ctx, session, messages, vlm, cfg)
        except Exception as exc:
            session.termination_reason = "api_error"
            session.events.append({
                "role": "control",
                "text": f"Script exception: {type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
            })
            log.exception("target %s failed", target_id)
        session.elapsed_s = time.time() - target_started
        state = _finalize_state(session, scene_state, glossary)
        scene_state.target_states[target_id] = state
        _write_target_log(scene_state, session)
        scene_state.persist_budget()
        scene_state.persist_views()
        _write_target_states(scene_state)
        log.info("target %s done: status=%s reason=%s rounds=%d views=%d calls=%d",
                 target_id, state.status, state.termination_reason,
                 session.rounds, state.views_used, state.api_calls_used)

    scene_state.persist_findings()
    scene_state.persist_budget()
    scene_state.persist_views()
    _write_target_states(scene_state)

    status_counts: dict[str, int] = {}
    termination_counts: dict[str, int] = {}
    tool_counts: dict[str, int] = {}
    usage: dict[str, Any] = {}
    for state in scene_state.target_states.values():
        status_counts[state.status] = status_counts.get(state.status, 0) + 1
        termination_counts[str(state.termination_reason)] = (
            termination_counts.get(str(state.termination_reason), 0) + 1)
    for session_doc in (out_dir / "target_logs").glob("*.json"):
        log_doc = json.loads(session_doc.read_text(encoding="utf-8"))
        for key, value in (log_doc.get("tool_counts") or {}).items():
            tool_counts[key] = tool_counts.get(key, 0) + int(value)
        _add_usage(usage, log_doc.get("usage") or {})

    summary = {
        "scene": scene,
        "run_dir": str(run_dir),
        "model": getattr(vlm, "model", cfg.get("agent", {}).get("model")),
        "elapsed_s": time.time() - started,
        "targets_in_queue": len(queue.get("items", [])),
        "targets_run": len(run_ids),
        "status_counts": status_counts,
        "termination_counts": termination_counts,
        "tool_counts": tool_counts,
        "usage": usage,
        "budget": budget.to_dict(),
        "queue_counts": queue.get("counts", {}),
    }
    try:
        import torch
        if torch.cuda.is_available():
            summary["cuda_max_memory_mib"] = (
                torch.cuda.max_memory_allocated() / 2 ** 20)
    except Exception:
        pass
    write_json(out_dir / "run_summary.json", summary)
    log.info("agent scene done: %s", json.dumps(summary, ensure_ascii=False))
    return summary
