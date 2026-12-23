"""Agent prompt loading and per-target message construction."""

from __future__ import annotations

import json
from importlib.resources import files
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from ..fonts import load_font

from ..inventory.prompt import image_data_url
from ..naming import safe_filename_component


def load_prompt(configured: str) -> str:
    """Load a prompt named by config (package-relative ``vlm/prompts/...``)."""
    path = Path(configured)
    if path.is_absolute() and path.exists():
        return path.read_text(encoding="utf-8")
    if path.exists():
        return path.read_text(encoding="utf-8")
    parts = path.parts
    if "prompts" in parts:
        parts = parts[parts.index("prompts") + 1:]
    resource = files("gsinspect.vlm.prompts")
    for part in parts:
        resource = resource.joinpath(part)
    return resource.read_text(encoding="utf-8")


def load_agent_prompts(cfg: dict[str, Any]) -> tuple[str, str]:
    agent_cfg = cfg.get("agent", {})
    system_prompt = load_prompt(str(agent_cfg.get(
        "system_prompt", "vlm/prompts/agent_system.md")))
    target_prompt = load_prompt(str(agent_cfg.get(
        "target_prompt", "vlm/prompts/agent_target.md")))
    return system_prompt, target_prompt


def _font(cfg: dict[str, Any], size: int) -> ImageFont.FreeTypeFont:
    return load_font(cfg.get("inventory", {}), size)


def _draw_bbox(image: Image.Image, bbox: list[int], label: str,
               cfg: dict[str, Any]) -> Image.Image:
    image = image.copy()
    draw = ImageDraw.Draw(image)
    x0, y0, x1, y1 = (int(round(float(value))) for value in bbox)
    draw.rectangle([x0, y0, x1, y1], outline=(220, 30, 30), width=4)
    font = _font(cfg, 20)
    left, top, right, bottom = draw.textbbox((0, 0), label, font=font)
    tw, th = right - left, bottom - top
    tx = min(max(0, x0), max(0, image.width - tw - 8))
    ty = max(0, y0 - th - 10)
    draw.rectangle([tx, ty, tx + tw + 8, ty + th + 8],
                   fill=(255, 255, 255))
    draw.text((tx + 4, ty + 4), label, fill=(180, 20, 20), font=font)
    return image


def _select_context_views(target: dict[str, Any], limit: int,
                          run_dir: Path) -> list[dict[str, Any]]:
    observations: dict[str, dict[str, Any]] = {}
    for observation in target.get("observations", []) or []:
        view_id = str(observation.get("view_id", ""))
        if view_id and view_id not in observations:
            observations[view_id] = observation
    seen = [str(view_id) for view_id in target.get("seen_in", []) or []]
    candidates = [view_id for view_id in seen if view_id in observations]
    if not candidates:
        candidates = sorted(observations)
    if len(candidates) <= limit:
        chosen = candidates
    else:
        # Deterministic spread across the list, including both ends.
        indexes = sorted({round(index * (len(candidates) - 1) / (limit - 1))
                          for index in range(limit)})
        chosen = [candidates[index] for index in indexes]
    return [observations[view_id] for view_id in chosen]


def _baseline_note(baseline: dict[str, Any] | None) -> str:
    if not baseline:
        return ("No scene baseline found; tools still return numeric values, but relative percentiles are unavailable.")
    components = (baseline.get("object_stats") or {}).get("components", {})
    long_needle = ((components.get("long_needle_frac") or {})
                   .get("percentiles") or {}).get("p90")
    spread = ((baseline.get("depth_spread") or {}).get("percentiles")
              or {}).get("p90")
    cross = (((baseline.get("cross_view") or {})
              .get("depth_inconsistent_frac") or {})
             .get("percentiles") or {}).get("p90")
    parts = []
    if long_needle is not None:
        parts.append(f"object long-needle fraction p90={long_needle:.4f}")
    if spread is not None:
        parts.append(f"depth spread p90={spread:.4f}")
    if cross is not None:
        parts.append(f"cross-view depth inconsistency p90={cross:.4f}")
    return ("; ".join(parts) + ". Tool flags are calibrated against this scene baseline."
            if parts else "Baseline generated, but key percentiles are missing.")


def build_target_messages(scene_state, session,
                          cfg: dict[str, Any],
                          system_prompt: str,
                          target_prompt: str,
                          survey_views: dict[str, dict[str, Any]],
                          ) -> tuple[list[dict[str, Any]],
                                     list[dict[str, str]]]:
    """Build the initial [system, user] messages for one target."""
    agent_cfg = cfg.get("agent", {})
    target = session.target
    run_dir = Path(scene_state.run_dir)
    context_limit = int(agent_cfg.get("survey_context_views", 3))
    context_width = int(agent_cfg.get("survey_context_width", 640))
    overview_width = int(agent_cfg.get("scene_overview_width", 480))

    context_dir = (Path(scene_state.out_dir) / "views" / "context"
                   / safe_filename_component(session.target_id))
    context_dir.mkdir(parents=True, exist_ok=True)

    compact_target = {
        "id": target.get("id"),
        "name": target.get("name"),
        "aliases": target.get("aliases", []),
        "family": target.get("family", ""),
        "kind": target.get("kind"),
        "center": target.get("center"),
        "extent": target.get("extent"),
        "tags": target.get("tags", []),
        "risk": target.get("risk", {}),
        "position_confidence": target.get("position_confidence"),
        "seen_in": target.get("seen_in", []),
        "anomaly": target.get("anomaly", []),
    }
    risk = target.get("risk") or {}
    n_seen = len(target.get("seen_in", []) or [])
    budget = scene_state.budget
    max_views = budget.remaining_views(session.target_id)
    max_calls = budget.remaining_calls(session.target_id)
    observations = _select_context_views(target, context_limit, run_dir)
    context_note = (f"Only {n_seen} view(s) observed this object; the registered centre may be inaccurate."
                    if n_seen <= 1 else
                    f"{n_seen} views observed this object.")
    baseline_note = _baseline_note(getattr(scene_state, "baseline", None))
    focus_note = ("This is a surface object: use planarity first to measure flatness, then inspect the evidence view."
                  if target.get("kind") == "surface"
                  else "Use orbit first to identify the object, then choose a test based on the suspicion.")
    text = target_prompt.format(
        scene=scene_state.scene,
        H=float(scene_state.frame.H),
        target_json=json.dumps(compact_target, ensure_ascii=False, indent=2),
        risk_total=float(risk.get("total", 0.0)),
        risk_semantic=float(risk.get("semantic", 0.0)),
        risk_primitive=float(risk.get("primitive", 0.0)),
        risk_coverage=float(risk.get("coverage", 0.0)),
        position_confidence=target.get("position_confidence", "unknown"),
        n_seen=n_seen,
        max_views=max_views,
        max_calls=max_calls,
        n_context=len(observations),
        context_note=context_note,
        baseline_note=baseline_note,
        focus_note=focus_note,
    )
    content: list[dict[str, Any]] = [{"type": "text", "text": text}]
    image_refs: list[dict[str, str]] = []

    overview_source = run_dir / "00_normalize" / "overview.png"
    if overview_source.exists():
        overview_path = context_dir / "overview.png"
        image = Image.open(overview_source).convert("RGB")
        if image.width > overview_width:
            ratio = overview_width / image.width
            image = image.resize(
                (overview_width, max(1, int(round(image.height * ratio)))),
                Image.LANCZOS)
        image.save(overview_path)
        content.append({"type": "text", "text": "Scene top-down map (stations and free space):"})
        content.append({"type": "image_url",
                        "image_url": {"url": image_data_url(overview_path)}})
        image_refs.append({"path": str(overview_path.relative_to(run_dir)),
                           "caption": "scene top-down map"})

    for observation in observations:
        view_id = str(observation.get("view_id"))
        view = survey_views.get(view_id, {})
        source = run_dir / str((view.get("images") or {}).get("rgb", ""))
        if not source.exists():
            continue
        image = Image.open(source).convert("RGB")
        if image.width > context_width:
            ratio = context_width / image.width
            image = image.resize(
                (context_width, max(1, int(round(image.height * ratio)))),
                Image.LANCZOS)
        bbox = observation.get("bbox")
        label = f"{view_id} target={target.get('name')}"
        if bbox:
            image = _draw_bbox(image, bbox, str(target.get("name")), cfg)
        context_path = context_dir / f"{safe_filename_component(view_id)}.png"
        image.save(context_path)
        note = (f"The red box marks {target.get('name')}; "
                f"yaw={view.get('yaw', 0):.0f} deg, pitch={view.get('pitch', 0):.0f} deg.")
        content.append({"type": "text", "text": f"Survey view {label}: {note}"})
        content.append({"type": "image_url",
                        "image_url": {"url": image_data_url(context_path)}})
        image_refs.append({"path": str(context_path.relative_to(run_dir)),
                           "caption": f"survey view {view_id} (red box = target)"})

    if not observations:
        content.append({
            "type": "text",
            "text": "No survey context images are available; call orbit directly and check target_visible.",
        })

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": content},
    ]
    return messages, image_refs
