"""Build the risk-ordered inspection queue from a merged inventory."""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any

from ..inventory.consolidate import normalise_name


def _row_to_new_id(row: dict[str, Any], id_map: dict[str, str]) -> str:
    old_id = str(row.get("id", ""))
    return id_map.get(old_id, old_id)


def _aggregate_risk(target: dict[str, Any],
                    rows: list[dict[str, Any]]) -> dict[str, float]:
    """Combine the risk rows of all fragments of a merged target."""
    own = target.get("risk") or {}
    values = {
        key: [float(row.get(key, 0.0)) for row in rows]
        for key in ("semantic", "primitive", "coverage", "total")
    }
    result = {key: max(items) if items else float(own.get(key, 0.0))
              for key, items in values.items()}
    if not rows:
        result["total"] = float(own.get("total", 0.0))
    return result


def build_queue(inventory_merged: dict[str, Any],
                risk_table: dict[str, Any],
                consolidate_map: dict[str, Any],
                cfg: dict[str, Any]) -> dict[str, Any]:
    """Return the queue document written to ``04_agent/queue.json``.

    Objects are ranked by risk total plus a coverage bonus when they were
    seen in at least ``min_views_for_bonus`` survey views.  Only
    ``queue.max_objects`` objects enter the queue, with at most
    ``consolidate.family_cap`` per family.  All surfaces and regions are
    force-included (unless their ``force_include_*`` switch is off).
    """
    queue_cfg = cfg.get("queue", {})
    agent_cfg = cfg.get("agent", {})
    consolidate_cfg = cfg.get("consolidate", {})
    max_objects = int(queue_cfg.get("max_objects", 30))
    coverage_bonus = float(queue_cfg.get("coverage_bonus", 0.10))
    min_views = int(queue_cfg.get("min_views_for_bonus", 2))
    family_cap = int(consolidate_cfg.get("family_cap", 3))
    force_surfaces = bool(queue_cfg.get("force_include_surfaces", True))
    force_regions = bool(queue_cfg.get("force_include_regions", True))

    targets = [dict(target) for target in inventory_merged.get("targets", [])]
    by_id = {str(target.get("id")): target for target in targets}
    id_map = {str(key): str(value)
              for key, value in consolidate_map.get("map", {}).items()}

    rows_by_target: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in risk_table.get("rows", []):
        rows_by_target[_row_to_new_id(row, id_map)].append(row)

    def make_item(target: dict[str, Any], *, reasons: list[str]) -> dict[str, Any]:
        target_id = str(target.get("id"))
        risk = _aggregate_risk(target, rows_by_target.get(target_id, []))
        seen_views = len(target.get("seen_in", []) or [])
        bonus = coverage_bonus if seen_views >= min_views else 0.0
        item_reasons = list(reasons)
        if bonus > 0 and "coverage_bonus" not in item_reasons:
            item_reasons.append("coverage_bonus")
        return {
            "id": target_id,
            "name": target.get("name"),
            "kind": target.get("kind"),
            "family": target.get("family", ""),
            "center": target.get("center"),
            "extent": target.get("extent"),
            "seen_in": list(target.get("seen_in", []) or []),
            "adjusted_score": float(risk["total"] + bonus),
            "score": {
                "risk_total": float(risk["total"]),
                "semantic": float(risk["semantic"]),
                "primitive": float(risk["primitive"]),
                "coverage": float(risk["coverage"]),
                "coverage_bonus": float(bonus),
            },
            "reasons": item_reasons,
            "initial_budget": {
                "max_views": int(agent_cfg.get("max_views_per_target", 8)),
                "max_api_calls": int(
                    agent_cfg.get("max_api_calls_per_target", 12)),
            },
        }

    objects = [target for target in targets if target.get("kind") == "object"]
    regions = [target for target in targets if target.get("kind") == "region"]
    surfaces = [target for target in targets if target.get("kind") == "surface"]

    # Rank all objects first; the family cap is applied in that order.
    object_scores = []
    for target in objects:
        target_id = str(target.get("id"))
        risk = _aggregate_risk(target, rows_by_target.get(target_id, []))
        seen_views = len(target.get("seen_in", []) or [])
        bonus = coverage_bonus if seen_views >= min_views else 0.0
        object_scores.append((-(risk["total"] + bonus), target_id, target))
    object_scores.sort(key=lambda entry: (entry[0], entry[1]))

    selected: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []
    family_used: Counter[str] = Counter()
    family_capped: set[str] = set()
    for negative_score, target_id, target in object_scores:
        family = str(target.get("family", "") or "")
        if len(selected) < max_objects and (not family
                                           or family_used[family] < family_cap):
            selected.append(make_item(target, reasons=["risk_top"]))
            if family:
                family_used[family] += 1
            continue
        reason = ("family_cap_skip"
                  if family and family_used[family] >= family_cap
                  else "below_top30")
        if reason == "family_cap_skip":
            family_capped.add(family)
        excluded.append({
            "id": target_id,
            "name": target.get("name"),
            "kind": target.get("kind"),
            "family": family,
            "adjusted_score": float(-negative_score),
            "reason": reason,
        })

    # Semantic must-check objects: "dining table", "door", ... must be inspected even if
    # their risk score falls outside top30.  Name matching is exact after
    # normalisation (prefix stripping, punctuation removal) or a suffix match.
    must_cfg = queue_cfg.get("must_check") or {}
    must_names = [str(value) for value in (must_cfg.get("names") or [])]
    per_family = max(1, int(must_cfg.get("per_family", 1)))
    max_extra = max(0, int(must_cfg.get("max_extra", 8)))
    selected_ids = {str(item["id"]) for item in selected}
    must_extra = 0
    must_selected: list[str] = []
    if must_names:
        by_norm: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for target in objects:
            if str(target.get("id")) in selected_ids:
                continue
            norm = normalise_name(str(target.get("name") or ""), cfg)
            by_norm[norm].append(target)
        for word in must_names:
            if must_extra >= max_extra:
                break
            word_norm = normalise_name(word, cfg)
            matches = []
            for norm, candidates in by_norm.items():
                if norm == word_norm or norm.endswith(word_norm):
                    matches.extend(candidates)
            if not matches:
                continue
            # max seen_in, then risk total, then id (deterministic).
            def _score(target: dict[str, Any]) -> tuple:
                target_id = str(target.get("id"))
                risk = _aggregate_risk(
                    target, rows_by_target.get(target_id, []))
                return (-len(target.get("seen_in", []) or []),
                        -float(risk["total"]), target_id)

            matches.sort(key=_score)
            added = 0
            for target in matches:
                if must_extra >= max_extra or added >= per_family:
                    break
                target_id = str(target.get("id"))
                if target_id in selected_ids:
                    continue
                item = make_item(target, reasons=["must_check"])
                item["must_check_name"] = word
                selected.append(item)
                selected_ids.add(target_id)
                must_extra += 1
                added += 1
                must_selected.append(target_id)
    for item in selected:
        if "must_check" in item.get("reasons", []):
            item["reasons"] = list(dict.fromkeys(item["reasons"]))

    if force_regions:
        selected.extend(make_item(target, reasons=["region_forced"])
                        for target in sorted(regions,
                                             key=lambda value: str(value.get("id"))))
    else:
        excluded.extend({"id": str(target.get("id")),
                         "name": target.get("name"),
                         "kind": "region",
                         "family": "",
                         "adjusted_score": 0.0,
                         "reason": "region_not_forced"} for target in regions)
    if force_surfaces:
        selected.extend(make_item(target, reasons=["surface_forced"])
                        for target in sorted(surfaces,
                                             key=lambda value: str(value.get("id"))))
    else:
        excluded.extend({"id": str(target.get("id")),
                         "name": target.get("name"),
                         "kind": "surface",
                         "family": "",
                         "adjusted_score": 0.0,
                         "reason": "surface_not_forced"} for target in surfaces)

    # The whole queue is ordered by adjusted score so that high-risk regions
    # and objects are inspected first; ties are broken by id for determinism.
    kind_order = {"region": 0, "object": 1, "surface": 2}
    selected.sort(key=lambda item: (-item["adjusted_score"],
                                    kind_order.get(item["kind"], 9),
                                    item["id"]))

    counts = {
        "targets_total": len(targets),
        "objects_total": len(objects),
        "objects_selected": sum(1 for item in selected
                                if item["kind"] == "object"),
        "regions_selected": sum(1 for item in selected
                                if item["kind"] == "region"),
        "surfaces_selected": sum(1 for item in selected
                                 if item["kind"] == "surface"),
        "excluded_total": len(excluded),
        "family_cap_skipped": sum(1 for item in excluded
                                  if item["reason"] == "family_cap_skip"),
        "below_top30": sum(1 for item in excluded
                           if item["reason"] == "below_top30"),
        "must_check_selected": len(must_selected),
        "families_capped": sorted(family_capped),
    }
    return {
        "scene": inventory_merged.get("scene"),
        "settings": {
            "max_objects": max_objects,
            "coverage_bonus": coverage_bonus,
            "min_views_for_bonus": min_views,
            "family_cap": family_cap,
            "force_include_surfaces": force_surfaces,
            "force_include_regions": force_regions,
            "max_views_per_target": int(
                agent_cfg.get("max_views_per_target", 8)),
            "max_api_calls_per_target": int(
                agent_cfg.get("max_api_calls_per_target", 12)),
            "max_scene_api_calls": int(
                agent_cfg.get("max_scene_api_calls", 400)),
        },
        "counts": counts,
        "items": selected,
        "excluded": excluded,
    }
