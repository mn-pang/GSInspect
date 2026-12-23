"""Validation and normalisation of VLM inventory replies."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

MATERIALS = ("glass", "mirror", "metal", "thin", "textureless", "fabric",
             "wood", "plastic", "paper", "other")
KIND_HINTS = ("object", "wall", "floor", "ceiling", "region")
ANOMALY_TYPES = ("floater", "hole", "blur", "ghosting", "other")


@dataclass
class InventoryEntry:
    view_id: str
    name: str
    bbox: list[int]
    materials: list[str]
    kind_hint: str
    anomaly: dict[str, str] | None
    confidence: float
    source: str = "vlm"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _empty_stats() -> dict[str, int]:
    return {
        "reported": 0,
        "kept": 0,
        "dropped_invalid": 0,
        "dropped_unknown_view": 0,
        "dropped_small": 0,
        "coords_clipped": 0,
        "unknown_material": 0,
        "unknown_kind": 0,
        "unknown_anomaly_type": 0,
    }


def _normalise_anomaly(value: Any, stats: dict[str, int]) -> dict[str, str] | None:
    if value is None or value == "":
        return None
    if isinstance(value, str):
        kind = value.strip()
        if kind not in ANOMALY_TYPES:
            stats["unknown_anomaly_type"] += 1
            kind = "other"
        return {"type": kind, "description": ""}
    if isinstance(value, dict):
        kind = str(value.get("type", "other")).strip()
        if kind not in ANOMALY_TYPES:
            stats["unknown_anomaly_type"] += 1
            kind = "other"
        return {"type": kind,
                "description": str(value.get("description", "")).strip()}
    stats["unknown_anomaly_type"] += 1
    return None


def _normalise_bbox(value: Any, width: int, height: int):
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        return None
    try:
        coords = [float(v) for v in value]
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(v) for v in coords):
        return None
    x0, y0, x1, y1 = coords
    if x1 < x0:
        x0, x1 = x1, x0
    if y1 < y0:
        y0, y1 = y1, y0
    clipped = (x0 < 0 or y0 < 0 or x1 > width or y1 > height)
    x0 = min(max(x0, 0.0), float(width))
    x1 = min(max(x1, 0.0), float(width))
    y0 = min(max(y0, 0.0), float(height))
    y1 = min(max(y1, 0.0), float(height))
    return [int(round(x0)), int(round(y0)), int(round(x1)), int(round(y1))], clipped


def validate_entries(payload: Any, views_by_id: dict[str, dict[str, Any]],
                     cfg: dict[str, Any]) -> tuple[list[InventoryEntry],
                                                   dict[str, int]]:
    """Validate a parsed ``{"objects": [...]}`` reply.

    Drops entries with unknown ``view_id``, malformed boxes, boxes clipped to
    nothing, and boxes smaller than ``bbox_min_size_px``.  All drop reasons
    are counted.
    """
    if not isinstance(payload, dict) or not isinstance(payload.get("objects"), list):
        # Some OpenAI-compatible endpoints double-wrap the JSON answer as
        # {"type": "json_object", "content": {...}} when response_format is set.
        content = payload.get("content") if isinstance(payload, dict) else None
        if isinstance(content, dict) and isinstance(content.get("objects"), list):
            payload = content
    if not isinstance(payload, dict) or not isinstance(payload.get("objects"), list):
        raise ValueError("inventory reply must be an object with an 'objects' list")

    min_size = float(cfg.get("bbox_min_size_px", 8))
    stats = _empty_stats()
    entries: list[InventoryEntry] = []

    for item in payload["objects"]:
        stats["reported"] += 1
        if not isinstance(item, dict):
            stats["dropped_invalid"] += 1
            continue
        view_id = str(item.get("view_id", "")).strip()
        if view_id not in views_by_id:
            stats["dropped_unknown_view"] += 1
            continue
        name = str(item.get("name", "")).strip()
        if not name:
            stats["dropped_invalid"] += 1
            continue
        view = views_by_id[view_id]
        width = int(view["width"])
        height = int(view["height"])
        bbox_result = _normalise_bbox(item.get("bbox"), width, height)
        if bbox_result is None:
            stats["dropped_invalid"] += 1
            continue
        bbox, clipped = bbox_result
        if clipped:
            stats["coords_clipped"] += 1
        x0, y0, x1, y1 = bbox
        if (x1 - x0) < min_size or (y1 - y0) < min_size:
            stats["dropped_small"] += 1
            continue

        materials = item.get("materials", [])
        if not isinstance(materials, list):
            materials = []
        clean_materials: list[str] = []
        for material in materials:
            material = str(material).strip()
            if material in MATERIALS:
                if material not in clean_materials:
                    clean_materials.append(material)
            else:
                stats["unknown_material"] += 1

        kind = str(item.get("kind_hint", "object")).strip()
        if kind not in KIND_HINTS:
            stats["unknown_kind"] += 1
            kind = "object"

        try:
            confidence = float(item.get("confidence", 0.5))
        except (TypeError, ValueError):
            confidence = 0.5
        confidence = min(max(confidence, 0.0), 1.0)

        entries.append(InventoryEntry(
            view_id=view_id, name=name, bbox=bbox,
            materials=clean_materials, kind_hint=kind,
            anomaly=_normalise_anomaly(item.get("anomaly"), stats),
            confidence=confidence,
        ))

    stats["kept"] = len(entries)
    return entries, stats
