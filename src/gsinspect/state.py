"""External inspection-map state.

``View`` and ``Target`` describe the scene and checklist; ``Finding``,
``Budget`` and ``TargetState`` track per-target inspection state.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any


@dataclass
class View:
    """A rendered view in the inspection map.

    ``pose`` is a 4x4 camera-to-world matrix in the canonical frame
    (OpenCV camera convention: x right, y down, z forward).
    """

    id: str
    pose: list[list[float]]
    fov: float
    purpose: str
    target_id: str | None = None
    images: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "View":
        return cls(
            id=str(data["id"]),
            pose=data["pose"],
            fov=float(data["fov"]),
            purpose=str(data.get("purpose", "survey")),
            target_id=data.get("target_id"),
            images=dict(data.get("images", {})),
        )


@dataclass
class Target:
    """An object, surface or anomalous region on the checklist."""

    id: str
    kind: str                     # object | surface | region
    name: str
    center: list[float] | None = None
    extent: list[float] | None = None
    tags: list[str] = field(default_factory=list)
    seen_in: list[str] = field(default_factory=list)
    risk: dict[str, Any] = field(default_factory=dict)
    position_confidence: str = "high"   # high | low | failed
    observations: list[dict[str, Any]] = field(default_factory=list)
    anomaly: list[str] = field(default_factory=list)
    plane: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Target":
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in known})


def write_inventory(path: str | Path, scene: str, counts: dict[str, Any],
                    stats: dict[str, Any],
                    targets: list[Target]) -> None:
    doc = {
        "scene": scene,
        "counts": counts,
        "stats": stats,
        "targets": [t.to_dict() for t in targets],
    }
    Path(path).write_text(json.dumps(doc, ensure_ascii=False, indent=2),
                          encoding="utf-8")


def read_inventory(path: str | Path) -> dict[str, Any]:
    """Read ``inventory.json``; targets stay as plain dicts for callers."""
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    if "targets" not in doc:
        raise ValueError(f"inventory file has no 'targets': {path}")
    return doc


# ---------------------------------------------------------------------------
# Inspection-map records
# ---------------------------------------------------------------------------


@dataclass
class Finding:
    """A defect registered by an agent session."""

    id: str
    target_id: str
    type: str
    severity: str
    location: list[float]
    status: str                 # suspected | confirmed
    evidence_views: list[str]
    hypothesis: str
    measurements: list[str] = field(default_factory=list)
    contrast_view: str | None = None
    evidence_bbox: list[int] | None = None
    measurement_flags: list[str] = field(default_factory=list)
    location_basis: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Finding":
        known = {f.name for f in fields(cls)}
        return cls(**{key: value for key, value in data.items() if key in known})


@dataclass
class TargetBudget:
    """Per-target view/API accounting."""

    max_views: int = 0
    views_used: int = 0
    max_api_calls: int = 0
    api_calls_used: int = 0
    verify_calls_used: int = 0

    @property
    def remaining_views(self) -> int:
        return max(0, int(self.max_views) - int(self.views_used))

    @property
    def remaining_calls(self) -> int:
        return max(0, int(self.max_api_calls) - int(self.api_calls_used))

    def to_dict(self) -> dict[str, Any]:
        doc = asdict(self)
        doc["remaining_views"] = self.remaining_views
        doc["remaining_calls"] = self.remaining_calls
        return doc

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TargetBudget":
        known = {f.name for f in fields(cls)}
        return cls(**{key: value for key, value in data.items() if key in known})


@dataclass
class Budget:
    """Scene-level and per-target budget ledger."""

    max_scene_api_calls: int = 0
    scene_api_calls_used: int = 0
    targets: dict[str, TargetBudget] = field(default_factory=dict)

    def add_target(self, target_id: str, max_views: int,
                   max_api_calls: int) -> TargetBudget:
        entry = self.targets.get(target_id)
        if entry is None:
            entry = TargetBudget(max_views=int(max_views),
                                 max_api_calls=int(max_api_calls))
            self.targets[target_id] = entry
        return entry

    def target(self, target_id: str) -> TargetBudget:
        if target_id not in self.targets:
            raise KeyError(f"no budget entry for target {target_id!r}")
        return self.targets[target_id]

    @property
    def remaining_scene_calls(self) -> int:
        return max(0, int(self.max_scene_api_calls)
                   - int(self.scene_api_calls_used))

    def remaining_views(self, target_id: str) -> int:
        return self.target(target_id).remaining_views

    def remaining_calls(self, target_id: str) -> int:
        return min(self.target(target_id).remaining_calls,
                   self.remaining_scene_calls)

    def reserve_views(self, target_id: str, count: int) -> bool:
        entry = self.target(target_id)
        count = int(count)
        if count < 0 or count > entry.remaining_views:
            return False
        entry.views_used += count
        return True

    def reserve_calls(self, target_id: str, count: int, *,
                      verify: bool = False) -> bool:
        entry = self.target(target_id)
        count = int(count)
        if count < 0 or count > entry.remaining_calls:
            return False
        if count > self.remaining_scene_calls:
            return False
        entry.api_calls_used += count
        self.scene_api_calls_used += count
        if verify:
            entry.verify_calls_used += count
        return True

    def totals(self) -> dict[str, int]:
        return {
            "views": sum(entry.views_used for entry in self.targets.values()),
            "api_calls": sum(entry.api_calls_used
                             for entry in self.targets.values()),
            "verify_calls": sum(entry.verify_calls_used
                                for entry in self.targets.values()),
            "scene_api_calls": int(self.scene_api_calls_used),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_scene_api_calls": int(self.max_scene_api_calls),
            "scene_api_calls_used": int(self.scene_api_calls_used),
            "remaining_scene_api_calls": self.remaining_scene_calls,
            "totals": self.totals(),
            "targets": {target_id: self.targets[target_id].to_dict()
                        for target_id in sorted(self.targets)},
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Budget":
        return cls(
            max_scene_api_calls=int(data.get("max_scene_api_calls", 0)),
            scene_api_calls_used=int(data.get("scene_api_calls_used", 0)),
            targets={str(key): TargetBudget.from_dict(value)
                     for key, value in (data.get("targets") or {}).items()},
        )


@dataclass
class TargetState:
    """Persistent outcome of one target's inspection session."""

    target_id: str
    name: str = ""
    kind: str = ""
    status: str = "not_inspected"  # pass | defect | suspected | unreachable | not_inspected | error
    verdict: str | None = None  # pass | defect | suspected | unreachable | error
    termination_reason: str | None = None
    finding_ids: list[str] = field(default_factory=list)
    directions_checked: list[dict[str, Any]] = field(default_factory=list)
    views_used: int = 0
    api_calls_used: int = 0
    summary: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TargetState":
        known = {f.name for f in fields(cls)}
        return cls(**{key: value for key, value in data.items() if key in known})


# ---------------------------------------------------------------------------
# JSON helpers
# ---------------------------------------------------------------------------


def write_json(path: str | Path, doc: Any) -> None:
    """Atomically write a JSON document (UTF-8, pretty printed)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(doc, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    os.replace(tmp, path)


def read_json(path: str | Path, default: Any = None) -> Any:
    path = Path(path)
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))
