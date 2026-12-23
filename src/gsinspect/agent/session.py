"""Per-target session and scene-level inspection state.

Tools only mutate state through these objects; every change that must survive
the process (views, findings, budget, target states) is written atomically.
Images stay on disk and are referenced by relative paths, as required for the
external inspection map.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..state import (Budget, Finding, TargetBudget, TargetState, write_json)


def _relative(path: Path, run_dir: Path) -> str:
    try:
        return str(path.relative_to(run_dir))
    except ValueError:
        return str(path)


@dataclass
class TargetSession:
    """Conversation-scoped state for one target."""

    target: dict[str, Any]
    budget: TargetBudget
    cfg: dict[str, Any]
    run_dir: Path
    out_dir: Path
    views: list[dict[str, Any]] = field(default_factory=list)
    view_by_id: dict[str, dict[str, Any]] = field(default_factory=dict)
    measurements: dict[str, dict[str, Any]] = field(default_factory=dict)
    directions: list[dict[str, Any]] = field(default_factory=list)
    finding_ids: list[str] = field(default_factory=list)
    events: list[dict[str, Any]] = field(default_factory=list)
    closed: bool = False
    verdict: str | None = None
    summary: str = ""
    termination_reason: str | None = None
    rounds: int = 0
    consecutive_error_rounds: int = 0
    verify_calls: int = 0
    usage: dict[str, Any] = field(default_factory=dict)
    model: str | None = None
    tool_counts: dict[str, int] = field(default_factory=dict)
    started_at: str | None = None
    elapsed_s: float = 0.0
    _view_seq: int = 0
    _measurement_seq: int = 0

    @property
    def target_id(self) -> str:
        return str(self.target.get("id"))

    def add_view(self, view: dict[str, Any]) -> dict[str, Any]:
        self.views.append(view)
        self.view_by_id[str(view["id"])] = view
        return view

    def add_measurement(self, tool: str, data: dict[str, Any],
                        *, view_id: str | None = None) -> str:
        self._measurement_seq += 1
        measurement_id = f"m{self._measurement_seq:02d}"
        self.measurements[measurement_id] = {
            "id": measurement_id,
            "tool": tool,
            "view_id": view_id,
            "data": data,
        }
        return measurement_id

    def record_direction(self, azimuth: float | None,
                         elevation: float | None,
                         view_id: str) -> None:
        if azimuth is None or elevation is None:
            return
        entry = {
            "azimuth_deg": float(azimuth) % 360.0,
            "elevation_deg": float(elevation),
            "view_id": str(view_id),
        }
        for existing in self.directions:
            if (abs(existing["azimuth_deg"] - entry["azimuth_deg"]) < 0.5
                    and abs(existing["elevation_deg"]
                            - entry["elevation_deg"]) < 0.5):
                existing.setdefault("view_ids", []).append(str(view_id))
                return
        entry["view_ids"] = [str(view_id)]
        self.directions.append(entry)

    def direction_summary(self, glossary: dict[str, Any] | None = None) -> dict[str, Any]:
        glossary = glossary or {}
        labels = glossary.get("directions", {})
        azimuths = sorted({round(float(entry["azimuth_deg"]) % 360.0, 1)
                           for entry in self.directions})
        elevations = sorted({round(float(entry["elevation_deg"]), 1)
                             for entry in self.directions})
        coverage = len(azimuths) / 8.0
        if not self.directions:
            key = "none"
        elif coverage >= 0.75:
            key = "full"
        elif coverage >= 0.375:
            key = "partial"
        else:
            key = "half"
        return {
            "n_directions": len(self.directions),
            "azimuths_deg": azimuths,
            "elevations_deg": elevations,
            "azimuth_coverage_fraction": min(1.0, coverage),
            "label": labels.get(key, key),
            "label_key": key,
        }


class SceneState:
    """Scene-wide inspection map shared by all target sessions."""

    def __init__(self, *, scene: str, cfg: dict[str, Any], run_dir: Path,
                 out_dir: Path, targets: dict[str, dict[str, Any]],
                 queue: dict[str, Any], budget: Budget,
                 vlm: Any = None, cloud: Any = None, frame: Any = None,
                 renderer: Any = None, freespace: Any = None,
                 glossary: dict[str, Any] | None = None) -> None:
        self.scene = scene
        self.cfg = cfg
        self.run_dir = Path(run_dir)
        self.out_dir = Path(out_dir)
        self.targets = targets
        self.queue = queue
        self.budget = budget
        self.vlm = vlm
        self.cloud = cloud
        self.frame = frame
        self.renderer = renderer
        self.freespace = freespace
        self.glossary = glossary or {}
        try:
            from ..calib.baseline import load_scene_baseline
            self.baseline = load_scene_baseline(self.out_dir.parent)
        except Exception:
            self.baseline = None

        self.agent_views: list[dict[str, Any]] = []
        self.view_index: dict[str, dict[str, Any]] = {}
        self._load_existing_views()

        findings_path = self.out_dir / "findings.json"
        doc = {}
        if findings_path.exists():
            doc = json.loads(findings_path.read_text(encoding="utf-8"))
        self.findings: list[Finding] = [
            Finding.from_dict(item) for item in doc.get("findings", [])]
        self._finding_seq = len(self.findings)
        self.target_states: dict[str, TargetState] = {}
        states_path = self.out_dir / "target_states.json"
        if states_path.exists():
            states_doc = json.loads(states_path.read_text(encoding="utf-8"))
            for item in states_doc.get("states", []):
                state = TargetState.from_dict(item)
                self.target_states[state.target_id] = state

        self._means_canon = None
        self._density_baseline: float | None = None

    # ---- view registry ---------------------------------------------
    def _load_existing_views(self) -> None:
        survey_path = self.run_dir / "01_survey" / "views.json"
        if survey_path.exists():
            for view in json.loads(survey_path.read_text(encoding="utf-8")):
                self.view_index[str(view["id"])] = view
        agent_path = self.out_dir / "views.json"
        if agent_path.exists():
            for view in json.loads(agent_path.read_text(encoding="utf-8")):
                self.agent_views.append(view)
                self.view_index[str(view["id"])] = view

    def find_view(self, view_id: str) -> dict[str, Any] | None:
        return self.view_index.get(str(view_id))

    def unique_view_id(self, base: str) -> str:
        candidate = str(base)
        index = 2
        while candidate in self.view_index:
            candidate = f"{base}_{index}"
            index += 1
        return candidate

    def register_view(self, view: dict[str, Any]) -> dict[str, Any]:
        view = dict(view)
        view["id"] = self.unique_view_id(str(view["id"]))
        self.agent_views.append(view)
        self.view_index[str(view["id"])] = view
        self.persist_views()
        return view

    def persist_views(self) -> None:
        write_json(self.out_dir / "views.json", self.agent_views)

    # ---- findings ---------------------------------------------------
    def next_finding_id(self) -> str:
        self._finding_seq += 1
        return f"F{self._finding_seq:03d}"

    def add_finding(self, finding: Finding) -> None:
        self.findings.append(finding)
        self.persist_findings()

    def persist_findings(self) -> None:
        write_json(self.out_dir / "findings.json", {
            "scene": self.scene,
            "findings": [finding.to_dict() for finding in self.findings],
        })

    # ---- budget ----------------------------------------------------
    def persist_budget(self) -> None:
        write_json(self.out_dir / "budget.json", self.budget.to_dict())

    # ---- scene-level helpers ---------------------------------------
    def remaining_queue_ids(self, current_id: str | None = None) -> list[str]:
        ids = [str(item["id"]) for item in self.queue.get("items", [])]
        if current_id in ids:
            ids = ids[ids.index(current_id) + 1:]
        return ids

    def means_canon(self):
        if self._means_canon is None:
            import numpy as np
            self._means_canon = self.frame.recon_to_canon(
                self.cloud.means.astype(np.float64)).astype(np.float32)
        return self._means_canon

    def density_baseline(self) -> float:
        if self._density_baseline is None:
            import numpy as np
            from ..inventory.risk import primitive_stats
            values = []
            oversize_frac = float(self.cfg.get("risk", {}).get(
                "oversize_scale_frac", 0.5))
            for target in self.targets.values():
                if target.get("kind") == "surface":
                    continue
                stats = primitive_stats(
                    target, self.means_canon(), self.cloud.opacities,
                    self.cloud.scales, oversize_frac)
                if stats["count"] > 0:
                    values.append(stats["density"])
            self._density_baseline = (
                float(np.median(values)) if values else 0.0)
        return self._density_baseline


def build_budget(cfg: dict[str, Any], queue: dict[str, Any]) -> Budget:
    agent_cfg = cfg.get("agent", {})
    budget = Budget(max_scene_api_calls=int(
        agent_cfg.get("max_scene_api_calls", 400)))
    for item in queue.get("items", []):
        initial = item.get("initial_budget", {})
        budget.add_target(
            str(item["id"]),
            int(initial.get("max_views",
                            agent_cfg.get("max_views_per_target", 8))),
            int(initial.get("max_api_calls",
                            agent_cfg.get("max_api_calls_per_target", 12))),
        )
    return budget


def view_image_path(view: dict[str, Any], key: str = "rgb") -> Path | None:
    images = view.get("images") or {}
    value = images.get(key)
    return Path(value) if value else None


def relative_to_run(path: str | Path, run_dir: str | Path) -> str:
    return _relative(Path(path), Path(run_dir))
