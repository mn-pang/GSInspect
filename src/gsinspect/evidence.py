"""Evidence rules for ``record_finding`` confirmation.

The rule table lives in ``agent/evidence_rules.yaml``; the loader lives at
package top level so the tools package can import it without a circular
dependency on ``gsinspect.agent``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from .config import REPO_ROOT


def _rule_path(cfg: dict[str, Any]) -> Path:
    configured = str((cfg.get("evidence") or {}).get(
        "rules_file", "agent/evidence_rules.yaml"))
    path = Path(configured)
    if path.is_absolute():
        return path
    repo_path = REPO_ROOT / path
    if repo_path.exists():
        return repo_path
    return Path(__file__).resolve().parent / "agent" / path.name


def load_evidence_rules(cfg: dict[str, Any]) -> dict[str, Any]:
    path = _rule_path(cfg)
    if not path.exists():
        raise FileNotFoundError(f"evidence rules file not found: {path}")
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def allowed_flags(rules: dict[str, Any], defect_type: str) -> list[str]:
    return list((rules.get("types") or {}).get(defect_type, []) or [])


def suggestion(rules: dict[str, Any], defect_type: str) -> str:
    return str((rules.get("suggestions") or {}).get(defect_type, "") or "")


def measurement_flags(measurement: dict[str, Any]) -> list[str]:
    data = measurement.get("data") or {}
    flags = data.get("flags")
    if isinstance(flags, dict):
        return [str(key) for key, value in flags.items() if value]
    if isinstance(flags, (list, tuple, set)):
        return [str(value) for value in flags]
    # Older measurements did not carry flags; only infer a conservative
    # alpha-hole signal for replay/debugging.
    tool = str(measurement.get("tool", ""))
    if tool == "show_depth":
        if float(data.get("alpha_low_fraction") or 0.0) >= 0.5:
            return ["alpha_hole"]
    return []


def check_confirmed(session, defect_type: str, measurement_ids: list[str],
                    rules: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
    """Return ``(ok, error_extra)`` for a confirmed finding."""
    required = allowed_flags(rules, defect_type)
    if not required:
        return False, {
            "required_flags": [],
            "current_flags": {},
            "suggestion": suggestion(rules, defect_type),
            "reason": "this defect type has no supporting measurement flags; register it as suspected only",
        }
    current: dict[str, list[str]] = {}
    matched = False
    for measurement_id in measurement_ids:
        measurement = session.measurements.get(str(measurement_id))
        if measurement is None:
            continue
        flags = measurement_flags(measurement)
        current[str(measurement_id)] = flags
        if set(flags) & set(required):
            matched = True
    if matched:
        return True, {}
    return False, {
        "required_flags": required,
        "current_flags": current,
        "suggestion": suggestion(rules, defect_type),
        "reason": "the cited measurements do not carry abnormal flags that support this defect type",
    }
