"""``record_finding`` tool: validated finding registration."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from ..evidence import (check_confirmed, load_evidence_rules,
                        measurement_flags)
from ..calib.depth import load_alpha, load_depth, sample_center_depth
from ..render.camera import intrinsics
from ..report.glossary import load_glossary
from ..state import Finding
from .base import ToolContext, tool_error

RECORD_FINDING_SCHEMA = {
    "name": "record_finding",
    "description": ("Register a defect finding. Required: type, severity, status, at least one evidence view rendered in this session, and an English causal hypothesis. The 3-D location is back-projected by the tool from a bbox on the evidence view; when status is \"confirmed\", at least one measurement carrying an abnormal flag that supports the defect type must also be cited. Invalid fields return a structured error and are not written."),
    "parameters": {
        "type": "object",
        "properties": {
            "target_id": {"type": "string"},
            "type": {
                "type": "string",
                "enum": ["floater", "hole", "blur", "needle_artifact",
                         "ghosting", "surface_unevenness", "cross_view_jump",
                         "implausible_object", "suspected_unobserved_region"],
                "description": "one of the nine defect types",
            },
            "severity": {"type": "string", "enum": ["low", "medium", "high"]},
            "status": {"type": "string", "enum": ["suspected", "confirmed"]},
            "evidence_views": {"type": "array", "items": {"type": "string"},
                               "minItems": 1,
                               "description": "view ids rendered in this session"},
            "bbox": {"type": "array", "items": {"type": "number"},
                     "minItems": 4, "maxItems": 4,
                     "description": "pixel box on an evidence view [x0,y0,x1,y1]; "
                                    "the 3-D location is back-projected from it"},
            "hypothesis": {"type": "string",
                           "description": "one or two English sentences with a causal hypothesis"},
            "measurements": {"type": "array", "items": {"type": "string"},
                             "description": "measurement ids returned by tools"},
        },
        "required": ["target_id", "type", "severity", "status",
                     "evidence_views", "hypothesis"],
    },
}


def _invalid(message: str, *, missing: list[str] | None = None,
             invalid: dict[str, Any] | None = None,
             allowed: dict[str, Any] | None = None) -> dict[str, Any]:
    return tool_error("invalid_finding", message,
                      missing_fields=missing or [],
                      invalid_fields=invalid or {},
                      allowed_values=allowed or {})


def _location_from_bbox(ctx: ToolContext, view: dict[str, Any],
                        bbox: list[float]) -> list[float] | None:
    images = view.get("images") or {}
    if "depth" not in images or "alpha" not in images:
        return None
    run_dir = Path(ctx.run_dir)
    depth = load_depth(run_dir / images["depth"])
    alpha = load_alpha(run_dir / images["alpha"])
    width = int(view.get("width") or depth.shape[1])
    height = int(view.get("height") or depth.shape[0])
    x0 = float(max(0, min(width - 1, bbox[0])))
    y0 = float(max(0, min(height - 1, bbox[1])))
    x1 = float(max(x0 + 1, min(width, bbox[2])))
    y1 = float(max(y0 + 1, min(height, bbox[3])))
    sample = sample_center_depth(depth, alpha, (int(x0), int(y0),
                                                int(x1), int(y1)),
                                 alpha_min=0.5, center_frac=0.5)
    if sample is None:
        return None
    z, u, v = sample
    K = intrinsics(float(view["fov"]), width, height)
    cam = np.array([(u - K[0, 2]) / K[0, 0] * z,
                    (v - K[1, 2]) / K[1, 1] * z, z], dtype=np.float64)
    pose = np.asarray(view["pose"], dtype=np.float64)
    point = pose[:3, :3] @ cam + pose[:3, 3]
    return [float(value) for value in point]


def record_finding(ctx: ToolContext, target_id: str, type: str,
                   severity: str, status: str,
                   evidence_views: list[str], hypothesis: str,
                   measurements: list[str] | None = None,
                   bbox: list[float] | None = None) -> dict[str, Any]:
    if ctx.scene_state is None or ctx.session is None:
        return tool_error("no_session", "record_finding requires an active inspection session")
    glossary = ctx.scene_state.glossary or load_glossary(ctx.cfg)
    allowed_types = list(glossary["defect_types"])
    allowed_severities = list(glossary["severities"])
    allowed_statuses = list(glossary["finding_status"])

    missing: list[str] = []
    invalid: dict[str, Any] = {}
    allowed: dict[str, Any] = {
        "type": allowed_types,
        "severity": allowed_severities,
        "status": allowed_statuses,
    }

    session = ctx.session
    if str(target_id) != session.target_id:
        return _invalid(
            f"this session can only register findings for {session.target_id}, got {target_id!r}")
    if type not in allowed_types:
        invalid["type"] = type
    if severity not in allowed_severities:
        invalid["severity"] = severity
    if status not in allowed_statuses:
        invalid["status"] = status

    bbox_values: list[float] | None = None
    if bbox is not None:
        if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
            invalid["bbox"] = bbox
        else:
            try:
                bbox_values = [float(value) for value in bbox]
            except (TypeError, ValueError):
                invalid["bbox"] = bbox
            else:
                if not all(math.isfinite(value) for value in bbox_values):
                    invalid["bbox"] = bbox

    if not isinstance(evidence_views, (list, tuple)) or not evidence_views:
        missing.append("evidence_views")
        evidence_views = []
    else:
        unknown = [str(view) for view in evidence_views
                   if str(view) not in session.view_by_id]
        if unknown:
            invalid["evidence_views"] = unknown
        evidence_views = [str(view) for view in evidence_views]
        evidence_records = [session.view_by_id.get(view)
                            for view in evidence_views]
        known_records = [record for record in evidence_records
                         if record is not None]
        if (known_records
                and all(record.get("target_visible") is False
                        for record in known_records)):
            invalid["evidence_views"] = evidence_views
            invalid["evidence_reason"] = (
                "all evidence views are marked target_visible=false; "
                "a finding cannot cite a view in which the target is invisible")

    if not isinstance(hypothesis, str) or not hypothesis.strip():
        missing.append("hypothesis")

    measurement_ids: list[str] = []
    if measurements is not None:
        if not isinstance(measurements, (list, tuple)):
            invalid["measurements"] = measurements
        else:
            measurement_ids = [str(value) for value in measurements]
            unknown_measurements = [value for value in measurement_ids
                                    if value not in session.measurements]
            if unknown_measurements:
                invalid["measurements"] = unknown_measurements
    if status == "confirmed" and not measurement_ids:
        missing.append("measurements")

    if missing or invalid:
        pieces = []
        if missing:
            pieces.append("missing fields: " + ", ".join(sorted(set(missing))))
        if invalid:
            pieces.append("invalid fields: " + ", ".join(sorted(invalid)))
        pieces.append("allowed values are listed in allowed_values")
        return _invalid("; ".join(pieces), missing=sorted(set(missing)),
                        invalid=invalid, allowed=allowed)

    if status == "confirmed":
        # A measurement from a different target would not support this finding.
        measurement_ids = [value for value in measurement_ids
                           if value in session.measurements]
        if not measurement_ids:
            missing.append("measurements")
            return _invalid("a confirmed finding must cite measurement ids from this target",
                            missing=missing, invalid=invalid, allowed=allowed)
        rules = load_evidence_rules(ctx.cfg)
        ok, extra = check_confirmed(session, type, measurement_ids, rules)
        if not ok:
            return {
                "ok": False,
                "error": {
                    "code": "evidence_not_supported",
                    "message": extra.get("reason") or "measurement does not support this defect type",
                    **extra,
                    "rules_version": rules.get("version"),
                },
            }

    location_values: list[float] = []
    location_basis = "target_center"
    if bbox_values is not None:
        for view_id in evidence_views:
            view = session.view_by_id.get(view_id)
            if view is None:
                continue
            point = _location_from_bbox(ctx, view, bbox_values)
            if point is not None:
                location_values = point
                location_basis = "bbox_backprojection"
                break
    if not location_values:
        center = ctx.target.get("center")
        if isinstance(center, (list, tuple)) and len(center) == 3:
            location_values = [float(value) for value in center]
            location_basis = "target_center"
    if not location_values or not all(math.isfinite(value)
                                      for value in location_values):
        return _invalid("could not derive a valid 3-D location from the evidence bbox or target centre",
                        invalid={"bbox": bbox_values})

    all_flags: list[str] = []
    for measurement_id in measurement_ids:
        measurement = session.measurements.get(measurement_id)
        if measurement is not None:
            for flag in measurement_flags(measurement):
                if flag not in all_flags:
                    all_flags.append(flag)

    finding_id = ctx.scene_state.next_finding_id()
    finding = Finding(
        id=finding_id,
        target_id=session.target_id,
        type=type,
        severity=severity,
        location=location_values,
        status=status,
        evidence_views=evidence_views,
        hypothesis=hypothesis.strip(),
        measurements=measurement_ids,
        evidence_bbox=([int(round(value)) for value in bbox_values]
                       if bbox_values is not None else None),
        measurement_flags=all_flags,
        location_basis=location_basis,
    )
    ctx.scene_state.add_finding(finding)
    session.finding_ids.append(finding_id)
    return {
        "ok": True,
        "finding_id": finding_id,
        "message": f"Finding {finding_id} registered ({type}, {severity}, {status}).",
        "n_findings": len(session.finding_ids),
        "location": location_values,
        "location_basis": location_basis,
        "measurement_flags": all_flags,
    }
