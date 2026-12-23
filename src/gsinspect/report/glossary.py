"""Fixed vocabulary for findings, statuses and severities."""

from __future__ import annotations

from functools import lru_cache
from importlib.resources import files
from pathlib import Path
from typing import Any

import yaml


@lru_cache(maxsize=4)
def _load_text(path: str) -> str:
    return Path(path).read_text(encoding="utf-8")


def glossary_path(cfg: dict[str, Any] | None = None) -> Path:
    """Resolve the glossary file.

    ``report.glossary_file`` is written package-relative (``report/glossary.yaml``);
    an absolute path is honoured as-is.
    """
    cfg = cfg or {}
    configured = str(cfg.get("report", {}).get(
        "glossary_file", "report/glossary.yaml"))
    path = Path(configured)
    if path.is_absolute():
        return path
    # Strip the leading package directory when present.
    parts = path.parts
    if parts and parts[0] == "report":
        parts = parts[1:]
    resource = files("gsinspect.report")
    for part in parts:
        resource = resource.joinpath(part)
    return Path(str(resource))


def load_glossary(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    path = glossary_path(cfg)
    doc = yaml.safe_load(_load_text(str(path))) or {}
    for key in ("defect_types", "severities", "finding_status",
                "target_status"):
        if key not in doc:
            raise ValueError(f"glossary {path} missing {key!r}")
    return doc
