"""Shared context for agent-callable tools."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..scene.freespace import FreeSpace


@dataclass
class ToolContext:
    scene: str
    cfg: dict[str, Any]
    renderer: Any
    freespace: FreeSpace
    targets: dict[str, dict[str, Any]]
    run_dir: Path
    out_dir: Path
    frame: Any = None
    cloud: Any = None
    scene_state: Any = None
    session: Any = None
    vlm: Any = None

    @property
    def target(self) -> dict[str, Any]:
        if self.session is None:
            raise RuntimeError("tool requires an active TargetSession")
        return self.session.target

    def budget(self):
        if self.scene_state is None or self.session is None:
            raise RuntimeError("tool requires scene and session state")
        return self.scene_state.budget

    def require_budget(self) -> None:
        if self.scene_state is None or self.session is None:
            raise RuntimeError("tool requires scene and session state")


def tool_error(code: str, message: str, **extra: Any) -> dict[str, Any]:
    """Structured tool error; the agent loop never crashes on these."""
    return {
        "ok": False,
        "error": {"code": str(code), "message": str(message), **extra},
    }
