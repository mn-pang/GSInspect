"""Inventory prompt loading and per-station message construction."""

from __future__ import annotations

import base64
from importlib.resources import files
from pathlib import Path
from typing import Any


def load_inventory_prompt() -> str:
    return files("gsinspect.vlm.prompts").joinpath("inventory.md").read_text(
        encoding="utf-8")


def image_data_url(path: str | Path) -> str:
    path = Path(path)
    mime = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{encoded}"


def station_messages(views: list[dict[str, Any]], run_dir: str | Path,
                     prompt: str | None = None) -> list[dict[str, Any]]:
    """Build one user message with a label + image pair per survey view."""
    prompt = prompt or load_inventory_prompt()
    run_dir = Path(run_dir)
    content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
    for view in sorted(views, key=lambda v: v["id"]):
        label = (f"Image {view['id']}: yaw={view['yaw']:.0f} deg, "
                 f"pitch={view['pitch']:.0f} deg, "
                 f"size {view['width']}x{view['height']}.")
        content.append({"type": "text", "text": label})
        content.append({
            "type": "image_url",
            "image_url": {"url": image_data_url(run_dir / view["images"]["rgb"])},
        })
    return [{"role": "user", "content": content}]
