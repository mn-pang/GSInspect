"""Target-existence verification for rendered views."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from ..naming import safe_filename_component
from ..inventory.prompt import image_data_url
from .base import ToolContext

VERIFY_SCHEMA = {
    "type": "object",
    "properties": {
        "present": {"type": "boolean"},
        "note": {"type": "string"},
    },
    "required": ["present", "note"],
}


def _as_bool(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        text = value.strip().lower()
        if text in {"true", "yes", "1"}:
            return True
        if text in {"false", "no", "0"}:
            return False
    return None


def _crop_around(rgb: np.ndarray, centre: tuple[float, float],
                 margin: float, path: Path) -> Path:
    height, width = rgb.shape[:2]
    half = max(16, int(round(float(margin) * min(width, height))))
    cx = int(round(float(centre[0])))
    cy = int(round(float(centre[1])))
    cx = min(max(cx, 0), width - 1)
    cy = min(max(cy, 0), height - 1)
    x0 = max(0, cx - half)
    x1 = min(width, cx + half)
    y0 = max(0, cy - half)
    y1 = min(height, cy + half)
    crop = (np.clip(rgb[y0:y1, x0:x1], 0.0, 1.0) * 255).astype(np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(crop).save(path)
    return path


def _charge_extra_calls(ctx: ToolContext, count: int) -> None:
    if count <= 0 or ctx.scene_state is None or ctx.session is None:
        return
    entry = ctx.budget().target(ctx.session.target_id)
    entry.api_calls_used += int(count)
    entry.verify_calls_used += int(count)
    ctx.budget().scene_api_calls_used += int(count)


def verify_view_existence(ctx: ToolContext,
                          views: list[dict[str, Any]],
                          arrays: dict[str, dict[str, np.ndarray]],
                          ) -> str | None:
    """Annotate views with ``target_visible``/``visible_basis``.

    Geometry is checked first on the full-resolution depth/alpha probe.  If
    fewer than ``occlusion_visibility_min`` of the nine samples are visible,
    a centre crop is sent to the VLM (at most ``verify_vlm_calls`` per
    target); a VLM ``present=true`` overrides the geometry result.
    """
    if ctx.session is None or ctx.scene_state is None:
        return None
    planning = ctx.cfg.get("planning", {})
    tools_cfg = ctx.cfg.get("tools", {})
    threshold = float(planning.get("occlusion_visibility_min", 0.5))
    max_vlm_calls = int(tools_cfg.get("verify_vlm_calls", 2))
    margin = float(tools_cfg.get("verify_crop_margin", 0.25))
    target_name = str(ctx.target.get("name", "target"))
    session = ctx.session
    budget = ctx.budget()

    for view in views:
        ratio = float(view.get("geometry_visibility", 0.0))
        if ratio >= threshold:
            view["target_visible"] = True
            view["visible_basis"] = "geometry"
            view["note"] = f"geometry visibility {ratio:.2f} >= {threshold:.2f}"
            continue

        if (ctx.vlm is not None and session.verify_calls < max_vlm_calls
                and budget.remaining_calls(session.target_id) >= 1):
            if not budget.reserve_calls(session.target_id, 1, verify=True):
                view["target_visible"] = False
                view["visible_basis"] = "geometry"
                view["note"] = "verification call budget exhausted; keeping the geometry result"
                continue
            session.verify_calls += 1
            crop_path = (Path(ctx.out_dir) / "views" / "verify"
                         / f"{safe_filename_component(view['id'])}.png")
            arrays_for_view = arrays.get(str(view["id"]))
            if arrays_for_view is None:
                view["target_visible"] = False
                view["visible_basis"] = "geometry"
                view["note"] = "missing images for verification; keeping the geometry result"
                continue
            _crop_around(arrays_for_view["rgb"],
                         tuple(view.get("target_centre_px", (0.0, 0.0))),
                         margin, crop_path)
            view["verify_image"] = str(crop_path.relative_to(ctx.run_dir)) \
                if crop_path.is_relative_to(ctx.run_dir) else str(crop_path)
            prompt = (
                f"This is a central crop from an indoor 3DGS render, used to verify "
                f"whether \"{target_name}\" actually appears in the image. "
                "Answer only: is the object near the centre of this crop? "
                "Return a JSON object "
                '{"present": true/false, "note": "one sentence describing what you see"}. '
                "Return present=false if unclear or uncertain."
            )
            messages = [{
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url",
                     "image_url": {"url": image_data_url(crop_path)}},
                ],
            }]
            try:
                response = ctx.vlm.chat(
                    messages, schema=VERIFY_SCHEMA,
                    meta=f"verify/{ctx.scene}/{session.target_id}/{view['id']}")
                _charge_extra_calls(ctx, max(0, int(response.n_requests) - 1))
                data = response.data or {}
                present = _as_bool(data.get("present"))
                note = str(data.get("note", "")).strip()
                if present is True:
                    view["target_visible"] = True
                    view["visible_basis"] = "vlm"
                    view["note"] = note or "VLM marked the target present"
                elif present is False:
                    view["target_visible"] = False
                    view["visible_basis"] = "vlm"
                    view["note"] = note or "VLM marked the target absent"
                else:
                    view["target_visible"] = "unknown"
                    view["visible_basis"] = "vlm"
                    view["note"] = note or "VLM reply is missing the present field"
            except Exception as exc:  # fail soft: keep the view and log it
                view["target_visible"] = "unknown"
                view["visible_basis"] = "vlm_error"
                view["note"] = f"existence verification failed: {type(exc).__name__}: {exc}"
            continue

        view["target_visible"] = False
        view["visible_basis"] = "geometry"
        view["note"] = ("geometry visibility "
                        f"{ratio:.2f} < {threshold:.2f}; verification budget exhausted or VLM not configured")

    visible = [view for view in views
               if view.get("target_visible") is True]
    if views and not visible:
        return ("The target is not visible in any view; the registered centre may be inaccurate. "
                "Try another direction or call close_target(unreachable).")
    return None
