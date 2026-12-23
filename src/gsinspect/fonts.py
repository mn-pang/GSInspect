"""Font discovery for image annotations and report figures."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PIL import ImageFont

_CANDIDATES = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
    "/Library/Fonts/Arial.ttf",
    "C:/Windows/Fonts/arial.ttf",
)


def load_font(cfg: dict[str, Any] | None, size: int,
              default_index: int = 0) -> ImageFont.FreeTypeFont:
    """Return a usable PIL font, falling back to PIL's built-in font."""
    cfg = cfg or {}
    configured = str(cfg.get("font_path", "") or "")
    index = int(cfg.get("font_index", default_index))
    paths = ([configured] if configured else []) + list(_CANDIDATES)
    seen: set[str] = set()
    for path in paths:
        if not path or path in seen:
            continue
        seen.add(path)
        if not Path(path).exists():
            continue
        try:
            return ImageFont.truetype(path, size=size, index=index)
        except Exception:
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()
