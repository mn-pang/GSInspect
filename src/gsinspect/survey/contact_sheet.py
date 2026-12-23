"""Contact-sheet assembly for survey stations."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw


def _label(img: Image.Image, text: str) -> Image.Image:
    draw = ImageDraw.Draw(img)
    draw.rectangle([2, 2, 7 * len(text) + 8, 18], fill=(0, 0, 0))
    draw.text((5, 4), text, fill=(255, 255, 0))
    return img


def make_contact_sheet(images: list[np.ndarray], records: list[dict[str, Any]],
                       path: str | Path, cfg: dict[str, Any]) -> None:
    """4 columns x 3 rows: 8 horizontal views, then 4 downward views."""
    cell_w, cell_h = (int(v) for v in cfg["cell"])
    cols, rows = int(cfg["cols"]), int(cfg["rows"])
    if len(images) != cols * rows:
        raise ValueError(f"expected {cols * rows} views, got {len(images)}")
    sheet = Image.new("RGB", (cell_w * cols, cell_h * rows), (0, 0, 0))
    for i, (rgb, rec) in enumerate(zip(images, records)):
        im = Image.fromarray((np.clip(rgb, 0, 1) * 255).astype(np.uint8))
        im = im.resize((cell_w, cell_h), Image.BILINEAR)
        text = f"{rec['id']} yaw={rec['yaw']:.0f} pitch={rec['pitch']:.0f}"
        im = _label(im, text)
        r, c = divmod(i, cols)
        sheet.paste(im, (c * cell_w, r * cell_h))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path)
