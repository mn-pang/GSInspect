"""Visualisations for the inventory stage: bbox overlays and top view."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ..fonts import load_font

from ..naming import safe_filename_component
from ..scene.freespace import FreeSpace
from ..scene.occupancy import Occupancy

KIND_COLORS = {
    "object": (220, 30, 30),
    "wall": (30, 90, 220),
    "floor": (30, 140, 60),
    "ceiling": (140, 60, 200),
    "region": (230, 130, 0),
}


def _font(cfg: dict[str, Any], size: int) -> ImageFont.FreeTypeFont:
    return load_font(cfg, size)


def draw_bbox_overlays(views: list[dict[str, Any]],
                       entries: list[dict[str, Any]],
                       run_dir: str | Path,
                       out_dir: str | Path,
                       cfg: dict[str, Any]) -> int:
    """Copy each view and draw all inventory boxes on it.

    ``entries`` must carry ``view_id``, ``bbox``, ``name``, ``kind_hint`` and
    ``position_confidence``.  Boxes are numbered by their position in
    ``entries`` (1-based) so the same index appears in the stats tables.
    """
    run_dir = Path(run_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    font = _font(cfg, int(cfg.get("bbox_label_size_px", 20)))
    by_view: dict[str, list[tuple[int, dict[str, Any]]]] = {}
    for index, entry in enumerate(entries, 1):
        by_view.setdefault(entry["view_id"], []).append((index, entry))

    for view in views:
        source = run_dir / view["images"]["rgb"]
        image = Image.open(source).convert("RGB")
        draw = ImageDraw.Draw(image)
        for index, entry in by_view.get(view["id"], []):
            x0, y0, x1, y1 = entry["bbox"]
            colour = KIND_COLORS.get(entry.get("kind_hint", "object"),
                                     KIND_COLORS["object"])
            draw.rectangle([x0, y0, x1, y1], outline=colour, width=3)
            confidence = entry.get("position_confidence", "high")
            suffix = "?" if confidence in ("low", "failed") else ""
            label = f"#{index}{suffix} {entry['name']}"
            left, top, right, bottom = draw.textbbox((0, 0), label, font=font)
            tw, th = right - left, bottom - top
            tx = min(max(0, x0), max(0, image.width - tw - 6))
            ty = max(0, y0 - th - 6)
            draw.rectangle([tx, ty, tx + tw + 6, ty + th + 6],
                           fill=(255, 255, 255))
            draw.text((tx + 3, ty + 3), label, fill=colour, font=font)
        image.save(out_dir / f"{safe_filename_component(view['id'])}.png")
    return len(views)


def _wall_segment(normal: np.ndarray, offset: float, z_mid: float,
                  xmin: float, xmax: float, ymin: float, ymax: float):
    nx, ny, nz = float(normal[0]), float(normal[1]), float(normal[2])
    norm_xy = float(np.hypot(nx, ny))
    if norm_xy < 1e-6:
        return None
    c = offset - nz * z_mid
    points: list[tuple[float, float]] = []
    if abs(nx) > 1e-9:
        for y in (ymin, ymax):
            x = (c - ny * y) / nx
            if xmin - 1e-9 <= x <= xmax + 1e-9:
                points.append((x, y))
    if abs(ny) > 1e-9:
        for x in (xmin, xmax):
            y = (c - nx * x) / ny
            if ymin - 1e-9 <= y <= ymax + 1e-9:
                points.append((x, y))
    if len(points) < 2:
        return None
    points = sorted(set((round(x, 9), round(y, 9)) for x, y in points))
    best = None
    for i in range(len(points)):
        for j in range(i + 1, len(points)):
            d = (points[i][0] - points[j][0]) ** 2 + (points[i][1] - points[j][1]) ** 2
            if best is None or d > best[0]:
                best = (d, points[i], points[j])
    return best[1], best[2]


def draw_annotated_overview(path: str | Path, occ: Occupancy,
                            freespace: FreeSpace,
                            targets: list[dict[str, Any]], scene: str,
                            coverage_text: str,
                            cfg: dict[str, Any]) -> None:
    """Top view with free space, object centres and surface sketches."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    nx, ny, _ = occ.shape
    rgb = np.ones((nx, ny, 3), dtype=np.float32)
    rgb[freespace.outline] = (0.82, 0.82, 0.82)
    rgb[freespace.obstacles] = (0.35, 0.35, 0.35)
    rgb[freespace.free] = (0.55, 0.85, 0.55)
    extent = [
        occ.origin[0], occ.origin[0] + nx * occ.voxel_size,
        occ.origin[1], occ.origin[1] + ny * occ.voxel_size,
    ]
    xmin, xmax, ymin, ymax = extent
    figsize = float(cfg.get("overview_figsize", 12))
    label_fontsize = float(cfg.get("overview_label_fontsize", 6.5))
    label_min_views = int(cfg.get("overview_label_min_views", 2))
    fig, ax = plt.subplots(figsize=(figsize, figsize), dpi=110)
    ax.imshow(np.transpose(rgb, (1, 0, 2)), origin="lower", extent=extent,
              interpolation="nearest")

    for target in targets:
        kind = target.get("kind", "object")
        if kind == "wall" and target.get("plane"):
            plane = target["plane"]
            seg = _wall_segment(np.asarray(plane["normal"], dtype=float),
                                float(plane["offset"]), 0.5,
                                xmin, xmax, ymin, ymax)
            if seg is not None:
                (x0, y0), (x1, y1) = seg
                ax.plot([x0, x1], [y0, y1], color=(0.17, 0.35, 0.86),
                        linewidth=2.0)
                cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
                ax.annotate(f"{target['id']} {target.get('name', 'wall')}",
                            (cx, cy), fontsize=8, color=(0.1, 0.2, 0.7),
                            ha="center", va="center",
                            bbox=dict(boxstyle="round,pad=0.15",
                                      fc="white", ec="none", alpha=0.7))
            continue
        if kind in ("floor", "ceiling"):
            ax.plot([xmin, xmax, xmax, xmin, xmin],
                    [ymin, ymin, ymax, ymax, ymin],
                    color=(0.1, 0.55, 0.2), linewidth=1.0, linestyle="--")
            continue
        if target.get("center") is None:
            continue
        cx, cy, _ = target["center"]
        confidence = target.get("position_confidence", "high")
        if confidence == "high":
            colour, marker = (0.77, 0.16, 0.16), "o"
        elif confidence == "low":
            colour, marker = (0.95, 0.55, 0.1), "o"
        else:
            colour, marker = (0.5, 0.5, 0.5), "x"
        seen = len(target.get("seen_in", []))
        major = kind != "object" or seen >= label_min_views
        ax.plot(cx, cy, marker=marker, color=colour,
                markersize=(6 if major else 3),
                markerfacecolor="none" if confidence == "low" else colour,
                alpha=1.0 if major else 0.55)
        if major:
            ax.annotate(f"{target['id']} {target.get('name', '')}",
                        (cx, cy), xytext=(4, 4), textcoords="offset points",
                        fontsize=label_fontsize, color=colour)

    ax.set_xlabel("x [H]")
    ax.set_ylabel("y [H]")
    ax.set_title(
        f"{scene}: inventory targets (single-view objects are drawn as points only; names in inventory.json)\n"
        f"{coverage_text}", fontsize=10)
    ax.set_aspect("equal")
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
