"""Free-space and height checks for candidate camera poses."""

from __future__ import annotations

import math
from typing import Any

from ..scene.freespace import FreeSpace


def check_reachable_detail(center: list[float] | tuple[float, float, float],
                           freespace: FreeSpace,
                           z_range_h: list[float]) -> dict[str, Any]:
    """Return detailed reachability fields without changing selection rules.

    ``free_ok`` is true only when the (x, y) grid cell is inside the grid and
    belongs to the free-space component.  ``height_ok`` is evaluated
    independently from the height range.  The legacy reason strings are kept
    in ``legacy_reason`` so existing callers see identical results.
    """
    try:
        x, y, z = (float(v) for v in center)
    except (TypeError, ValueError):
        return {
            "ok": False, "free_ok": False, "height_ok": False,
            "reason": "invalid_pose", "legacy_reason": "invalid_pose",
        }
    if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
        return {
            "ok": False, "free_ok": False, "height_ok": False,
            "reason": "invalid_pose", "legacy_reason": "invalid_pose",
        }
    ix = int(math.floor((x - freespace.origin[0]) / freespace.voxel_size))
    iy = int(math.floor((y - freespace.origin[1]) / freespace.voxel_size))
    z_lo = float(z_range_h[0])
    z_hi = float(z_range_h[1])
    height_ok = bool(z_lo <= z <= z_hi)
    if (ix < 0 or iy < 0 or ix >= freespace.free.shape[0]
            or iy >= freespace.free.shape[1]):
        return {
            "ok": False, "free_ok": False, "height_ok": height_ok,
            "reason": "grid_out_of_bounds",
            "legacy_reason": "unreachable_freespace",
        }
    if not bool(freespace.free[ix, iy]):
        return {
            "ok": False, "free_ok": False, "height_ok": height_ok,
            "reason": "not_free_cell",
            "legacy_reason": "unreachable_freespace",
        }
    if not height_ok:
        return {
            "ok": False, "free_ok": True, "height_ok": False,
            "reason": "height_out_of_range",
            "legacy_reason": "unreachable_z",
        }
    return {
        "ok": True, "free_ok": True, "height_ok": True,
        "reason": None, "legacy_reason": None,
    }


def check_reachable(center: list[float] | tuple[float, float, float],
                    freespace: FreeSpace,
                    z_range_h: list[float]) -> tuple[bool, str | None]:
    """Return ``(ok, reason)``; reason is None when the pose is reachable."""
    detail = check_reachable_detail(center, freespace, z_range_h)
    return bool(detail["ok"]), detail["legacy_reason"]
