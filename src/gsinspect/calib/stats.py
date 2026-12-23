"""Small deterministic statistics helpers shared by calibration and tools."""

from __future__ import annotations

from typing import Any, Iterable

import numpy as np

DEFAULT_PERCENTILES = (0, 1, 5, 10, 25, 50, 75, 90, 95, 99, 100)


def _finite(values: Iterable[float]) -> np.ndarray:
    array = np.asarray(list(values), dtype=np.float64)
    return array[np.isfinite(array)]


def percentile_table(values: Iterable[float],
                     percentiles: Iterable[float] = DEFAULT_PERCENTILES
                     ) -> dict[str, Any]:
    """Return ``{"n": ..., "p50": ...}`` with string percentile keys."""
    array = _finite(values)
    table: dict[str, Any] = {"n": int(array.size)}
    if array.size == 0:
        for p in percentiles:
            table[_key(p)] = None
        table["mean"] = None
        return table
    for p in percentiles:
        table[_key(p)] = float(np.percentile(array, float(p)))
    table["mean"] = float(np.mean(array))
    table["min"] = float(np.min(array))
    table["max"] = float(np.max(array))
    return table


def _key(percentile: float) -> str:
    value = float(percentile)
    if value.is_integer():
        return f"p{int(value)}"
    return f"p{value:g}"


def value_to_percentile(value: float, values: Iterable[float]) -> float | None:
    """Fraction of baseline values at or below ``value`` (ties average)."""
    array = _finite(values)
    if array.size == 0 or value is None or not np.isfinite(value):
        return None
    below = int(np.sum(array < float(value)))
    equal = int(np.sum(array == float(value)))
    return float((below + 0.5 * equal) / array.size)


def tile_reduce(image: np.ndarray, tile_px: int,
                reducer: str = "median") -> tuple[np.ndarray, np.ndarray]:
    """Reduce an image to tiles; returns ``(values, counts)``.

    NaN pixels are ignored.  Tiles with no finite values are NaN.
    """
    image = np.asarray(image, dtype=np.float64)
    if image.ndim != 2:
        raise ValueError("tile_reduce expects a 2-D image")
    height, width = image.shape
    tile = max(1, int(tile_px))
    ny = (height + tile - 1) // tile
    nx = (width + tile - 1) // tile
    values = np.full((ny, nx), np.nan, dtype=np.float64)
    counts = np.zeros((ny, nx), dtype=np.int64)
    for iy in range(ny):
        for ix in range(nx):
            block = image[iy * tile:(iy + 1) * tile,
                          ix * tile:(ix + 1) * tile]
            finite = block[np.isfinite(block)]
            counts[iy, ix] = finite.size
            if finite.size == 0:
                continue
            if reducer == "median":
                values[iy, ix] = float(np.median(finite))
            elif reducer == "mean":
                values[iy, ix] = float(np.mean(finite))
            else:
                raise ValueError(f"unknown reducer {reducer!r}")
    return values, counts


def safe_ratio(numerator: float, denominator: float) -> float:
    denominator = float(denominator)
    if denominator <= 0:
        return 0.0
    return float(numerator) / denominator
