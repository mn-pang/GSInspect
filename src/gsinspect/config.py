"""Configuration loading.

All numeric parameters live in ``configs/``; ``scenes.yaml`` holds the scene
table and per-scene overrides.  Paths inside the config files are interpreted
relative to the repository root.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

PACKAGE_DIR = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_DIR.parents[1]


def _deep_update(base: dict[str, Any], extra: dict[str, Any]) -> dict[str, Any]:
    for key, value in extra.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _deep_update(base[key], value)
        else:
            base[key] = copy.deepcopy(value)
    return base


def load_yaml(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"config file must contain a mapping: {path}")
    return data


def load_scene_config(
    scene: str,
    *,
    config_dir: str | Path | None = None,
    cli_up: list[float] | None = None,
) -> dict[str, Any]:
    """Merge ``default.yaml`` with the scene entry of ``scenes.yaml``.

    Returns a flat-ish dict with keys ``scene``, ``ply``, and the merged
    configuration.  ``ply`` is resolved to an absolute path.
    """
    config_dir = Path(config_dir) if config_dir is not None else REPO_ROOT / "configs"
    defaults = load_yaml(config_dir / "default.yaml")
    scenes = load_yaml(config_dir / "scenes.yaml").get("scenes", {})
    if scene not in scenes:
        raise KeyError(f"scene {scene!r} not found in {config_dir / 'scenes.yaml'}")
    scene_cfg = scenes[scene] or {}
    cfg = _deep_update(copy.deepcopy(defaults), scene_cfg)
    cfg["scene"] = scene
    ply = Path(scene_cfg.get("ply", f"data/{scene}.ply"))
    if not ply.is_absolute():
        ply = REPO_ROOT / ply
    cfg["ply"] = str(ply.resolve())
    if cli_up is not None:
        cfg["up"] = [float(v) for v in cli_up]
    return cfg


def dump_config(cfg: dict[str, Any], path: str | Path) -> None:
    """Write the effective configuration used for a run."""
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)
