"""Environment snapshot for reproducibility.

Every run directory records the interpreter, GPU and library versions that
produced its results.  The snapshot is intentionally small and JSON-only; it
never contains the API key.
"""

from __future__ import annotations

import json
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any


def _package_version(name: str) -> str | None:
    try:
        import importlib.metadata as metadata
        return metadata.version(name)
    except Exception:
        return None


def _nvidia_smi() -> dict[str, Any]:
    try:
        out = subprocess.run(
            ["nvidia-smi",
             "--query-gpu=name,driver_version,memory.total,compute_cap",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10, check=False)
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}
    text = (out.stdout or "").strip()
    if out.returncode != 0 or not text:
        return {"error": (out.stderr or text or "nvidia-smi failed").strip()}
    rows = []
    for line in text.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) >= 4:
            rows.append({
                "name": parts[0],
                "driver_version": parts[1],
                "memory_total_mib": _to_number(parts[2]),
                "compute_capability": parts[3],
            })
    return {"gpus": rows}


def _to_number(value: str) -> Any:
    try:
        number = float(value)
        return int(number) if number.is_integer() else number
    except (TypeError, ValueError):
        return value


def _torch_info() -> dict[str, Any]:
    try:
        import torch
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}
    info: dict[str, Any] = {
        "version": torch.__version__,
        "cuda_build": torch.version.cuda,
        "cuda_available": bool(torch.cuda.is_available()),
    }
    if torch.cuda.is_available():
        try:
            props = torch.cuda.get_device_properties(0)
            info.update({
                "device_name": props.name,
                "compute_capability": f"sm_{props.major}{props.minor}",
                "memory_total_mib": round(props.total_memory / 2 ** 20, 1),
                "device_count": torch.cuda.device_count(),
                "arch_list": list(torch.cuda.get_arch_list()),
            })
        except Exception as exc:
            info["device_error"] = f"{type(exc).__name__}: {exc}"
    return info


def _model_list(vlm: Any) -> dict[str, Any]:
    """Ask the backend for its model list; failures are recorded, not raised."""
    if vlm is None:
        return {"queried": False}
    client = getattr(vlm, "client", None)
    if client is None:
        return {"queried": False, "reason": "backend has no client"}
    try:
        response = client.models.list()
        ids = []
        for item in getattr(response, "data", []) or []:
            ids.append(getattr(item, "id", str(item)))
        return {"queried": True, "ids": sorted(ids)}
    except Exception as exc:
        return {"queried": False,
                "error": f"{type(exc).__name__}: {exc}"}


def collect_env_snapshot(cfg: dict[str, Any] | None = None,
                         vlm: Any = None) -> dict[str, Any]:
    cfg = cfg or {}
    agent_cfg = cfg.get("agent", {})
    vlm_cfg = cfg.get("vlm", {})
    return {
        "python": {
            "version": platform.python_version(),
            "executable": sys.executable,
            "implementation": platform.python_implementation(),
        },
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
        },
        "torch": _torch_info(),
        "gsplat": {"version": _package_version("gsplat")},
        "packages": {
            name: _package_version(name)
            for name in ("numpy", "scipy", "matplotlib", "Pillow", "PyYAML",
                         "plyfile", "openai", "httpx2", "httpcore2",
                         "brotli", "pytest")
        },
        "gpu_driver": _nvidia_smi(),
        "vlm": {
            "backend": vlm_cfg.get("backend"),
            "configured_model": agent_cfg.get("model",
                                              vlm_cfg.get("model")),
            "models": _model_list(vlm),
        },
    }


def write_env_snapshot(path: str | Path, cfg: dict[str, Any] | None = None,
                       vlm: Any = None) -> dict[str, Any]:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    snapshot = collect_env_snapshot(cfg, vlm)
    path.write_text(json.dumps(snapshot, ensure_ascii=False, indent=2),
                    encoding="utf-8")
    return snapshot
