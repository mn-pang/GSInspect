#!/usr/bin/env python
"""Build the reproducible example run in ``examples/walkthrough/example_run``.

The script uses the bundled synthetic room and a deterministic offline VLM
stub, so it needs no API key. It runs every stage (normalize, survey,
inventory, baseline, agent, report) and sanitizes machine-specific absolute
paths in the copied artifacts.

Usage:
    python examples/build_walkthrough.py
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gsinspect.config import load_scene_config  # noqa: E402
from gsinspect.inventory.pipeline import run_inventory  # noqa: E402
from gsinspect.render.camera import intrinsics, project_points  # noqa: E402
from gsinspect.scene.frame import Frame  # noqa: E402
from gsinspect.vlm.base import VLMResponse  # noqa: E402

SCENE = "example"
SCENE_PLY = ROOT / "examples" / "example_scene" / "example.ply"
WALKTHROUGH = ROOT / "examples" / "walkthrough"
FINAL_RUN = WALKTHROUGH / "example_run"

# Known geometry of the synthetic room (canonical frame, H units).
OBJECTS = {
    "table": {
        "center": [0.0, 0.0, 0.42],
        "half": [0.42, 0.26, 0.03],
        "materials": ["wood"],
    },
    "red box": {
        "center": [-0.10, 0.02, 0.52],
        "half": [0.12, 0.09, 0.06],
        "materials": ["plastic"],
    },
    "blue chair": {
        "center": [0.95, -0.60, 0.30],
        "half": [0.18, 0.25, 0.30],
        "materials": ["fabric", "wood"],
    },
}


def _run(args: list[str], **kwargs) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, *args], cwd=ROOT, check=True,
                          text=True, capture_output=True, **kwargs)


def _project_box(view: dict[str, Any], center: list[float],
                 half: list[float]) -> list[int] | None:
    result = _project_box_detail(view, center, half)
    return None if result is None else result[0]


def _project_box_detail(view: dict[str, Any], center: list[float],
                        half: list[float]) -> tuple[list[int], bool] | None:
    c = np.asarray(center, dtype=np.float64)
    h = np.asarray(half, dtype=np.float64)
    corners = np.array([
        [c[0] + sx * h[0], c[1] + sy * h[1], c[2] + sz * h[2]]
        for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)
    ])
    width, height = int(view["width"]), int(view["height"])
    K = intrinsics(float(view["fov"]), width, height)
    u, v, z = project_points(np.asarray(view["pose"], dtype=np.float64),
                             corners, K)
    if not np.all(z > 0.05):
        return None
    x0, x1 = float(np.min(u)), float(np.max(u))
    y0, y1 = float(np.min(v)), float(np.max(v))
    if x1 <= 0 or y1 <= 0 or x0 >= width or y0 >= height:
        return None
    clipped = (x0 < 0 or y0 < 0 or x1 > width or y1 > height)
    x0, x1 = max(0.0, x0), min(float(width), x1)
    y0, y1 = max(0.0, y0), min(float(height), y1)
    if x1 - x0 < 10 or y1 - y0 < 10:
        return None
    return ([int(round(x0)), int(round(y0)), int(round(x1)), int(round(y1))],
            clipped)


def _build_inventory_payloads(run_dir: Path) -> dict[str, dict[str, Any]]:
    views = json.loads((run_dir / "01_survey" / "views.json").read_text(
        encoding="utf-8"))
    frame_doc = json.loads((run_dir / "00_normalize" / "frame.json").read_text(
        encoding="utf-8"))
    frame = Frame.from_dict(frame_doc["frame"])
    # OBJECTS centres are given in the reconstruction frame of the toy scene.
    objects_canon = {
        name: {
            "center": frame.recon_to_canon(
                np.asarray(spec["center"], dtype=np.float64)).tolist(),
            "half": list(spec["half"]),
            "materials": list(spec["materials"]),
        }
        for name, spec in OBJECTS.items()
    }
    # For each object pick up to two views across all stations with the best
    # projected boxes (boxes fully inside the frame are preferred).
    chosen: list[dict[str, Any]] = []
    for name, spec in objects_canon.items():
        candidates = []
        for view in views:
            result = _project_box_detail(view, spec["center"], spec["half"])
            if result is None:
                continue
            box, clipped = result
            area = (box[2] - box[0]) * (box[3] - box[1])
            score = area * (0.5 if clipped else 1.0)
            candidates.append((score, view, box))
        candidates.sort(key=lambda item: item[0], reverse=True)
        for _score, view, box in candidates[:2]:
            chosen.append({
                "station": str(view["station"]),
                "view_id": view["id"], "name": name, "bbox": box,
                "materials": spec["materials"], "kind_hint": "object",
                "anomaly": None, "confidence": 0.9,
            })

    by_station: dict[str, list[dict[str, Any]]] = {}
    for view in views:
        by_station.setdefault(str(view["station"]), []).append(view)
    payloads: dict[str, dict[str, Any]] = {}
    for station, station_views in sorted(by_station.items()):
        entries = [dict(entry) for entry in chosen
                   if entry["station"] == station]
        horizontal = [v for v in station_views if float(v["pitch"]) == 0.0]
        downward = [v for v in station_views if float(v["pitch"]) < 0.0]
        if horizontal:
            view = horizontal[0]
            entries.append({
                "view_id": view["id"], "name": "wall",
                "bbox": [0, 8, int(view["width"]), int(view["height"]) - 12],
                "materials": ["textureless"], "kind_hint": "wall",
                "anomaly": None, "confidence": 0.8,
            })
        if downward:
            view = downward[0]
            entries.append({
                "view_id": view["id"], "name": "floor",
                "bbox": [12, 16, int(view["width"]) - 12,
                         int(view["height"]) - 8],
                "materials": ["textureless"], "kind_hint": "floor",
                "anomaly": None, "confidence": 0.8,
            })
        payloads[station] = {"objects": entries}
    return payloads


class DemoInventoryVLM:
    model = "scripted-demo-vlm"

    def __init__(self, payloads: dict[str, dict[str, Any]]):
        self.payloads = payloads

    def chat(self, messages, *, schema=None, meta=None, tools=None,
             tool_choice=None):
        station = str(meta or "").split("/")[-1]
        payload = self.payloads.get(station, {"objects": []})
        text = json.dumps(payload, ensure_ascii=False)
        return VLMResponse(
            text=text, data=payload, model=self.model,
            usage={"prompt_tokens": 1200, "completion_tokens": 180,
                   "total_tokens": 1380},
            latency_s=0.0, cached=False, n_requests=1)


def _last_tool_result(messages: list[dict[str, Any]]) -> dict[str, Any]:
    for message in reversed(messages):
        if message.get("role") != "tool":
            continue
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            if part.get("type") != "text":
                continue
            text = str(part.get("text", ""))
            start = text.find("{")
            if start < 0:
                continue
            try:
                value, _ = json.JSONDecoder().raw_decode(text[start:])
            except json.JSONDecodeError:
                continue
            if isinstance(value, dict):
                return value
    return {}


def _call(call_id: str, name: str, **arguments: Any) -> dict[str, Any]:
    return {"id": call_id, "name": name,
            "arguments": json.dumps(arguments, ensure_ascii=False)}


class DemoAgentVLM:
    model = "scripted-demo-vlm"

    def __init__(self, run_dir: Path, featured_name: str = "red box"):
        self.run_dir = Path(run_dir)
        self.featured_name = featured_name
        self.calls: dict[str, int] = {}
        self.targets: dict[str, dict[str, Any]] = {}
        self.featured_id: str | None = None

    def _load_targets(self) -> None:
        if self.targets:
            return
        doc = json.loads(
            (self.run_dir / "04_agent" / "inventory_merged.json").read_text(
                encoding="utf-8"))
        for target in doc.get("targets", []):
            self.targets[str(target["id"])] = target
        for target_id, target in sorted(self.targets.items()):
            if target.get("kind") == "object" and \
                    target.get("name") == self.featured_name:
                self.featured_id = target_id
                break

    def chat(self, messages, *, schema=None, meta=None, tools=None,
             tool_choice=None):
        meta = str(meta or "")
        if meta.startswith("verify/"):
            payload = {"present": True, "note": "scripted demo verification"}
            return VLMResponse(
                text=json.dumps(payload), data=payload, model=self.model,
                usage={"prompt_tokens": 120, "completion_tokens": 20,
                       "total_tokens": 140}, latency_s=0.0, n_requests=1)
        self._load_targets()
        target_id = meta.split("/")[-2] if "/" in meta else "unknown"
        target = self.targets.get(target_id, {})
        index = self.calls.get(target_id, 0)
        self.calls[target_id] = index + 1
        last = _last_tool_result(messages)
        prefix = f"{target_id}_r{index}"
        kind = str(target.get("kind", ""))
        name = str(target.get("name", ""))

        tool_calls: list[dict[str, Any]] = []
        if kind == "surface":
            if index == 0:
                tool_calls = [_call(f"{prefix}_planarity", "planarity",
                                    target_id=target_id)]
            else:
                flags = (last.get("measurement") or {}).get("flags") or []
                verdict = "defect" if flags else "pass"
                summary = ("Planarity measurement reports non-planar cells."
                           if flags else
                           "Surface is flat within the configured tolerance.")
                tool_calls = [_call(f"{prefix}_close", "close_target",
                                    target_id=target_id, verdict=verdict,
                                    summary=summary)]
        elif target_id == self.featured_id:
            if index == 0:
                tool_calls = [_call(f"{prefix}_orbit", "orbit",
                                    target_id=target_id, n_azimuth=4,
                                    elevations=[0.0])]
            elif index == 1:
                views = last.get("views") or []
                if not views:
                    tool_calls = [_call(f"{prefix}_close", "close_target",
                                        target_id=target_id,
                                        verdict="unreachable",
                                        summary="No reachable view was found.")]
                else:
                    view_id = str(views[0]["id"])
                    tool_calls = [_call(f"{prefix}_depth", "show_depth",
                                        view_id=view_id,
                                        bbox=[80, 50, 240, 190])]
            elif index == 2:
                # The last tool result is the show_depth measurement; find the
                # evidence view id from the orbit views in the messages.
                views = self._orbit_views(messages)
                view_id = str(views[0]["id"]) if views else ""
                measurement_id = last.get("measurement_id")
                if view_id and measurement_id:
                    tool_calls = [_call(
                        f"{prefix}_finding", "record_finding",
                        target_id=target_id, type="blur", severity="medium",
                        status="suspected", evidence_views=[view_id],
                        hypothesis=("The region appears locally blurred; "
                                    "Gaussian density may be low near the surface."),
                        measurements=[str(measurement_id)])]
                else:
                    tool_calls = [_call(f"{prefix}_close", "close_target",
                                        target_id=target_id, verdict="pass",
                                        summary="No clear defect.")]
            elif index == 3:
                if last.get("ok"):
                    tool_calls = [_call(
                        f"{prefix}_close", "close_target",
                        target_id=target_id, verdict="suspected",
                        summary=("Local blur was recorded as a suspected "
                                 "finding; see the evidence and depth image."))]
                else:
                    tool_calls = [_call(f"{prefix}_close", "close_target",
                                        target_id=target_id, verdict="pass",
                                        summary="No clear defect.")]
            else:
                tool_calls = [_call(f"{prefix}_close", "close_target",
                                    target_id=target_id, verdict="pass",
                                    summary="Inspection complete.")]
        else:
            if index == 0:
                tool_calls = [_call(f"{prefix}_orbit", "orbit",
                                    target_id=target_id, n_azimuth=4,
                                    elevations=[0.0])]
            else:
                views = last.get("views") or []
                if views:
                    tool_calls = [_call(f"{prefix}_close", "close_target",
                                        target_id=target_id, verdict="pass",
                                        summary="Object looks consistent from the orbit views.")]
                else:
                    tool_calls = [_call(f"{prefix}_close", "close_target",
                                        target_id=target_id,
                                        verdict="unreachable",
                                        summary="No reachable view was found.")]
        return VLMResponse(
            text="", data=None, model=self.model,
            usage={"prompt_tokens": 900, "completion_tokens": 90,
                   "total_tokens": 990},
            latency_s=0.0, n_requests=1, tool_calls=tool_calls)

    @staticmethod
    def _orbit_views(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        for message in messages:
            if message.get("role") != "tool":
                continue
            content = message.get("content")
            if not isinstance(content, list):
                continue
            for part in content:
                if part.get("type") != "text":
                    continue
                text = str(part.get("text", ""))
                start = text.find("{")
                if start < 0:
                    continue
                try:
                    value, _ = json.JSONDecoder().raw_decode(text[start:])
                except json.JSONDecodeError:
                    continue
                if isinstance(value, dict) and value.get("views"):
                    return value["views"]
        return []


def _sanitize(root: Path) -> None:
    import re

    replacements = [
        (str(ROOT) + "/", ""),
        (str(ROOT), "."),
    ]
    temp_pattern = re.compile(
        r"/tmp/gsinspect_walkthrough_[^/\s]+/example/\d{8}-\d{6}")
    suffixes = {".json", ".jsonl", ".yaml", ".yml", ".log", ".html",
                ".txt", ".md", ".csv"}
    for path in root.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in suffixes:
            continue
        text = path.read_text(encoding="utf-8")
        updated = text
        for old, new in replacements:
            updated = updated.replace(old, new)
        updated = temp_pattern.sub("examples/walkthrough/example_run", updated)
        if updated != text:
            path.write_text(updated, encoding="utf-8")


def _make_figures(run_dir: Path) -> None:
    """Create README preview figures inside ``run_dir/../figures``."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    figures_dir = run_dir.parent / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    # ---- stage 3: baseline summary -------------------------------------
    baseline = json.loads((run_dir / "04_agent" / "scene_baseline.json")
                          .read_text(encoding="utf-8"))
    inventory = json.loads((run_dir / "02_inventory" / "inventory.json")
                           .read_text(encoding="utf-8"))
    names = {str(t["id"]): str(t.get("name")) for t in inventory["targets"]}
    spread = baseline.get("depth_spread", {})
    pct = spread.get("percentiles", {})
    keys = ["p10", "p25", "p50", "p75", "p90", "p95"]
    values = [float(pct.get(key) or 0.0) for key in keys]
    rows = (baseline.get("object_stats") or {}).get("rows", {})
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), dpi=130)
    axes[0].bar(keys, values, color="#4c78a8")
    axes[0].set_title("Depth-spread baseline (survey tiles)")
    axes[0].set_ylabel("relative spread")
    for ax in axes:
        ax.grid(axis="y", alpha=0.25)
    labels = [f"{tid}\n{names.get(tid, tid)}" for tid in sorted(rows)]
    densities = [float(rows[tid].get("density", 0.0)) for tid in sorted(rows)]
    axes[1].bar(labels, densities, color="#f58518")
    axes[1].set_title("Object density baseline (Gaussians / H^3)")
    axes[1].set_ylabel("density")
    cross = baseline.get("cross_view", {})
    fig.suptitle(
        f"Scene baseline (no VLM calls): {spread.get('n_tiles', 0)} depth tiles, "
        f"{cross.get('pairs_accepted', 0)} cross-view pairs accepted",
        fontsize=10)
    fig.tight_layout()
    fig.savefig(figures_dir / "stage3_baseline.png", bbox_inches="tight")
    plt.close(fig)

    # ---- stage 4: agent tool workflow ----------------------------------
    panels = [
        (run_dir / "05_report" / "assets" / "F001_survey.png",
         "Survey context (target boxed)"),
        (run_dir / "04_agent" / "views" / "o01" / "v00_e+00_rgb.png",
         "Agent orbit view o01_v00_e+00"),
        (run_dir / "04_agent" / "views" / "depth"
         / "depth01_o01_v00_e+00_depth.png", "Tool: show_depth (depth)"),
        (run_dir / "04_agent" / "views" / "depth"
         / "depth01_o01_v00_e+00_alpha.png", "Tool: show_depth (opacity)"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(9, 6.4), dpi=130,
                             facecolor="#f6f8fa")
    for ax, (path, title) in zip(axes.ravel(), panels):
        if path.exists():
            image = Image.open(path).convert("RGB")
            ax.imshow(image)
            ax.patch.set_facecolor("#d0d7de")
            for spine in ax.spines.values():
                spine.set_visible(True)
                spine.set_color("#8c959f")
            ax.set_xticks([])
            ax.set_yticks([])
        else:
            ax.text(0.5, 0.5, "missing", ha="center", va="center")
            ax.axis("off")
        ax.set_title(title, fontsize=10)
    fig.suptitle("Agent inspection of o01 (red box): orbit, measurement, finding",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(figures_dir / "stage4_agent_workflow.png",
                bbox_inches="tight")
    plt.close(fig)

    # ---- stage 5: report preview ---------------------------------------
    states = json.loads((run_dir / "04_agent" / "target_states.json")
                        .read_text(encoding="utf-8")).get("states", [])
    counts: dict[str, int] = {}
    for state in states:
        counts[str(state.get("status"))] = counts.get(
            str(state.get("status")), 0) + 1
    findings = json.loads((run_dir / "04_agent" / "findings.json")
                          .read_text(encoding="utf-8")).get("findings", [])
    fig = plt.figure(figsize=(10, 7.8), dpi=130, facecolor="white")
    fig.text(0.04, 0.95, "3DGS Scene Inspection Report: example",
             fontsize=17, fontweight="bold", color="#1f2328")
    summary = "  |  ".join(f"{key}: {counts.get(key, 0)}"
                            for key in ("pass", "defect", "suspected",
                                        "unreachable", "not_inspected",
                                        "error"))
    fig.text(0.04, 0.91, summary, fontsize=10, color="#57606a")
    fig.text(0.04, 0.875,
             f"Queued targets: {len(states)}   Findings: {len(findings)}   "
             "Report sections: overview · checklist · findings · surfaces · "
             "coverage · appendix",
             fontsize=9, color="#57606a")
    ax_map = fig.add_axes([0.05, 0.43, 0.38, 0.38])
    map_path = run_dir / "05_report" / "assets" / "overview_map.png"
    if map_path.exists():
        ax_map.imshow(Image.open(map_path).convert("RGB"))
    ax_map.set_title("1. Scene overview", fontsize=10)
    ax_map.axis("off")
    ax_card = fig.add_axes([0.55, 0.43, 0.38, 0.38])
    evidence_path = run_dir / "05_report" / "assets" / "F001_evidence_0.png"
    if evidence_path.exists():
        ax_card.imshow(Image.open(evidence_path).convert("RGB"))
    ax_card.set_title("3. Finding card F001 (suspected blur)", fontsize=10)
    ax_card.axis("off")
    lines = [
        "2. Checklist: per-target status, queue reason, directions, budget",
        "4. Surface checks: planarity RMS / P95 / heatmaps",
        "5. Suspected unobserved regions: listed separately",
        "6. Coverage notes: direction coverage and uninspected targets",
        "7. Appendix: token usage, cost estimate, tool call counts",
    ]
    fig.text(0.05, 0.34, "\n".join(lines), fontsize=9, color="#1f2328",
             linespacing=1.6, va="top")
    fig.text(0.04, 0.05,
             "Preview composed from the generated report artifacts; "
             "open 05_report/report.html for the complete offline report.",
             fontsize=8, color="#57606a")
    fig.savefig(figures_dir / "stage5_report_preview.png", dpi=130,
                facecolor="white")
    plt.close(fig)


def build() -> Path:
    if not SCENE_PLY.exists():
        _run(["examples/make_toy_scene.py", "--out", str(SCENE_PLY)])
    tmp_root = Path(tempfile.mkdtemp(prefix="gsinspect_walkthrough_"))
    try:
        result = _run(["scripts/run_normalize.py", "--scene", SCENE,
                       "--out-root", str(tmp_root)])
        lines = [line for line in result.stdout.splitlines()
                 if line.startswith("RUN_DIR=")]
        if not lines:
            raise RuntimeError("run_normalize.py did not print RUN_DIR")
        temp_run = Path(lines[-1].split("=", 1)[1])
        if FINAL_RUN.exists():
            shutil.rmtree(FINAL_RUN)
        FINAL_RUN.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(temp_run), str(FINAL_RUN))
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)

    _run(["scripts/run_survey.py", "--run", str(FINAL_RUN)])
    cfg = load_scene_config(SCENE)
    payloads = _build_inventory_payloads(FINAL_RUN)
    run_inventory(FINAL_RUN, cfg, vlm=DemoInventoryVLM(payloads))
    _run(["scripts/run_baseline.py", "--run", str(FINAL_RUN)])
    from gsinspect.agent import run_agent_scene
    run_agent_scene(FINAL_RUN, cfg, vlm=DemoAgentVLM(FINAL_RUN))
    _run(["scripts/run_report.py", "--run", str(FINAL_RUN)])
    _sanitize(FINAL_RUN)
    _make_figures(FINAL_RUN)
    return FINAL_RUN


if __name__ == "__main__":
    run_dir = build()
    print(f"walkthrough run written to {run_dir}")
