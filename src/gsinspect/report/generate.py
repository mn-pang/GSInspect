"""Generate the single-file HTML inspection report."""

from __future__ import annotations

import base64
import html
import json
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from ..fonts import load_font
from ..naming import safe_filename_component
from .glossary import load_glossary

CSS = """
:root { --ink:#1f2328; --muted:#57606a; --line:#d0d7de; --bg:#f6f8fa;
        --red:#b42318; --orange:#b54708; --green:#1a7f37; --blue:#0969da; }
* { box-sizing: border-box; }
body { margin:0; padding:0; background:#fff; color:var(--ink);
       font-family: "DejaVu Sans", system-ui, sans-serif;
       line-height:1.65; }
main { max-width: 1080px; margin: 0 auto; padding: 28px 22px 60px; }
h1 { font-size: 28px; margin: 6px 0 4px; }
h2 { font-size: 21px; margin: 38px 0 12px; padding-bottom:6px;
     border-bottom: 2px solid var(--line); }
h3 { font-size: 17px; margin: 18px 0 8px; }
.sub { color: var(--muted); font-size: 13px; }
.meta { display:flex; flex-wrap:wrap; gap:8px 22px; background:var(--bg);
        border:1px solid var(--line); border-radius:8px; padding:12px 16px;
        font-size:13px; }
table { width:100%; border-collapse: collapse; font-size: 13px; margin: 10px 0; }
th, td { border: 1px solid var(--line); padding: 6px 8px; text-align:left;
         vertical-align: top; }
th { background: var(--bg); font-weight: 600; }
tr:nth-child(even) td { background: #fcfcfd; }
.tag { display:inline-block; border-radius: 999px; padding: 1px 9px;
       font-size:12px; font-weight:600; border:1px solid transparent; }
.tag.pass { color:var(--green); background:#dafbe1; border-color:#aceebb; }
.tag.defect { color:var(--red); background:#ffebe9; border-color:#ffcecb; }
.tag.suspected { color:var(--orange); background:#fff8c5; border-color:#f5d97a; }
.tag.unreachable, .tag.error { color:#6e7781; background:#eaeef2; border-color:#d0d7de; }
.tag.unchecked { color:var(--muted); background:#f6f8fa; border-color:#d8dee4; }
.tag.type { color:#0b4f6c; background:#ddf4ff; border-color:#b6e3ff; }
.tag.sev-low { color:#1a7f37; background:#dafbe1; }
.tag.sev-medium { color:#b54708; background:#fff1e5; }
.tag.sev-high { color:#b42318; background:#ffebe9; }
.compare.stacked { display:block; }
.compare.stacked figure { margin-bottom:14px; }
.card { border:1px solid var(--line); border-radius:10px; padding:14px 16px;
        margin: 14px 0; box-shadow: 0 1px 2px rgba(31,35,40,.04); }
.card .head { display:flex; flex-wrap:wrap; gap:10px; align-items:center; }
.card .id { font-weight:700; font-size:16px; }
.kv { color:var(--muted); font-size:13px; }
.compare { display:flex; gap:14px; flex-wrap:wrap; margin:12px 0; }
.compare figure { flex:1 1 320px; margin:0; }
figure img { width:100%; border:1px solid var(--line); border-radius:6px;
             cursor: zoom-in; background:#000; }
figcaption { font-size:12px; color:var(--muted); margin-top:4px; }
.thumbs { display:flex; flex-wrap:wrap; gap:8px; margin:8px 0; }
.thumbs img { width:150px; border:1px solid var(--line); border-radius:5px;
              cursor: zoom-in; }
.note { background:#fff8c5; border-left:4px solid #d4a72c;
        padding:8px 12px; font-size:13px; margin:10px 0; }
.gap { background:#f6f8fa; border:1px dashed var(--line); padding:10px 14px;
       font-size:13px; border-radius:6px; }
.overview img { width:100%; max-width: 720px; border:1px solid var(--line);
                border-radius:8px; }
footer { margin-top:50px; color:var(--muted); font-size:12px;
         border-top:1px solid var(--line); padding-top:12px; }
#modal { display:none; position:fixed; inset:0; background:rgba(0,0,0,.85);
         z-index:99; align-items:center; justify-content:center; padding:20px; }
#modal img { max-width:96vw; max-height:92vh; }
ul.compact { margin:6px 0 6px 20px; padding:0; }
ul.compact li { margin:2px 0; }
"""

MODAL = """
<div id="modal" onclick="this.style.display='none'">
  <img id="modal-img" alt="Enlarged image" src="">
</div>
<script>
function openModal(src){document.getElementById('modal-img').src=src;
  document.getElementById('modal').style.display='flex';}
</script>
"""


def _load_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def _status_tag(status: str) -> str:
    css = {
        "pass": "pass",
        "defect": "defect",
        "suspected": "suspected",
        "unreachable": "unreachable",
        "error": "error",
        "not_inspected": "unchecked",
    }.get(status, "unchecked")
    return f'<span class="tag {css}">{html.escape(status)}</span>'


def _severity_tag(severity: str) -> str:
    return f'<span class="tag sev-{html.escape(severity)}">{html.escape(severity)}</span>'


def _image_data_url(path: Path, max_width: int, *, jpeg: bool = False,
                    quality: int = 85) -> str:
    image = Image.open(path).convert("RGB")
    if image.width > max_width:
        ratio = max_width / image.width
        image = image.resize((max_width, max(1, int(image.height * ratio))),
                             Image.LANCZOS)
    import io
    buffer = io.BytesIO()
    if jpeg:
        image.save(buffer, format="JPEG", quality=int(quality),
                   optimize=True)
        return "data:image/jpeg;base64," + base64.b64encode(
            buffer.getvalue()).decode("ascii")
    image.save(buffer, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(
        buffer.getvalue()).decode("ascii")


def _copy_asset(path: Path, assets_dir: Path, name: str) -> None:
    if not path.exists():
        return
    assets_dir.mkdir(parents=True, exist_ok=True)
    target = assets_dir / name
    if target.exists():
        return
    shutil.copy2(path, target)


def _img(data_url: str, caption: str, css_class: str = "") -> str:
    return (f'<figure><img class="{css_class}" src="{data_url}" '
            f'onclick="openModal(this.src)" alt="{html.escape(caption)}">'
            f"<figcaption>{html.escape(caption)}</figcaption></figure>")


def _thumb(data_url: str, caption: str) -> str:
    return (f'<img src="{data_url}" onclick="openModal(this.src)" '
            f'title="{html.escape(caption)}" alt="{html.escape(caption)}">')


def _font(size: int) -> ImageFont.FreeTypeFont:
    return load_font(None, size)


def _draw_bbox(path: Path, bbox: list[int], label: str,
               out_path: Path) -> Path:
    image = Image.open(path).convert("RGB")
    draw = ImageDraw.Draw(image)
    x0, y0, x1, y1 = (int(round(float(value))) for value in bbox[:4])
    draw.rectangle([x0, y0, x1, y1], outline=(220, 30, 30), width=4)
    font = _font(20)
    left, top, right, bottom = draw.textbbox((0, 0), label, font=font)
    tx = min(max(0, x0), max(0, image.width - (right - left) - 8))
    ty = max(0, y0 - (bottom - top) - 10)
    draw.rectangle([tx, ty, tx + (right - left) + 8,
                    ty + (bottom - top) + 8], fill=(255, 255, 255))
    draw.text((tx + 4, ty + 4), label, fill=(180, 20, 20), font=font)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(out_path)
    return out_path


def _overview_map(run_dir: Path, targets: dict[str, dict[str, Any]],
                  queue: dict[str, Any], findings: list[dict[str, Any]],
                  stations_doc: dict[str, Any], out_path: Path,
                  scene: str) -> bool:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    data = np.load(run_dir / "00_normalize" / "occupancy.npz")
    free = data["free"]
    outline = data["outline"]
    obstacles = data["obstacles"]
    origin = data["origin"]
    voxel = float(data["voxel_size"])
    nx, ny = free.shape
    rgb = np.ones((nx, ny, 3), dtype=np.float32)
    rgb[outline] = (0.82, 0.82, 0.82)
    rgb[obstacles] = (0.35, 0.35, 0.35)
    rgb[free] = (0.55, 0.85, 0.55)
    extent = [origin[0], origin[0] + nx * voxel,
              origin[1], origin[1] + ny * voxel]
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, ax = plt.subplots(figsize=(9, 9), dpi=110)
    ax.imshow(np.transpose(rgb, (1, 0, 2)), origin="lower", extent=extent,
              interpolation="nearest")
    for station in stations_doc.get("stations", []):
        position = station.get("position") or [0, 0, 0]
        ax.plot(position[0], position[1], "o", color="#c62828", markersize=7)
        ax.annotate(str(station.get("id")), (position[0], position[1]),
                    xytext=(4, 4), textcoords="offset points",
                    color="#8e0000", fontsize=8)
    kind_style = {
        "object": ("#1f6feb", "o"),
        "region": ("#b54708", "s"),
        "surface": ("#1a7f37", "^"),
    }
    for item in queue.get("items", []):
        target = targets.get(str(item.get("id")))
        if not target or not target.get("center"):
            continue
        x, y = float(target["center"][0]), float(target["center"][1])
        color, marker = kind_style.get(
            str(target.get("kind")), ("#57606a", "o"))
        ax.plot(x, y, marker=marker, color=color, markersize=5,
                markerfacecolor="none")
        if target.get("kind") == "object" and len(target.get("seen_in", [])) >= 2:
            ax.annotate(f"{target.get('id')}", (x, y), xytext=(3, 3),
                        textcoords="offset points", fontsize=6.2,
                        color=color)
    for finding in findings:
        location = finding.get("location") or []
        if len(location) < 2:
            continue
        ax.plot(float(location[0]), float(location[1]), "*", color="#d1242f",
                markersize=13, markeredgecolor="white", markeredgewidth=0.6)
        ax.annotate(str(finding.get("id")), (float(location[0]),
                                             float(location[1])),
                    xytext=(5, -10), textcoords="offset points",
                    fontsize=8, color="#a40e26", fontweight="bold")
    ax.set_xlabel("x [H]")
    ax.set_ylabel("y [H]")
    ax.set_title(f"{scene}: stations (red dots), queued targets, finding locations (red stars)",
                 fontsize=11)
    ax.set_aspect("equal")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return True


def _unique_direction_count(directions: list[dict[str, Any]]) -> int:
    pairs = set()
    for item in directions:
        if item.get("azimuth_deg") is None or item.get("elevation_deg") is None:
            continue
        pairs.add((round(float(item["azimuth_deg"]) % 360.0, 1),
                   round(float(item["elevation_deg"]), 1)))
    return len(pairs)


def _direction_summary(directions: list[dict[str, Any]],
                       glossary: dict[str, Any],
                       full_fraction: float = 0.75,
                       partial_fraction: float = 0.375) -> dict[str, Any]:
    azimuths = sorted({round(float(item.get("azimuth_deg", 0.0)) % 360.0, 1)
                       for item in directions
                       if item.get("azimuth_deg") is not None})
    elevations = sorted({round(float(item.get("elevation_deg", 0.0)), 1)
                         for item in directions
                         if item.get("elevation_deg") is not None})
    labels = glossary.get("directions", {})
    coverage = len(azimuths) / 8.0
    if not directions:
        key = "none"
    elif coverage >= full_fraction:
        key = "full"
    elif coverage >= partial_fraction:
        key = "partial"
    else:
        key = "half"
    return {
        "azimuths": azimuths,
        "elevations": elevations,
        "label": labels.get(key, key),
        "coverage": min(1.0, coverage),
    }


def _measurement_map(run_dir: Path, agent_name: str = "04_agent"
                     ) -> dict[str, dict[str, dict[str, Any]]]:
    """Collect measurements per target: target_id -> measurement_id -> data.

    Measurement ids are session-local (``m01`` in every target), so a global
    id map would mix different targets' measurements.
    """
    result: dict[str, dict[str, dict[str, Any]]] = {}
    log_dir = run_dir / agent_name / "target_logs"
    if not log_dir.exists():
        return result
    for path in sorted(log_dir.glob("*.json")):
        doc = _load_json(path, {})
        target_id = str((doc.get("target") or {}).get("id")
                        or path.stem)
        bucket = result.setdefault(target_id, {})
        for event in doc.get("events", []):
            if event.get("role") != "tool":
                continue
            data = event.get("result") or {}
            measurement_id = data.get("measurement_id")
            if measurement_id:
                bucket[str(measurement_id)] = {
                    "tool": event.get("name"),
                    "data": data.get("measurement") or data.get("stats") or {},
                }
            results = data.get("results") or []
            for index, value in enumerate(
                    data.get("measurement_ids", []) or []):
                pair = results[index] if index < len(results) else {}
                bucket[str(value)] = {"tool": event.get("name"),
                                      "data": pair}
    return result


def _format_measurement(target_id: str, measurement_id: str,
                        measurements: dict[str, dict[str, dict[str, Any]]]
                        ) -> str:
    entry = (measurements.get(target_id) or {}).get(measurement_id)
    if not entry:
        return f"Measurement {html.escape(measurement_id)}: record not found"
    tool = str(entry.get("tool"))
    data = entry.get("data") or {}
    if tool == "show_depth":
        parts = {
            "depth_median_h": data.get("depth_median_h"),
            "valid_fraction": data.get("valid_fraction"),
            "alpha_mean": data.get("alpha_mean"),
            "alpha_low_fraction": data.get("alpha_low_fraction"),
            "flags": ",".join(data.get("flags", []) or []),
        }
    elif tool == "depth_layers":
        parts = {
            "multi_layer_frac": data.get("multi_layer_frac"),
            "spread_median": data.get("spread_median"),
            "spread_p90": data.get("spread_p90"),
            "layer_gap_median_h": data.get("layer_gap_median_h"),
            "flags": ",".join(data.get("flags", []) or []),
        }
    elif tool == "cross_view_check":
        forward = data.get("forward") or {}
        reverse = data.get("reverse") or {}
        parts = {
            "A_to_B_depth_inconsistent": forward.get("depth_inconsistent_frac"),
            "B_to_A_depth_inconsistent": reverse.get("depth_inconsistent_frac"),
            "color_diff_median": forward.get("color_diff_median"),
            "parallax_median_deg": forward.get("parallax_median_deg"),
            "flags": ",".join(data.get("flags", []) or []),
        }
    elif tool == "planarity":
        parts = {
            "RMS": data.get("rms_h"),
            "P95": data.get("p95_abs_h"),
            "rough_frac": data.get("rough_frac"),
            "valid_cell_fraction": data.get("valid_cell_fraction"),
            "flags": ",".join(data.get("flags", []) or []),
        }
    else:
        parts = {
            "count": data.get("count"),
            "long_needle_frac": data.get("long_needle_frac"),
            "needle_frac": data.get("needle_frac"),
            "low_opacity_frac": data.get("low_opacity_frac"),
            "anisotropy_p95": data.get("anisotropy_p95"),
            "density_rel": data.get("density_rel"),
            "flags": ",".join(data.get("flags", []) or []),
        }
    text = []
    for key, value in parts.items():
        if value is None:
            continue
        if isinstance(value, float):
            text.append(f"{key}={value:.4g}")
        else:
            text.append(f"{key}={value}")
    return (f"Measurement {html.escape(measurement_id)} ({html.escape(tool)}): "
            + ", ".join(text))


def generate_report(run_dir: str | Path, cfg: dict[str, Any],
                    output_dir: str | Path | None = None) -> dict[str, Any]:
    """Build ``05_report/report.html`` and its assets directory."""
    run_dir = Path(run_dir).resolve()
    agent_name = "04_agent"
    report_name = "05_report"
    out_dir = (Path(output_dir) if output_dir is not None
               else run_dir / report_name)
    assets_dir = out_dir / "assets"
    out_dir.mkdir(parents=True, exist_ok=True)
    assets_dir.mkdir(parents=True, exist_ok=True)
    report_cfg = cfg.get("report", {})
    glossary = load_glossary(cfg)
    image_max_width = int(report_cfg.get("image_max_width", 640))

    agent_dir = run_dir / agent_name
    inventory = _load_json(agent_dir / "inventory_merged.json")
    queue = _load_json(agent_dir / "queue.json")
    findings_doc = _load_json(agent_dir / "findings.json", {"findings": []})
    states_doc = _load_json(agent_dir / "target_states.json", {"states": []})
    budget_doc = _load_json(agent_dir / "budget.json", {})
    run_summary = _load_json(agent_dir / "run_summary.json", {})
    if inventory is None or queue is None:
        raise FileNotFoundError(
            f"{agent_dir} is missing inventory_merged.json or queue.json")
    findings = list(findings_doc.get("findings", []))
    states = {str(state.get("target_id")): state
              for state in states_doc.get("states", [])}
    targets = {str(target.get("id")): target
               for target in inventory.get("targets", [])}
    scene = str(inventory.get("scene", run_dir.parent.name))
    survey = _load_json(run_dir / "01_survey" / "views.json", [])
    survey_by_id = {str(view.get("id")): view for view in survey}
    agent_views = _load_json(agent_dir / "views.json", [])
    view_by_id = {**survey_by_id,
                  **{str(view.get("id")): view for view in agent_views}}
    stations_doc = _load_json(run_dir / "01_survey" / "stations.json", {})
    frame_doc = _load_json(run_dir / "00_normalize" / "frame.json", {})
    H = float((frame_doc.get("frame") or {}).get("H", 0.0))
    rules_version = str((cfg.get("evidence") or {}).get(
        "rules_version", "v1"))
    embed_jpeg = bool(report_cfg.get("embed_rgb_as_jpeg", False))
    jpeg_quality = int(report_cfg.get("jpeg_quality", 85))
    regular_findings = [
        finding for finding in findings
        if finding.get("type") != "suspected_unobserved_region"]
    unobserved_findings = [
        finding for finding in findings
        if finding.get("type") == "suspected_unobserved_region"]

    # Validate every finding against the fixed vocabulary before rendering.
    for finding in findings:
        if finding.get("type") not in glossary["defect_types"]:
            raise ValueError(
                f"Finding {finding.get('id')} has type {finding.get('type')!r} "
                "which is not in defect_types of report/glossary.yaml")
        if finding.get("severity") not in glossary["severities"]:
            raise ValueError(
                f"Finding {finding.get('id')} has invalid severity: "
                f"{finding.get('severity')!r}")
        if finding.get("status") not in glossary["finding_status"]:
            raise ValueError(
                f"Finding {finding.get('id')} has invalid status: {finding.get('status')!r}")
        if str(finding.get("target_id")) not in targets:
            raise ValueError(
                f"Finding {finding.get('id')} points to missing target "
                f"{finding.get('target_id')!r}")

    measurements = _measurement_map(run_dir, agent_name)
    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # ---- overview map ---------------------------------------------------
    overview_path = assets_dir / "overview_map.png"
    _overview_map(run_dir, targets, queue, findings, stations_doc,
                  overview_path, scene)
    overview_url = _image_data_url(overview_path, 760)

    # ---- checklist ------------------------------------------------------
    status_counts: dict[str, int] = {}
    checklist_rows = []
    for item in queue.get("items", []):
        target_id = str(item.get("id"))
        target = targets.get(target_id, {})
        state = states.get(target_id, {})
        status = str(state.get("status", "not_inspected"))
        status_counts[status] = status_counts.get(status, 0) + 1
        n_findings = sum(1 for finding in findings
                         if str(finding.get("target_id")) == target_id)
        directions = state.get("directions_checked", []) or []
        entry = (budget_doc.get("targets") or {}).get(target_id, {})
        views_used = entry.get("views_used", state.get("views_used", 0))
        views_max = entry.get("max_views", "-")
        calls_used = entry.get("api_calls_used",
                               state.get("api_calls_used", 0))
        calls_max = entry.get("max_api_calls", "-")
        checklist_rows.append(
            "<tr>"
            f"<td>{html.escape(target_id)}</td>"
            f"<td>{html.escape(str(target.get('name', '')))}</td>"
            f"<td>{html.escape(str(item.get('family', '')))}</td>"
            f"<td>{_status_tag(status)}</td>"
            f"<td>{n_findings}</td>"
            f"<td>{html.escape(', '.join(item.get('reasons', []) or []))}</td>"
            f"<td>{_unique_direction_count(directions)}</td>"
            f"<td>{views_used}/{views_max} views, "
            f"{calls_used}/{calls_max} calls</td>"
            "</tr>")
    queue_counts = queue.get("counts", {})
    excluded = queue.get("excluded", [])
    family_capped = [item for item in excluded
                     if item.get("reason") == "family_cap_skip"]
    checklist_table = (
        "<table><thead><tr><th>Target</th><th>Name</th><th>Family</th>"
        "<th>Status</th><th>Findings</th><th>Queue reason</th>"
        "<th>Directions</th><th>Budget used</th>"
        "</tr></thead><tbody>" + "".join(checklist_rows) + "</tbody></table>")

    # ---- finding cards --------------------------------------------------
    contrast_side_by_side = bool(
        report_cfg.get("contrast_side_by_side", True))
    compare_style = "compare" if contrast_side_by_side else "compare stacked"
    cards: list[str] = []
    for finding in sorted(regular_findings,
                          key=lambda value: str(value.get("id"))):
        target = targets[str(finding.get("target_id"))]
        evidence_views = [str(value) for value in
                          finding.get("evidence_views", [])]
        evidence_figs = []
        for index, view_id in enumerate(evidence_views):
            view = view_by_id.get(view_id)
            if not view:
                evidence_figs.append(
                    f'<p class="kv">Evidence view {html.escape(view_id)} not found</p>')
                continue
            image_rel = (view.get("images") or {}).get("rgb")
            if not image_rel:
                continue
            source = run_dir / image_rel
            if not source.exists():
                continue
            asset_name = f"{safe_filename_component(finding.get('id'))}_evidence_{index}.png"
            _copy_asset(source, assets_dir, asset_name)
            evidence_figs.append(_thumb(
                _image_data_url(source, image_max_width, jpeg=embed_jpeg,
                                quality=jpeg_quality),
                f"Evidence {view_id}"))
        evidence_html = "".join(evidence_figs) or (
            '<p class="kv">No evidence view available.</p>')

        contrast_html = ""
        contrast_view_id = None
        contrast_bbox = None
        observations = [observation for observation
                        in target.get("observations", [])
                        if observation.get("view_id") in survey_by_id]
        if observations:
            observation = observations[0]
            contrast_view_id = str(observation.get("view_id"))
            contrast_bbox = observation.get("bbox")
        else:
            # Surfaces have no per-view observations; fall back to the first
            # survey view that saw the target and show it without a box.
            for view_id in target.get("seen_in", []) or []:
                if str(view_id) in survey_by_id:
                    contrast_view_id = str(view_id)
                    break
        survey_url = ""
        if contrast_view_id:
            view = survey_by_id[contrast_view_id]
            image_rel = (view.get("images") or {}).get("rgb")
            if image_rel and (run_dir / image_rel).exists():
                annotated = (assets_dir
                 / f"{safe_filename_component(finding.get('id'))}_survey.png")
                if contrast_bbox:
                    _draw_bbox(run_dir / image_rel, contrast_bbox,
                               str(target.get("name", "")), annotated)
                else:
                    shutil.copy2(run_dir / image_rel, annotated)
                survey_url = _image_data_url(
                    annotated, image_max_width, jpeg=embed_jpeg,
                    quality=jpeg_quality)
        evidence_url = ""
        if evidence_views:
            first_view = view_by_id.get(evidence_views[0])
            if first_view:
                image_rel = (first_view.get("images") or {}).get("rgb")
                if image_rel and (run_dir / image_rel).exists():
                    evidence_url = _image_data_url(
                        run_dir / image_rel, image_max_width,
                        jpeg=embed_jpeg, quality=jpeg_quality)
        if survey_url or evidence_url:
            figures = []
            if survey_url:
                caption = f"Survey view {contrast_view_id}"
                if contrast_bbox:
                    caption += " (red box = target)"
                figures.append(_img(survey_url, caption))
            if evidence_url:
                figures.append(_img(
                    evidence_url, f"View exposing the defect {evidence_views[0]}"))
            contrast_html = (f'<div class="{compare_style}">'
                             + "".join(figures) + "</div>")

        measurement_lines = [
            f"<li>{_format_measurement(str(finding.get('target_id')), measurement_id, measurements)}</li>"
            for measurement_id in finding.get("measurements", [])]
        measurement_html = ("<ul class=\"compact\">"
                            + "".join(measurement_lines) + "</ul>"
                            if measurement_lines else
                            '<p class="kv">No tool measurement (visual evidence only).</p>')
        measurement_figs = []
        target_measurements = measurements.get(str(finding.get("target_id")), {})
        for measurement_id in finding.get("measurements", []) or []:
            entry = target_measurements.get(str(measurement_id)) or {}
            data = entry.get("data") or {}
            for key in ("illustration", "heatmap"):
                value = data.get(key)
                if value and (run_dir / value).exists():
                    measurement_figs.append(_thumb(
                        _image_data_url(run_dir / value, image_max_width),
                        f"Measurement image {measurement_id}"))
            for spot in data.get("spot_views", []) or []:
                for image in spot.get("images", []) or []:
                    if image and (run_dir / image).exists():
                        measurement_figs.append(_thumb(
                            _image_data_url(run_dir / image,
                                            image_max_width),
                            f"Planarity evidence {measurement_id}"))
        measurement_figs_html = "".join(measurement_figs)
        location = finding.get("location") or [0, 0, 0]
        location_text = "(" + ", ".join(f"{float(value):.3f}"
                                        for value in location) + ") H"
        cards.append(f"""
<section class="card">
  <div class="head">
    <span class="id">{html.escape(str(finding.get('id')))}</span>
    <span class="tag type">{html.escape(str(finding.get('type')))}</span>
    {_severity_tag(str(finding.get('severity')))}
    <span class="tag defect">{html.escape(str(finding.get('status')))}</span>
    <span class="kv">Rules {html.escape(rules_version)}</span>
  </div>
  <p class="kv">Target: {html.escape(str(target.get('id')))} {html.escape(str(target.get('name')))}
     &middot; 3D location {html.escape(location_text)}
     &middot; Flags {html.escape(', '.join(finding.get('measurement_flags', []) or []) or 'none')}</p>
  {contrast_html}
  <h3>Evidence views</h3>
  <div class="thumbs">{evidence_html}</div>
  <h3>Tool measurements</h3>
  {measurement_html}
  <div class="thumbs">{measurement_figs_html}</div>
  <h3>Causal hypothesis</h3>
  <p>{html.escape(str(finding.get('hypothesis', '')))}</p>
</section>""")

    # ---- coverage -------------------------------------------------------
    coverage_rows = []
    for item in queue.get("items", []):
        target_id = str(item.get("id"))
        state = states.get(target_id, {})
        summary = _direction_summary(
            state.get("directions_checked", []) or [], glossary,
            full_fraction=float(report_cfg.get(
                "direction_full_fraction", 0.75)),
            partial_fraction=float(report_cfg.get(
                "direction_partial_fraction", 0.375)))
        coverage_rows.append(
            "<tr>"
            f"<td>{html.escape(target_id)}</td>"
            f"<td>{html.escape(str(item.get('name', '')))}</td>"
            f"<td>{html.escape(summary['label'])}</td>"
            f"<td>{html.escape(', '.join(f'{value:g}' for value in summary['azimuths']))}</td>"
            f"<td>{html.escape(', '.join(f'{value:g}' for value in summary['elevations']))}</td>"
            "</tr>")
    coverage_table = (
        "<table><thead><tr><th>Target</th><th>Name</th><th>Direction coverage</th>"
        "<th>Azimuths (deg)</th><th>Elevations (deg)</th></tr></thead><tbody>"
        + "".join(coverage_rows) + "</tbody></table>")

    unchecked = []
    for target_id, state in states.items():
        if state.get("status") in ("not_inspected", "error", "unreachable"):
            reason = str(state.get("termination_reason") or "unknown")
            reason_text = glossary.get("termination_reasons", {}).get(
                reason, reason)
            unchecked.append(
                "<li>"
                f"{html.escape(target_id)} {html.escape(str(state.get('name', '')))}"
                f": {html.escape(str(state.get('status')))}"
                f" ({html.escape(str(reason_text))})"
                f" {html.escape(str(state.get('summary', '')))}"
                "</li>")
    queue_out_note = (
        f"Targets outside the queue: {queue_counts.get('excluded_total', 0)}; "
        f"skipped by family cap: {queue_counts.get('family_cap_skipped', 0)}; "
        f"below top {queue_counts.get('objects_selected', 0)} by risk: "
        f"{queue_counts.get('below_top30', 0)}.")
    if family_capped:
        names = ", ".join(
            f"{item.get('id')} {item.get('name')}"
            for item in family_capped[:20])
        queue_out_note += f" Skipped by family cap: {names}."

    # ---- surface checks -------------------------------------------------
    surface_rows = []
    surface_measured = 0
    for target_id, target in sorted(targets.items()):
        if target.get("kind") != "surface":
            continue
        state = states.get(target_id, {})
        planarity_data = None
        for measurement in (measurements.get(target_id) or {}).values():
            if measurement.get("tool") == "planarity":
                planarity_data = measurement.get("data") or {}
                break
        if planarity_data:
            surface_measured += 1
            heatmap = planarity_data.get("heatmap")
            heatmap_html = (
                f'<img src="{_image_data_url(run_dir / heatmap, 360)}" '
                f'style="width:220px;border:1px solid #ccc">'
                if heatmap and (run_dir / heatmap).exists() else "")
            flags = ", ".join(planarity_data.get("flags", []) or []) or "none"
            row = (
                f"<tr><td>{html.escape(target_id)}</td>"
                f"<td>{html.escape(str(target.get('name')))}</td>"
                f"<td>{_status_tag(str(state.get('status', 'not_inspected')))}</td>"
                f"<td>{float(planarity_data.get('rms_h') or 0):.4f}</td>"
                f"<td>{float(planarity_data.get('p95_abs_h') or 0):.4f}</td>"
                f"<td>{float(planarity_data.get('rough_frac') or 0):.1%}</td>"
                f"<td>{float(planarity_data.get('valid_cell_fraction') or 0):.1%}</td>"
                f"<td>{html.escape(flags)}</td>"
                f"<td>{heatmap_html}</td></tr>")
        else:
            row = (
                f"<tr><td>{html.escape(target_id)}</td>"
                f"<td>{html.escape(str(target.get('name')))}</td>"
                f"<td>{_status_tag(str(state.get('status', 'not_inspected')))}</td>"
                f"<td>-</td><td>-</td><td>-</td><td>-</td>"
                f"<td>not measured</td><td></td></tr>")
        surface_rows.append(row)
    surface_table = (
        "<table><thead><tr><th>Target</th><th>Name</th><th>Status</th>"
        "<th>RMS (H)</th><th>P95 |r| (H)</th><th>Cells above tolerance</th>"
        "<th>Cells with data</th><th>Flags</th><th>Deviation heatmap</th>"
        "</tr></thead><tbody>" + "".join(surface_rows) + "</tbody></table>")

    # ---- unobserved regions ---------------------------------------------
    unobserved_items = []
    for finding in sorted(unobserved_findings,
                          key=lambda value: str(value.get("id"))):
        target = targets.get(str(finding.get("target_id")), {})
        unobserved_items.append(
            "<li>"
            f"{html.escape(str(finding.get('id')))} "
            f"{html.escape(str(finding.get('target_id')))} "
            f"{html.escape(str(target.get('name', '')))}: "
            f"{html.escape(str(finding.get('hypothesis', '')))}"
            "</li>")
    unobserved_html = ("<ul class=\"compact\">" + "".join(unobserved_items)
                       + "</ul>" if unobserved_items else "<p>None.</p>")

    # ---- appendix -------------------------------------------------------
    usage = run_summary.get("usage", {})
    prompt_tokens = int(usage.get("prompt_tokens", 0) or 0)
    completion_tokens = int(usage.get("completion_tokens", 0) or 0)
    total_tokens = int(usage.get("total_tokens", 0) or 0)
    cache_hit = int(usage.get(
        "prompt_cache_hit_tokens",
        (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0))
        or 0)
    cache_miss = int(usage.get(
        "prompt_cache_miss_tokens", max(0, prompt_tokens - cache_hit)) or 0)
    price_hit = float(report_cfg.get(
        "price_per_million_cache_hit", 0.0) or 0.0)
    price_miss = float(report_cfg.get(
        "price_per_million_cache_miss",
        report_cfg.get("price_per_million_input", 0.0)) or 0.0)
    price_out = float(report_cfg.get("price_per_million_output", 0.0) or 0.0)
    currency = str(report_cfg.get("currency", "USD"))
    price_note = str(report_cfg.get("price_note", ""))
    if price_hit > 0 or price_miss > 0 or price_out > 0:
        cost_value = (cache_hit / 1e6 * price_hit
                      + cache_miss / 1e6 * price_miss
                      + completion_tokens / 1e6 * price_out)
        cost_text = (f"approx. {cost_value:.4f} {html.escape(currency)} "
                     f"(cache hit {cache_hit} / miss {cache_miss} / output "
                     f"{completion_tokens} tokens; prices: hit {price_hit}, "
                     f"miss {price_miss}, output {price_out} per million tokens"
                     + (f"; {html.escape(price_note)}" if price_note else "")
                     + ")")
    else:
        cost_text = ("No prices configured; this report only records token counts. "
                     "Fill in the report section of configs/default.yaml and regenerate.")
    tool_counts = run_summary.get("tool_counts", {})
    tool_rows = "".join(
        f"<tr><td>{html.escape(str(name))}</td><td>{count}</td></tr>"
        for name, count in sorted(tool_counts.items()))
    model_name = str(run_summary.get("model", cfg.get("agent", {}).get(
        "model", "unknown")))

    body = f"""
<main>
<h1>{html.escape(str(report_cfg.get('title_prefix', '3DGS Scene Inspection Report')))}: {html.escape(scene)}</h1>
<p class="sub">Generated automatically from the inspection map &middot; {html.escape(generated_at)}</p>
<div class="meta">
  <span>Scene: {html.escape(scene)}</span>
  <span>H = {H:.2f} reconstruction units</span>
  <span>Model: {html.escape(model_name)}</span>
  <span>Findings: {len(regular_findings)} (plus {len(unobserved_findings)} suspected unobserved regions, listed separately)</span>
  <span>Queued targets: {len(queue.get('items', []))}</span>
  <span>Config snapshot: {html.escape(agent_name)}/config_snapshot.yaml</span>
  <span>Run directory: {html.escape(str(run_dir))}</span>
</div>

<h2>1. Scene overview</h2>
<div class="overview">
  <img src="{overview_url}" onclick="openModal(this.src)" alt="Scene top-down map">
  <p class="sub">Red dots are survey stations; hollow markers are queued targets; red stars are finding locations.
  The top-down map only shows scene layout; see the finding cards for detailed evidence.</p>
</div>

<h2>2. Checklist</h2>
{checklist_table}
<p>{_status_tag('pass')} {status_counts.get('pass', 0)}; {_status_tag('defect')}
{status_counts.get('defect', 0)}; {_status_tag('suspected')} {status_counts.get('suspected', 0)};
{_status_tag('unreachable')} {status_counts.get('unreachable', 0)}; {_status_tag('not_inspected')}
{status_counts.get('not_inspected', 0)}; {_status_tag('error')} {status_counts.get('error', 0)}.</p>
<p class="kv">{html.escape(queue_out_note)}</p>

<h2>3. Finding cards</h2>
{''.join(cards) if cards else '<p>No findings were registered in this run.</p>'}

<h2>4. Surface checks</h2>
<p>Surface targets: {sum(1 for target in targets.values() if target.get('kind') == 'surface')};
planarity measured: {surface_measured}. Residuals are distances after removing the small tilt of the normalized plane;
a surface verdict of "pass" is based on this section and its evidence views.</p>
{surface_table}

<h2>5. Suspected unobserved regions</h2>
<p>Listed separately and excluded from the defect count. {len(unobserved_findings)} item(s).</p>
{unobserved_html}

<h2>6. Coverage notes</h2>
<h3>Directions checked per target</h3>
{coverage_table}
<h3>Uninspected targets and reasons</h3>
<ul class="compact">{''.join(unchecked) if unchecked else '<li>None</li>'}</ul>
<h3>Scene-level gaps</h3>
<div class="gap">
  <p><code>remove_and_rerender</code> is not implemented in this pipeline; causal verification is left to future work.</p>
  <p>Surface planarity uses survey depth maps; real relief such as wainscoting, door frames and baseboards is faithfully counted as residual, so judge it together with the evidence view.</p>
  <p>Objects against walls or in tight spaces may only allow a half orbit; the azimuth coverage above reflects this.</p>
</div>

<h2>7. Appendix</h2>
<h3>Call statistics</h3>
<table>
  <thead><tr><th>Metric</th><th>Value</th></tr></thead>
  <tbody>
    <tr><td>prompt tokens</td><td>{prompt_tokens}</td></tr>
    <tr><td>cache hit / miss</td><td>{cache_hit} / {cache_miss}</td></tr>
    <tr><td>completion tokens</td><td>{completion_tokens}</td></tr>
    <tr><td>total tokens</td><td>{total_tokens}</td></tr>
    <tr><td>estimated cost</td><td>{cost_text}</td></tr>
    <tr><td>scene call limit</td><td>{budget_doc.get('max_scene_api_calls', '-')}</td></tr>
    <tr><td>actual calls</td><td>{budget_doc.get('scene_api_calls_used', '-')}</td></tr>
  </tbody>
</table>
<h3>Tool calls</h3>
<table><thead><tr><th>Tool</th><th>Count</th></tr></thead>
<tbody>{tool_rows or '<tr><td>none</td><td>0</td></tr>'}</tbody></table>
<h3>Reproduce</h3>
<pre>python scripts/run_agent.py --run {html.escape(str(run_dir))} --scene {html.escape(scene)}
python scripts/run_report.py --run {html.escape(str(run_dir))}</pre>
</main>
<footer>This report is generated entirely from the inspection map in {html.escape(agent_name)}/; images are embedded as base64 and work offline.</footer>
"""

    html_doc = ("<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\">"
                "<meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">"
                f"<title>{html.escape(scene)} inspection report</title>"
                f"<style>{CSS}</style></head><body>{body}{MODAL}</body></html>")
    report_path = out_dir / "report.html"
    report_path.write_text(html_doc, encoding="utf-8")
    return {
        "report_html": str(report_path),
        "assets_dir": str(assets_dir),
        "scene": scene,
        "n_findings": len(regular_findings),
        "n_unobserved": len(unobserved_findings),
        "status_counts": status_counts,
        "n_targets": len(queue.get("items", [])),
        "surfaces_measured": surface_measured,
    }
