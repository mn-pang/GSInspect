# Architecture and design

[English](design.md) | [简体中文](design.zh-CN.md)

`gsinspect` inspects an indoor 3D Gaussian Splatting (3DGS) reconstruction from
its PLY file alone. It behaves like a building inspector: first survey the
whole scene, then build a checklist, then inspect risky items from several
viewpoints with measurements, and finally produce a report with evidence.

## Scope

**Does:** end-to-end inspection, risk ranking, evidence-backed findings,
single-file HTML report.

**Does not:** require or read source photos or camera poses, estimate whether
the model matches reality, repair the reconstruction, or evaluate performance
on a benchmark.

Because no source photos are available, findings describe **self-consistency
and plausibility** of the reconstruction. Plausible-but-wrong structure cannot
be separated from real structure; such findings are marked `suspected`.
Areas with sparse Gaussians and blur that may simply be unobserved are
reported separately as `suspected_unobserved_region` and are not counted as
defects.

## Principles

1. **Measurements belong to tools; judgement belongs to the model.** Depth,
   planarity, cross-view consistency and Gaussian statistics are computed by
   deterministic Python code. The VLM proposes suspicions, chooses what to
   inspect next, and explains what it sees.
2. **The model issues high-level intents, not camera poses.** The VLM asks to
   orbit a target or look from a direction; the geometry planner produces
   poses and rejects unreachable or occluded candidates.
3. **Every finding has evidence.** A finding cites at least one view rendered
   in the current session. `confirmed` findings also need a measurement whose
   abnormal flag supports the claimed defect type.
4. **Rendering has a budget.** Each view and model call is charged against a
   per-target and per-scene budget, and the agent sees what remains.

## Components

```
                  scripts (orchestration, budgets, files)
                                 │
              ┌──────────────────┴──────────────────┐
              │                                     │
      VLM agent loop                       inspection map (JSON)
      (per-target conversation)            views / targets / findings
              │
       tool calls by name
              │
   ┌──────────┴──────────┐
   │ geometry planning   │  candidates, reachability, occlusion
   │ tools (Python+GPU)  │  render RGB/depth/alpha, measurements
   └─────────────────────┘
```

- `scene/`: PLY reader with 3DGS activations, canonical frame conversion,
  normalization (up vector, floor, scale `H`), occupancy grid and free space.
- `render/`: camera conventions and a thin wrapper over gsplat that returns
  RGB, depth and alpha in the canonical frame.
- `survey/`: station sampling in free space, survey view rendering, validity
  checks and contact sheets.
- `inventory/`: VLM inventory prompts, validation, 2D-to-3D lifting, merging,
  consolidation into families and risk scoring.
- `planning/`: candidate poses on a sphere around a target, free-space and
  height checks, occlusion checks, orbit rendering.
- `calib/`: scene baseline percentiles (primitive statistics, depth spread,
  cross-view consistency) and depth/cross-view helpers.
- `tools/`: the agent's tool implementations and their JSON schemas.
- `vlm/`: DeepSeek backend, JSON extraction/repair, response cache, prompts.
- `agent/`: queue construction, per-target tool-calling loop, budgets, session
  state, inspection map persistence and evidence rules.
- `report/`: HTML report generator and fixed vocabulary glossary.
- `state.py`: data records for `View`, `Target`, `Finding`, `Budget`,
  `TargetState`.

## Stages

### 0. Normalize

Read a standard 3DGS PLY and apply the 3DGS activations. Then:

- **Up direction.** Fit planes to high-opacity Gaussian centres with RANSAC.
  Choose a side-dominant plane that has perpendicular large planes and is near
  the low end of the distribution as the floor; the side containing the rest
  of the scene is up. If automatic selection fails, a 6-row candidate strip is
  rendered for manual selection (`--up` or `up:` in `scenes.yaml`).
- **Scale.** Use the floor-to-top distance `H` as the length unit. If a
  ceiling plane is found, `H` is floor-to-ceiling; otherwise it is the distance
  from the floor to the 98th percentile along the up axis.
- **Free space.** Voxelize opacity-weighted Gaussians, then take the connected
  free region at camera height inside the room outline with a safety distance
  from obstacles.

Output: canonical frame (`frame.json`), occupancy/free-space grid
(`occupancy.npz`), overview image and direction strip.

### 1. Survey

Choose 6–12 stations by farthest-point sampling in free space. At each station
render 8 horizontal directions and 4 downward-pitched directions (RGB, depth,
alpha). Reject stations whose views are mostly transparent or extremely close,
and sample replacements. Save view records and per-station contact sheets.

### 2. Inventory

Send each station's views with the inventory prompt to the VLM. It returns
object names, 2D boxes, material/structure tags, kind hints and survey-visible
anomalies. The script validates boxes, lifts them to 3D using depth at the box
centre, merges observations with matching names and nearby centres, and
consolidates remaining fragments. Walls, floor and ceiling become surface
targets; anomalous regions become region targets.

The consolidated checklist, risk table, metadata and annotated overview are
written to `02_inventory/`.

### 3. Baseline

Without calling the VLM, compute scene-level distributions: primitive
statistics over object targets, depth spread tiles, and cross-view depth/colour
differences on survey pairs. Tools use these percentiles to calibrate flags.
The baseline is written to `04_agent/scene_baseline.json`.

### 4. Agent inspection

Consolidate inventory targets, build a risk-ordered queue (semantic tags,
primitive anomalies, survey coverage, family cap and semantic must-check
names), then inspect each target in its own conversation.

For each target the agent sees the target entry, risk summary, baseline note,
budget and up to a few survey context images with the target boxed. It then
calls tools:

- `orbit` / `look_from` / `zoom` to obtain views;
- `show_depth` / `depth_layers` / `cross_view_check` / `planarity` /
  `primitive_stats` to measure suspicious regions;
- `record_finding` to register findings with evidence;
- `close_target` to end the target with a verdict.

Every rendered view can carry `target_visible` from geometry or a VLM
existence check. Views with `target_visible=false` cannot be used as finding
evidence. Confirmed findings require supporting measurement flags; the rules
live in `src/gsinspect/agent/evidence_rules.yaml`.

The inspection map is persisted after each target: `inventory_merged.json`,
`queue.json`, `views.json`, `findings.json`, `target_states.json`,
`budget.json`, `run_summary.json`, `target_logs/`.

### 5. Report

Build a single offline HTML report with seven sections: scene overview,
checklist, finding cards with evidence and measurements, surface checks,
suspected unobserved regions, coverage notes, and an appendix with call/token
statistics and reproduction commands. Vocabulary and status descriptions come
from `src/gsinspect/report/glossary.yaml`.

## Coordinate conventions

- Canonical frame: `z` up, floor at `z = 0`, lengths in units of `H`.
- Gaussian parameters stay in the reconstruction frame. Only cameras are
  transformed back to the reconstruction frame for rendering, so spherical
  harmonics do not need rotation.
- Cameras follow the OpenCV convention: `x` right, `y` down, `z` forward;
  poses are 4x4 camera-to-world matrices.

## Data model

```
View      { id, pose, fov, purpose, target_id?, images{rgb, depth, alpha} }
Target    { id, kind: object|surface|region, name, family, center, extent,
            tags[], seen_in[], risk{}, position_confidence, observations[],
            anomaly[], plane? }
Finding   { id, target_id, type, severity, location, status,
            evidence_views[], measurements[], hypothesis, evidence_bbox?,
            measurement_flags[] }
Budget    { max_scene_api_calls, targets{views, api_calls, verify_calls} }
TargetState { target_id, status, verdict, termination_reason, finding_ids[],
              directions_checked[], views_used, api_calls_used, summary }
```

## Configuration and reproducibility

All numeric parameters live in `configs/default.yaml`; scene paths and
per-scene overrides live in `configs/scenes.yaml`. Every run writes a config
snapshot, an environment snapshot (without API keys) and logs. Random
processes use the configured `seed` (default 0).

## Known limitations

- Indoor scenes need floor/wall structure for normalization and survey;
  outdoor scenes (e.g. 360-degree captures around objects) fail at those gates.
- Real relief such as wainscoting, door frames and baseboards is counted as
  surface residual by `planarity`; judge it together with the evidence view.
- Objects against walls or in tight spaces may only allow a partial orbit.
- `remove_and_rerender` causal verification is not implemented.
- The VLM can miss subtle defects or report false positives; evidence rules
  reduce but do not eliminate this.
