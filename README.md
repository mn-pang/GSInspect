# gsinspect — an agentic inspector for 3D Gaussian Splatting scenes

[English](README.md) | [简体中文](README.zh-CN.md)

![license](https://img.shields.io/badge/license-Apache--2.0-blue.svg)
![python](https://img.shields.io/badge/python-3.10%2B-blue.svg)
![cuda](https://img.shields.io/badge/CUDA-gsplat-76b900.svg)

`gsinspect` turns a single 3D Gaussian Splatting (3DGS) model in standard PLY
format into an evidence-backed inspection report. It needs no camera poses and
no source photos: it normalizes the scene, surveys the room with its own
cameras, builds an object checklist with a vision-language model (VLM), and
runs a tool-calling agent that inspects risky objects from multiple viewpoints
with measurements.

It is designed for indoor reconstructions. Given only a model, it checks
whether the reconstruction is **self-consistent and plausible** — holes,
ghosting, blur, needle artifacts, floaters, uneven surfaces, cross-view jumps —
not whether it matches the real room.

## Architecture

```mermaid
flowchart TD
    PLY[3DGS PLY model] --> N["0. Normalize<br/>up direction · floor · scale H · occupancy · free space"]
    N --> S["1. Survey<br/>stations · RGB / depth / alpha views"]
    S --> I["2. Inventory<br/>VLM object list · lift to 3D · merge · risk"]
    I --> B["3. Baseline<br/>scene statistics for tool calibration (no VLM)"]
    B --> A["4. Agent<br/>risk-ordered queue · per-target tool loop"]
    A --> R["5. Report<br/>standalone HTML with evidence images"]
    A <--> T["Tools: orbit · look_from · zoom · show_depth<br/>depth_layers · cross_view_check · planarity<br/>primitive_stats · record_finding · close_target"]
```

Each stage reads the previous stage's run directory and writes its own, so a
single stage can be re-run without repeating earlier work.

## Example walkthrough (every stage saved)

A complete example run is committed under
[`examples/walkthrough/example_run/`](examples/walkthrough/example_run/). It
uses a small synthetic room (`examples/example_scene/example.ply`, 7,226
Gaussians) and a deterministic offline VLM stub, so it needs **no API key**.
Reproduce it with:

```bash
python examples/build_walkthrough.py
```

The run contains 8 targets: three objects (`red box`, `table`, `blue chair`)
and five surfaces (four walls and the floor). The agent records one suspected
finding (`F001`, blur) and marks one object unreachable. The sections below
show real artifacts from this run.

### Step 0 — Normalize

Detect the up direction, floor, scale `H` and canonical frame; build occupancy
and free space. `overview.png` shows the top-down layout (stations in red,
occupied voxels dark, free space green). `strip.png` shows candidate up
directions for manual fallback when automatic detection fails.

<p>
  <img src="examples/walkthrough/example_run/00_normalize/overview.png" width="46%" alt="Normalized top-down occupancy and free-space map">
  <img src="examples/walkthrough/example_run/00_normalize/strip.png" width="40%" alt="Candidate up-direction strip">
</p>

Artifacts: [`00_normalize/frame.json`](examples/walkthrough/example_run/00_normalize/frame.json)
(`decision: auto`, `up_source: auto`, `H ≈ 1.0`),
[`overview.png`](examples/walkthrough/example_run/00_normalize/overview.png),
[`strip.png`](examples/walkthrough/example_run/00_normalize/strip.png),
[`occupancy.npz`](examples/walkthrough/example_run/00_normalize/occupancy.npz).

### Step 1 — Survey

Pick survey stations in free space and render 12 views per station (8
horizontal + 4 downward). Each view has RGB, depth and alpha.

<p>
  <img src="examples/walkthrough/example_run/01_survey/contact_sheets/s01.png" width="48%" alt="Survey contact sheet station s01">
  <img src="examples/walkthrough/example_run/01_survey/contact_sheets/s02.png" width="48%" alt="Survey contact sheet station s02">
</p>

Artifacts: [`01_survey/stations.json`](examples/walkthrough/example_run/01_survey/stations.json),
[`01_survey/views.json`](examples/walkthrough/example_run/01_survey/views.json),
[`01_survey/contact_sheets/`](examples/walkthrough/example_run/01_survey/contact_sheets/),
and all 24 view RGB/depth/alpha files under
[`01_survey/views/`](examples/walkthrough/example_run/01_survey/views/).

### Step 2 — Inventory

The VLM lists objects, walls, floor and regions per station; boxes are lifted to
3D, merged and scored for risk. In the example, the stub reports `red box`,
`table` and `blue chair` (plus wall/floor observations), which reconstruct to
three object targets and five surface targets.

<p>
  <img src="examples/walkthrough/example_run/02_inventory/annotated_overview.png" width="48%" alt="Inventory targets on the top-down map">
  <img src="examples/walkthrough/example_run/02_inventory/bbox_overlay/s01/s01_v04.png" width="48%" alt="Inventory bbox overlay">
</p>

Artifacts: [`02_inventory/inventory.json`](examples/walkthrough/example_run/02_inventory/inventory.json),
[`entries.json`](examples/walkthrough/example_run/02_inventory/entries.json),
[`risk_table.json`](examples/walkthrough/example_run/02_inventory/risk_table.json),
[`annotated_overview.png`](examples/walkthrough/example_run/02_inventory/annotated_overview.png),
[`bbox_overlay/`](examples/walkthrough/example_run/02_inventory/bbox_overlay/), and raw VLM replies in
[`02_inventory/raw/`](examples/walkthrough/example_run/02_inventory/raw/).

### Step 3 — Baseline

Compute scene-level statistics without calling the VLM: object primitive
statistics, depth-spread tiles and cross-view consistency pairs. Tools use
these percentiles to calibrate abnormal flags.

![Scene baseline summary](examples/walkthrough/figures/stage3_baseline.png)

Artifact: [`04_agent/scene_baseline.json`](examples/walkthrough/example_run/04_agent/scene_baseline.json)
(1,836 depth-spread tiles, 21 accepted cross-view pairs in the example).

### Step 4 — Agent inspection

Consolidate inventory targets, build a risk-ordered queue and inspect each
target in its own tool-calling conversation. For `o01` (red box) the example
agent calls `orbit` → `show_depth` (measurement `m01`) → `record_finding`
(suspected blur) → `close_target`. Surface targets call `planarity`; other
objects call `orbit` and close with a pass or unreachable verdict.

![Agent workflow](examples/walkthrough/figures/stage4_agent_workflow.png)

Example finding record:

```json
{
  "id": "F001",
  "target_id": "o01",
  "type": "blur",
  "severity": "medium",
  "status": "suspected",
  "evidence_views": ["o01_v00_e+00"],
  "measurements": ["m01"],
  "hypothesis": "The region appears locally blurred; Gaussian density may be low near the surface.",
  "location_basis": "target_center"
}
```

Artifacts: [`04_agent/inventory_merged.json`](examples/walkthrough/example_run/04_agent/inventory_merged.json),
[`queue.json`](examples/walkthrough/example_run/04_agent/queue.json),
[`findings.json`](examples/walkthrough/example_run/04_agent/findings.json),
[`target_states.json`](examples/walkthrough/example_run/04_agent/target_states.json),
[`budget.json`](examples/walkthrough/example_run/04_agent/budget.json),
[`run_summary.json`](examples/walkthrough/example_run/04_agent/run_summary.json),
[`target_logs/`](examples/walkthrough/example_run/04_agent/target_logs/) and rendered
[`04_agent/views/`](examples/walkthrough/example_run/04_agent/views/).

### Step 5 — Report

Generate the standalone offline HTML report with embedded evidence images,
checklist, finding cards, surface checks, coverage notes and call statistics.

![Report preview](examples/walkthrough/figures/stage5_report_preview.png)

Open the complete example report:
[`examples/walkthrough/example_run/05_report/report.html`](examples/walkthrough/example_run/05_report/report.html).

Artifacts: [`05_report/report.html`](examples/walkthrough/example_run/05_report/report.html)
and embedded assets under [`05_report/assets/`](examples/walkthrough/example_run/05_report/assets/).

## Installation

Requirements: Linux, Python >= 3.10 (tested with 3.12), NVIDIA GPU with CUDA,
[gsplat](https://github.com/nerfstudio-project/gsplat) (tested with PyTorch
2.4.0+cu121 and gsplat 1.5.3).

```bash
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
python scripts/check_env.py          # should print ALL CHECKS PASSED
```

Configure the VLM backend (never commit the real key):

```bash
cp configs/deepseek.env.example configs/deepseek.env
# edit configs/deepseek.env and set DEEPSEEK_API_KEY
# or export DEEPSEEK_API_KEY in your shell
python scripts/check_vlm.py          # should print result: PASS
```

## Quickstart

### Run the example scene

The example scene is already included at `examples/example_scene/example.ply`
and configured in `configs/scenes.yaml` with compact settings (2 stations,
320×240 renders):

```bash
python scripts/run_normalize.py --scene example
# Note the RUN_DIR printed at the end, e.g. data/runs/example/<timestamp>

python scripts/run_survey.py --run <RUN_DIR>
python scripts/run_inventory.py --run <RUN_DIR>
python scripts/run_baseline.py --run <RUN_DIR>
python scripts/run_agent.py --run <RUN_DIR>
python scripts/run_report.py --run <RUN_DIR>
```

`examples/run_example.sh` runs the non-VLM stages (normalize + survey)
automatically. To regenerate the committed example artifacts without an API
key, run `python examples/build_walkthrough.py`.

### Use your own scene

1. Put a standard 3DGS PLY (degree-3 SH with attributes `x y z f_dc_* f_rest_*
   opacity scale_* rot_*`) at `data/<scene>.ply`.
2. Add it to `configs/scenes.yaml`:

```yaml
scenes:
  my_room:
    ply: data/my_room.ply
    # optional manual up vector in the reconstruction frame:
    # up: [0.0, 0.0, 1.0]
```

3. Run the stages with `--scene my_room`.

If automatic up-direction detection fails, `run_normalize.py` writes
`00_normalize/strip.png` and exits with status 2. Pick an upright row from the
strip and pass `--up X Y Z` or add `up: [x, y, z]` to the scene entry.

Optional orbit debugging for selected targets:

```bash
python scripts/run_orbit.py --run <RUN_DIR> --targets o01,o02
```

## Tools

| Tool | Purpose |
|---|---|
| `orbit` | Render orbit views around a target with reachability and occlusion checks |
| `look_from` | Render one view from a specified azimuth and elevation |
| `zoom` | Re-render a pixel region with a narrower field of view |
| `show_depth` | Depth and opacity images; optional region statistics and `alpha_hole` |
| `depth_layers` | Detect multiple or diffuse depth layers along the view ray |
| `cross_view_check` | Reproject a region between views and compare depth and color |
| `planarity` | Measure wall/floor flatness from survey depth maps |
| `primitive_stats` | Gaussian statistics inside a target or view bbox with scene percentiles |
| `record_finding` | Register a validated finding; confirmed findings need supporting measurements |
| `close_target` | End a target's inspection with a verdict |

Vocabulary: defect types `floater`, `hole`, `blur`, `needle_artifact`,
`ghosting`, `surface_unevenness`, `cross_view_jump`, `implausible_object`,
`suspected_unobserved_region`; finding status `suspected` / `confirmed`;
severity `low` / `medium` / `high`; target status `pass`, `defect`,
`suspected`, `unreachable`, `not_inspected`, `error`.

## Configuration

- `configs/default.yaml`: thresholds, render settings, budgets, prompts, model
  backend, report options.
- `configs/scenes.yaml`: scene table (PLY path and optional overrides).
- `configs/deepseek.env.example`: API key template.

Paths in config files are resolved relative to the repository root. Random
processes are seeded by `seed` (default 0).

## Outputs

Every run is written to `data/runs/<scene>/<timestamp>/`:

```
config_snapshot.yaml   run.log
00_normalize/  frame.json  overview.png  strip.png  occupancy.npz
01_survey/     stations.json  views.json  views/  contact_sheets/
02_inventory/  inventory.json  entries.json  risk_table.json
               annotated_overview.png  bbox_overlay/  raw/
04_agent/      scene_baseline.json  inventory_merged.json  queue.json
               findings.json  target_states.json  budget.json
               run_summary.json  views.json  target_logs/  views/
05_report/     report.html  assets/
```

## Tests

```bash
python -m pytest -q -m "not gpu and not realdata"   # CPU-only
python -m pytest -q                                 # includes GPU/real-data tests
```

Markers: `gpu` (needs CUDA/gsplat), `realdata` (needs the example scene or a
generated run directory), `slow`. Tests skip automatically when data are
missing.

## Project layout

```
src/gsinspect/
  scene/       PLY I/O, canonical frame, normalization, occupancy, free space
  render/      camera math and gsplat renderer wrapper
  survey/      station selection, survey views, contact sheets
  inventory/   VLM inventory, lifting, merging, consolidation, risk table
  planning/    candidate poses, orbit planning, reachability, occlusion
  calib/       baseline statistics and depth/cross-view helpers
  tools/       agent tools and registry
  vlm/         DeepSeek backend, JSON repair, cache, prompts
  agent/       queue, per-target loop, session state, evidence rules
  report/      HTML report generator and glossary
  state.py     inspection map records (View, Target, Finding, Budget)
configs/       default.yaml, scenes.yaml, env example
scripts/       stage entry points (run_normalize.py ... run_report.py)
examples/      toy scene, offline walkthrough builder, saved artifacts
docs/          architecture notes (English / Chinese)
tests/         unit and integration tests
```

See [`docs/design.md`](docs/design.md) ([Chinese](docs/design.zh-CN.md)) for
the architecture, data formats and design decisions.

## Limitations

- Indoor scenes only; scenes without floor/wall structure fail at
  normalization or survey.
- Without source photos, findings describe model self-consistency, not ground
  truth; `suspected_unobserved_region` is listed separately and not counted as
  a defect.
- No automatic repair.
- Pipeline stages call the configured VLM API; review provider data handling
  and cost settings before running on sensitive scenes.

## Contributing

Issues and pull requests are welcome. See [`CONTRIBUTING.md`](CONTRIBUTING.md).

## License

Apache-2.0. See [`LICENSE`](LICENSE).
