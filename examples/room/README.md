# Room example

This directory contains the saved artifacts of one complete run of `gsinspect`
on a real indoor scene.

## Scene and run

- **Scene**: `room` (Mip-NeRF 360 living room), 2,389,186 Gaussians, 538 MB
  standard 3DGS PLY, placed locally at `data/room.ply`. The PLY itself is not
  committed to this repository.
- **Configuration**: `configs/scenes.yaml` entry `room`, including the manual
  up vector `[-0.0181, -0.1208, 0.9925]` selected from the normalization strip.
- **VLM**: DeepSeek `deepseek-flash`, temperature 0.
- **Run directory (source)**: `data/runs/room/20261223-161154/`
- **Saved, curated copy**: [`example_run/`](example_run/)

Pipeline totals for this run:

| Stage | Result |
|---|---|
| 0 Normalize | 55,083 occupied voxels, 581 free cells, `H = 1.2344`, `floor_t = -0.1796`, `ceiling_found = false` |
| 1 Survey | 6 stations, 72 views, 1 rejected `too_close` attempt |
| 2 Inventory | 538 valid entries, 108 objects, 27 regions, 2 surfaces, 65/72 views covered |
| 3 Baseline | 135 object targets, 21,343 depth tiles, 29 accepted cross-view pairs |
| 4 Agent | 62 queued targets (33 objects, 27 regions, 2 surfaces); 17 pass, 21 defect, 3 suspected, 13 unreachable, 8 not inspected at the 500/500 scene call budget; 38 findings (23 confirmed, 15 suspected) |
| 5 Report | offline `report.html` with embedded evidence images |

## Re-run it

Place the PLY at `data/room.ply`, configure `DEEPSEEK_API_KEY`, then from the
repository root:

```bash
bash examples/room/run_example.sh
```

Or run the stages manually:

```bash
python scripts/run_normalize.py --scene room
python scripts/run_survey.py --run <RUN_DIR>
python scripts/run_inventory.py --run <RUN_DIR>
python scripts/run_baseline.py --run <RUN_DIR>
python scripts/run_agent.py --run <RUN_DIR>
python scripts/run_report.py --run <RUN_DIR>
```

## Saved artifacts

`example_run/` is a curated copy of the complete run. It keeps all JSON/CSV
artifacts, logs, contact sheets, bbox overlays, target logs and the standalone
report. Large raw image/depth arrays (`01_survey/views/`, `04_agent/views/`)
and VLM request logs are not committed because of size; the report embeds
every evidence image, and the figures below are generated from the full run.

| Stage | Path | Key files |
|---|---|---|
| 0 Normalize | `example_run/00_normalize/` | `frame.json`, `overview.png`, `strip.png`, `occupancy.npz` |
| 1 Survey | `example_run/01_survey/` | `stations.json`, `views.json`, `contact_sheets/` |
| 2 Inventory | `example_run/02_inventory/` | `inventory.json`, `entries.json`, `risk_table.json`, `annotated_overview.png`, `bbox_overlay/`, `raw/` |
| 3 Baseline | `example_run/04_agent/` | `scene_baseline.json` |
| 4 Agent | `example_run/04_agent/` | `inventory_merged.json`, `queue.json`, `findings.json`, `target_states.json`, `budget.json`, `run_summary.json`, `views.json`, `target_logs/` |
| 5 Report | `example_run/05_report/` | `report.html` |

## Figures

- `figures/stage0_overview_crop.png` — occupancy/free-space map cropped to the room region
- `figures/stage2_inventory_crop.png` — inventory targets and top queued targets
- `figures/stage3_baseline.png` — baseline percentiles and object-density histogram
- `figures/stage4_agent_workflow.png` — confirmed finding `F007` (region `r21`, floater): survey context, zoom evidence, and `depth_layers` measurement
- `figures/stage5_report_preview.png` — report preview composed from the generated report artifacts
