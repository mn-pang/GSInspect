# Example walkthrough

The committed run in `example_run/` was produced by:

```bash
python examples/build_walkthrough.py
```

It uses the synthetic room in `../example_scene/example.ply` and a
deterministic offline VLM stub, so no API key is required. Stage artifacts:

| Stage | Directory | Key files |
|---|---|---|
| 0 Normalize | `example_run/00_normalize/` | `frame.json`, `overview.png`, `strip.png`, `occupancy.npz` |
| 1 Survey | `example_run/01_survey/` | `stations.json`, `views.json`, `views/`, `contact_sheets/` |
| 2 Inventory | `example_run/02_inventory/` | `inventory.json`, `entries.json`, `risk_table.json`, `annotated_overview.png`, `bbox_overlay/`, `raw/` |
| 3 Baseline | `example_run/04_agent/` | `scene_baseline.json` |
| 4 Agent | `example_run/04_agent/` | `inventory_merged.json`, `queue.json`, `findings.json`, `target_states.json`, `budget.json`, `run_summary.json`, `target_logs/`, `views/` |
| 5 Report | `example_run/05_report/` | `report.html`, `assets/` |

Preview figures used by the root READMEs are in `figures/`.
