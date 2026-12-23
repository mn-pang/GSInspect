Scene: {scene} (canonical frame: z up, floor at z=0, length unit H; for this scene H = {H:.2f} reconstruction units).

Target entry:
```json
{target_json}
```

Risk: total {risk_total:.3f} (semantic {risk_semantic:.3f}, primitive {risk_primitive:.3f}, coverage {risk_coverage:.3f}); position confidence {position_confidence}; seen in {n_seen} survey views.

Scene baseline: {baseline_note}

Budget: this target allows at most {max_views} views and {max_calls} model calls (including existence verification and this conversation).

Survey context: up to {n_context} images below come from the survey stage; the red box marks this target. {context_note}

{focus_note}

First confirm what the object looks like, then choose the first tool according to the system prompt: surface objects start with `planarity`, other objects start with `orbit`.
