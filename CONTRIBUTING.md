# Contributing

Thanks for considering a contribution!

## Development setup

```bash
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
python -m pip install pytest
python scripts/check_env.py
```

The core pipeline uses CUDA/gsplat. CPU-only tests do not need a GPU:

```bash
python -m pytest -q -m "not gpu and not realdata"
```

If you change rendering, tools or normalization, also run the full test suite
on a machine with CUDA:

```bash
python -m pytest -q
```

## Conventions

- Keep numeric parameters in `configs/default.yaml`; do not hard-code
  thresholds in pipeline code.
- New agent tools live in `src/gsinspect/tools/`, one module per tool, and are
  registered in `src/gsinspect/tools/__init__.py`.
- All user-facing strings, prompts, reports and documentation are in English;
  Chinese README/design translations live in the `*.zh-CN.md` files.
- Do not commit API keys, `configs/deepseek.env`, private data or large run
  outputs. The committed room example lives under `examples/room/`; see its
  README for provenance and the command sequence.
- Add or update tests for changed behaviour.

## Reporting issues

Please include your Python/PyTorch/gsplat versions, GPU model, the command you
ran, and relevant logs or JSON artifacts (without secrets).
