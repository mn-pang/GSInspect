#!/usr/bin/env python
"""Connectivity check for the configured VLM backend.

Sends a synthetic image (white background, one red square), requires a JSON
reply, and verifies: a reply arrives, the answer is correct, the response
carries a model field, and JSON parsing succeeds.  The API key is never
printed.  This check always hits the network (the response cache is bypassed).
"""
from __future__ import annotations

import argparse
import base64
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gsinspect.config import REPO_ROOT, load_yaml  # noqa: E402
from gsinspect.vlm import DeepSeekVLM  # noqa: E402

SCHEMA = {
    "type": "object",
    "properties": {
        "count": {"type": "integer"},
        "color": {"type": "string"},
    },
    "required": ["count", "color"],
}


def _make_test_image(path: Path) -> Path:
    from PIL import Image, ImageDraw

    image = Image.new("RGB", (256, 256), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle([96, 96, 159, 159], fill=(220, 30, 30))
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)
    return path


def _data_url(path: Path) -> str:
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _parse_count(value) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config-dir", default=str(REPO_ROOT / "configs"))
    args = ap.parse_args()

    cfg = load_yaml(Path(args.config_dir) / "default.yaml")
    vlm_cfg = cfg.get("vlm")
    if not isinstance(vlm_cfg, dict):
        print("ERROR: missing [vlm] section in configs/default.yaml", file=sys.stderr)
        return 2

    out_dir = REPO_ROOT / "data" / "check_vlm"
    image_path = _make_test_image(out_dir / "red_square_256.png")

    try:
        vlm = DeepSeekVLM(vlm_cfg, call_log_dir=out_dir / "calls",
                          use_cache=False)
    except RuntimeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    prompt = (
        "This is a test image. Answer two questions: how many squares are in "
        "the image, and what color are they? Output only one JSON object in "
        'the format {"count": <integer>, "color": "<color>"} with no other text.'
    )
    messages = [{
        "role": "user",
        "content": [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": _data_url(image_path)}},
        ],
    }]

    print("[check_vlm]")
    print(f"key source: {vlm.key_source}")
    print(f"endpoint: {vlm_cfg.get('base_url')}")
    print(f"requested model: {vlm.model} | json_mode: on | cache: off")

    try:
        response = vlm.chat(messages, schema=SCHEMA, meta="check_vlm")
    except Exception as exc:
        print(f"ERROR: VLM call failed: {type(exc).__name__}: {exc}",
              file=sys.stderr)
        return 1

    print(f"reply text: {response.text.strip()}")
    print(f"parsed JSON: {json.dumps(response.data, ensure_ascii=False)}")
    print(f"response model field: {response.model or '<missing>'}")
    print(f"latency: {response.latency_s:.2f} s | requests: {response.n_requests}")
    usage = response.usage or {}
    print("usage: "
          f"prompt_tokens={usage.get('prompt_tokens', '?')} "
          f"completion_tokens={usage.get('completion_tokens', '?')} "
          f"total_tokens={usage.get('total_tokens', '?')}")
    log_dir = out_dir / "calls"
    entries = sorted(p for p in log_dir.iterdir() if p.is_dir()) if log_dir.exists() else []
    if entries:
        print(f"call log: {entries[-1]}")

    data = response.data or {}
    count = _parse_count(data.get("count"))
    color = str(data.get("color", "")).strip()
    color_ok = color.lower() in {"red", "crimson", "scarlet"} or "red" in color.lower()

    problems: list[str] = []
    if count != 1:
        problems.append(f"count={count!r}, expected 1")
    if not color_ok:
        problems.append(f"color={color!r}, expected red")
    if not response.model:
        problems.append("response has no model field")
    if response.data is None:
        problems.append("JSON parsing failed")

    print(f"count check: {count} (expected 1) -> {'OK' if count == 1 else 'FAIL'}")
    print(f"color check: {color or '<empty>'} -> {'OK' if color_ok else 'FAIL'}")
    if problems:
        print("result: FAIL")
        for problem in problems:
            print(f"  - {problem}")
        return 1
    print("result: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
