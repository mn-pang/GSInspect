"""DeepSeek VLM backend (OpenAI-compatible chat completions).

Responsibilities:
- resolve the API key from an environment variable or a local env file;
- send text + image messages;
- request JSON output and repair malformed replies;
- cache responses by request hash;
- write one call-log directory per actual HTTP request.
"""

from __future__ import annotations

import base64
import copy
import hashlib
import json
import logging
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    BadRequestError,
    InternalServerError,
    OpenAI,
    RateLimitError,
)

from ..config import REPO_ROOT
from .base import VLMResponse
from .json_parse import JSONParseError, extract_json

log = logging.getLogger(__name__)

_RETRYABLE = (APITimeoutError, APIConnectionError, RateLimitError,
              InternalServerError)


@dataclass
class _RawResponse:
    text: str
    model: str
    usage: dict[str, Any]
    latency_s: float
    raw: dict[str, Any]
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    reasoning: str | None = None


def resolve_api_key(env_name: str, key_file: str | Path | None,
                    repo_root: str | Path = REPO_ROOT) -> tuple[str, str]:
    """Return ``(key, source)``.  Never log or print the key itself."""
    value = os.environ.get(env_name, "").strip()
    if value:
        return value, "env"
    if key_file:
        path = Path(key_file)
        if not path.is_absolute():
            path = Path(repo_root) / path
        if path.exists():
            for raw in path.read_text(encoding="utf-8").splitlines():
                line = raw.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                name, _, val = line.partition("=")
                if name.strip() != env_name:
                    continue
                val = val.strip().strip('"').strip("'")
                if val:
                    return val, f"file:{path}"
    raise RuntimeError(
        f"VLM API key not found: set ${env_name}, or fill {key_file} "
        f"(see the [vlm] section in configs/default.yaml)")


def _usage_to_dict(usage: Any) -> dict[str, Any]:
    if usage is None:
        return {}
    if hasattr(usage, "model_dump"):
        return usage.model_dump(exclude_none=True)
    if isinstance(usage, dict):
        return dict(usage)
    try:
        return dict(usage)
    except Exception:
        return {"value": str(usage)}


def _sum_usage(dst: dict[str, Any], src: dict[str, Any]) -> dict[str, Any]:
    for key, value in src.items():
        if value is None:
            continue
        if isinstance(value, dict):
            dst[key] = _sum_usage(dst.get(key, {}), value)
        elif isinstance(value, (int, float)) and not isinstance(value, bool):
            dst[key] = dst.get(key, 0) + value
    return dst


def _normalise_tool_calls(tool_calls: Any) -> list[dict[str, Any]]:
    """Normalise OpenAI/DeepSeek tool calls to ``{id,name,arguments}``."""
    normalised: list[dict[str, Any]] = []
    for call in tool_calls or []:
        if isinstance(call, dict):
            function = call.get("function") or {}
            call_id = call.get("id", "")
            name = function.get("name", "")
            arguments = function.get("arguments", "")
        else:
            function = getattr(call, "function", None)
            call_id = getattr(call, "id", "")
            name = getattr(function, "name", "") if function is not None else ""
            arguments = (getattr(function, "arguments", "")
                         if function is not None else "")
        if isinstance(arguments, dict):
            arguments = json.dumps(arguments, ensure_ascii=False)
        normalised.append({
            "id": str(call_id),
            "name": str(name),
            "arguments": str(arguments),
        })
    return normalised


def _sanitize_label(meta: str | None) -> str:
    label = re.sub(r"[^0-9A-Za-z_.-]+", "_", meta or "call").strip("_")
    return label[:120] or "call"


def _message_parts(messages: list[dict[str, Any]]):
    """Return (sanitized messages, image references) for request logging."""
    sanitized = copy.deepcopy(messages)
    refs: list[dict[str, Any]] = []
    for message in sanitized:
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            if not isinstance(part, dict) or part.get("type") != "image_url":
                continue
            image = part.get("image_url") or {}
            url = image.get("url", "")
            if not isinstance(url, str) or not url.startswith("data:"):
                continue
            header, _, b64 = url.partition(",")
            try:
                raw = base64.b64decode(b64)
            except Exception:
                image["url"] = "<data-url; undecodable>"
                continue
            digest = hashlib.sha256(raw).hexdigest()
            mime = header[5:].split(";")[0] if header.startswith("data:") else ""
            refs.append({"sha256": digest, "bytes": len(raw), "mime": mime})
            image["url"] = f"<data-url sha256={digest} bytes={len(raw)} mime={mime}>"
    return sanitized, refs


class DeepSeekVLM:
    """DeepSeek adapter implementing :class:`gsinspect.vlm.base.VLM`."""

    def __init__(self, cfg: dict[str, Any], *,
                 call_log_dir: str | Path | None = None,
                 use_cache: bool | None = None,
                 repo_root: str | Path = REPO_ROOT) -> None:
        self.cfg = dict(cfg)
        self.model = str(cfg.get("model", "deepseek-flash"))
        self.temperature = float(cfg.get("temperature", 0.0))
        self.timeout_s = float(cfg.get("timeout_s", 120))
        self.max_retries = int(cfg.get("max_retries", 3))
        self.max_reparse_attempts = int(cfg.get("max_reparse_attempts", 2))
        self.backoff_s = float(cfg.get("retry_backoff_s", 2.0))
        self.json_mode = bool(cfg.get("json_mode", True))
        self._json_mode_supported = True

        repo_root = Path(repo_root)
        key, source = resolve_api_key(
            str(cfg.get("api_key_env", "DEEPSEEK_API_KEY")),
            cfg.get("api_key_file"), repo_root)
        self.key_source = source
        self.client = OpenAI(
            api_key=key,
            base_url=str(cfg.get("base_url", "https://api.deepseek.com")),
            timeout=self.timeout_s,
            max_retries=0,
        )

        self.use_cache = bool(cfg.get("cache", True)) if use_cache is None else bool(use_cache)
        cache_dir = Path(cfg.get("cache_dir", "data/vlm_cache"))
        if not cache_dir.is_absolute():
            cache_dir = repo_root / cache_dir
        self.cache_dir = cache_dir
        if self.use_cache:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

        self.call_log_dir = None if call_log_dir is None else Path(call_log_dir)
        self._seq: int | None = None
        # Optional hook: called immediately before every real HTTP send
        # (including retries and format fallbacks) so callers can pre-charge
        # and enforce budget limits.  None keeps the default behaviour.
        self.request_guard = None

    # ---- public interface ------------------------------------------
    def chat(self, messages: list[dict[str, Any]], *,
             schema: dict[str, Any] | None = None,
             meta: str | None = None,
             tools: list[dict[str, Any]] | None = None,
             tool_choice: str | dict[str, Any] | None = None,
             json_mode: bool | None = None) -> VLMResponse:
        started = time.time()
        # Native tool calling and JSON response_format are not combined.
        if json_mode is None:
            use_json = schema is not None and self.json_mode and not tools
        else:
            use_json = bool(json_mode) and self.json_mode and not tools
        convo = copy.deepcopy(messages)
        total_usage: dict[str, Any] = {}
        n_requests = 0
        all_cached = True

        request_hash = self._request_hash(convo, use_json, tools, tool_choice)
        raw, cached, usage = self._complete(
            convo, use_json, meta, request_hash, reparse=0,
            tools=tools, tool_choice=tool_choice)
        n_requests += 1
        all_cached = all_cached and cached
        _sum_usage(total_usage, usage)

        data: dict[str, Any] | None = None
        if schema is not None:
            try:
                data = extract_json(raw.text)
            except JSONParseError as exc:
                last_error = exc
                for attempt in range(1, self.max_reparse_attempts + 1):
                    convo = convo + [
                        {"role": "assistant", "content": raw.text},
                        {"role": "user", "content": (
                            f"The previous reply is not valid JSON (error: {last_error}). "
                            "Output only one valid JSON object with no Markdown "
                            "fences, explanation or other text.")},
                    ]
                    request_hash = self._request_hash(
                        convo, use_json, tools, tool_choice)
                    raw, cached, usage = self._complete(
                        convo, use_json, meta, request_hash,
                        reparse=attempt, tools=tools,
                        tool_choice=tool_choice)
                    n_requests += 1
                    all_cached = all_cached and cached
                    _sum_usage(total_usage, usage)
                    try:
                        data = extract_json(raw.text)
                        break
                    except JSONParseError as exc2:
                        last_error = exc2
                else:
                    raise RuntimeError(
                        "VLM reply is not valid JSON after "
                        f"{self.max_reparse_attempts} repair attempts; "
                        f"last error: {last_error}") from last_error

        return VLMResponse(
            text=raw.text, data=data, model=raw.model, usage=total_usage,
            latency_s=time.time() - started, cached=all_cached,
            n_requests=n_requests, raw=raw.raw,
            tool_calls=list(raw.tool_calls), reasoning=raw.reasoning)

    # ---- HTTP request, cache and logging ---------------------------
    def _request_hash(self, messages: list[dict[str, Any]],
                      json_mode: bool,
                      tools: list[dict[str, Any]] | None = None,
                      tool_choice: Any = None) -> str:
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "json_mode": bool(json_mode),
        }
        if tools is not None:
            payload["tools"] = tools
        if tool_choice is not None:
            payload["tool_choice"] = tool_choice
        blob = json.dumps(payload, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def _cache_path(self, request_hash: str) -> Path:
        return self.cache_dir / f"{request_hash}.json"

    def _cache_load(self, request_hash: str) -> dict[str, Any] | None:
        path = self._cache_path(request_hash)
        if not path.exists():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:  # corrupted cache entry: ignore it
            log.warning("ignoring unreadable cache entry %s: %s", path, exc)
            return None

    def _cache_store(self, request_hash: str, doc: dict[str, Any]) -> None:
        path = self._cache_path(request_hash)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(doc, ensure_ascii=False, indent=2),
                       encoding="utf-8")
        os.replace(tmp, path)

    def _next_call_dir(self, meta: str | None, reparse: int) -> Path | None:
        if self.call_log_dir is None:
            return None
        self.call_log_dir.mkdir(parents=True, exist_ok=True)
        if self._seq is None:
            max_seq = 0
            for entry in self.call_log_dir.iterdir():
                match = re.match(r"^(\d{4})_", entry.name)
                if match:
                    max_seq = max(max_seq, int(match.group(1)))
            self._seq = max_seq
        self._seq += 1
        label = _sanitize_label(meta)
        if reparse:
            label += f"_reparse{reparse}"
        path = self.call_log_dir / f"{self._seq:04d}_{label}"
        path.mkdir(parents=True, exist_ok=False)
        return path

    @staticmethod
    def _write_json(path: Path, doc: dict[str, Any]) -> None:
        path.write_text(json.dumps(doc, ensure_ascii=False, indent=2),
                        encoding="utf-8")

    def _complete(self, messages: list[dict[str, Any]], use_json: bool,
                  meta: str | None, request_hash: str,
                  reparse: int,
                  tools: list[dict[str, Any]] | None = None,
                  tool_choice: Any = None,
                  ) -> tuple[_RawResponse, bool, dict[str, Any]]:
        if self.use_cache:
            cached = self._cache_load(request_hash)
            if cached is not None:
                usage = cached.get("usage", {})
                raw = _RawResponse(
                    text=cached.get("text", ""),
                    model=cached.get("model", self.model),
                    usage=usage,
                    latency_s=float(cached.get("latency_s", 0.0)),
                    raw=cached.get("raw", {}),
                    tool_calls=list(cached.get("tool_calls", []) or []),
                    reasoning=cached.get("reasoning"))
                return raw, True, usage

        log_dir = self._next_call_dir(meta, reparse)
        if log_dir is not None:
            sanitized, images = _message_parts(messages)
            request_doc = {
                "meta": meta,
                "model": self.model,
                "temperature": self.temperature,
                "json_mode": bool(use_json),
                "messages": sanitized,
                "images": images,
                "request_hash": request_hash,
                "reparse": reparse,
            }
            if tools is not None:
                request_doc["tools"] = tools
            if tool_choice is not None:
                request_doc["tool_choice"] = tool_choice
            self._write_json(log_dir / "request.json", request_doc)

        attempts = 0
        latency = 0.0
        while True:
            attempts += 1
            started = time.time()
            kwargs: dict[str, Any] = {
                "model": self.model,
                "messages": messages,
                "temperature": self.temperature,
            }
            if use_json:
                kwargs["response_format"] = {"type": "json_object"}
            if tools is not None:
                kwargs["tools"] = tools
            if tool_choice is not None:
                kwargs["tool_choice"] = tool_choice
            try:
                if getattr(self, "request_guard", None) is not None:
                    self.request_guard()
                response = self.client.chat.completions.create(**kwargs)
            except BadRequestError as exc:
                latency += time.time() - started
                if use_json and self._json_mode_supported:
                    log.warning("JSON response_format rejected (%s); "
                                "falling back to prompt-only JSON", exc)
                    self._json_mode_supported = False
                    use_json = False
                    continue
                self._write_error(log_dir, exc, attempts)
                raise
            except Exception as exc:
                latency += time.time() - started
                if self._is_retryable(exc) and attempts <= self.max_retries:
                    delay = self.backoff_s * (2 ** (attempts - 1))
                    log.warning("VLM request failed (attempt %d/%d): %s; "
                                "retrying in %.1fs", attempts,
                                self.max_retries + 1, exc, delay)
                    time.sleep(delay)
                    continue
                self._write_error(log_dir, exc, attempts)
                raise
            latency = time.time() - started
            break

        choice = response.choices[0]
        text = choice.message.content or ""
        if isinstance(text, list):
            text = "".join(
                str(part.get("text", "")) if isinstance(part, dict) else str(part)
                for part in text)
        usage = _usage_to_dict(getattr(response, "usage", None))
        model = getattr(response, "model", None) or self.model
        tool_calls = _normalise_tool_calls(
            getattr(choice.message, "tool_calls", None))
        reasoning = getattr(choice.message, "reasoning_content", None)
        raw_doc = {
            "id": getattr(response, "id", None),
            "created": getattr(response, "created", None),
            "finish_reason": getattr(choice, "finish_reason", None),
            "reasoning": reasoning,
            "tool_calls": tool_calls,
        }
        raw = _RawResponse(text=text, model=model, usage=usage,
                           latency_s=latency, raw=raw_doc,
                           tool_calls=tool_calls, reasoning=reasoning)

        if log_dir is not None:
            try:
                parsed = extract_json(text)
            except JSONParseError:
                parsed = None
            self._write_json(log_dir / "response.json", {
                "model": model,
                "id": raw_doc["id"],
                "created": raw_doc["created"],
                "finish_reason": raw_doc["finish_reason"],
                "reasoning": reasoning,
                "tool_calls": tool_calls,
                "text": text,
                "parsed": parsed,
                "usage": usage,
                "latency_s": latency,
                "attempts": attempts,
            })

        if self.use_cache:
            self._cache_store(request_hash, {
                "model": model,
                "text": text,
                "usage": usage,
                "latency_s": latency,
                "raw": raw_doc,
                "tool_calls": tool_calls,
                "reasoning": reasoning,
                "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            })
        return raw, False, usage

    @staticmethod
    def _is_retryable(exc: Exception) -> bool:
        if isinstance(exc, _RETRYABLE):
            return True
        if isinstance(exc, APIStatusError):
            return int(getattr(exc, "status_code", 0)) >= 500
        return False

    def _write_error(self, log_dir: Path | None, exc: Exception,
                     attempts: int) -> None:
        if log_dir is None:
            return
        self._write_json(log_dir / "response.json", {
            "error": type(exc).__name__,
            "message": str(exc),
            "attempts": attempts,
        })
