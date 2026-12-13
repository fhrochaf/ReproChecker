"""Local tracing: one JSON object per line in `<run>/logs/trace.jsonl`.

Two sources write to it:
- `TraceCallbackHandler`, attached to every graph invocation, records each
  chat-model call: graph node, agent name, model, token usage, latency,
  errors (and, if enabled, the prompt and response).
- `Tracer.event(...)`, called by stages, gates and the Scopus client for
  non-LLM events (stage start/end, gate decisions, HTTP requests, quota).

`summarize_usage()` aggregates token counts for `reprochecker usage <run>`.
"""

from __future__ import annotations

import json
import threading
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.outputs import LLMResult


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


class Tracer:
    def __init__(self, path: Path, enabled: bool = True, log_prompts: bool = False):
        self.path = path
        self.enabled = enabled
        self.log_prompts = log_prompts
        self._lock = threading.Lock()
        path.parent.mkdir(parents=True, exist_ok=True)

    def event(self, kind: str, **fields: Any) -> None:
        if not self.enabled:
            return
        record = {"ts": _now(), "event": kind, **fields}
        line = json.dumps(record, ensure_ascii=False, default=str)
        with self._lock, self.path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    def callback(self) -> "TraceCallbackHandler":
        return TraceCallbackHandler(self)


class TraceCallbackHandler(BaseCallbackHandler):
    """Records chat-model calls. Node/agent come from LangGraph/our metadata."""

    def __init__(self, tracer: Tracer):
        self.tracer = tracer
        self._starts: dict[UUID, dict[str, Any]] = {}

    def on_chat_model_start(self, serialized, messages, *, run_id, parent_run_id=None, tags=None, metadata=None, **kw):
        metadata = metadata or {}
        params = kw.get("invocation_params") or {}
        info = {
            "node": metadata.get("langgraph_node"),
            "agent": metadata.get("agent"),
            "eid": metadata.get("eid"),
            "model": params.get("model") or params.get("model_name") or metadata.get("ls_model_name"),
            "provider": metadata.get("ls_provider"),
            "t0": time.perf_counter(),
        }
        if self.tracer.log_prompts:
            info["prompt"] = [[_message(m) for m in batch] for batch in messages]
        self._starts[run_id] = info

    def on_llm_end(self, response: LLMResult, *, run_id, parent_run_id=None, **kw):
        info = self._starts.pop(run_id, {})
        t0 = info.pop("t0", None)
        usage = _usage_from_result(response)
        record = {**info, **usage, "latency_s": round(time.perf_counter() - t0, 3) if t0 else None}
        if self.tracer.log_prompts:
            record["response"] = [_generation(g) for gens in response.generations for g in gens]
        self.tracer.event("llm_call", run_id=str(run_id), **record)

    def on_llm_error(self, error: BaseException, *, run_id, parent_run_id=None, **kw):
        info = self._starts.pop(run_id, {})
        info.pop("t0", None)
        self.tracer.event("llm_error", run_id=str(run_id), error=repr(error), **info)


def _message(m: Any) -> dict[str, Any]:
    out: dict[str, Any] = {"role": m.type, "content": m.content}
    calls = getattr(m, "tool_calls", None)
    if calls:
        out["tool_calls"] = [{"name": c.get("name"), "args": c.get("args")} for c in calls]
    return out


def _generation(g: Any) -> dict[str, Any]:
    """One model output: its text and, for tool-using or structured output, the tool calls it made."""
    msg = getattr(g, "message", None)
    out: dict[str, Any] = {"text": g.text}
    calls = getattr(msg, "tool_calls", None)
    if calls:
        out["tool_calls"] = [{"name": c.get("name"), "args": c.get("args")} for c in calls]
    return out


def _usage_from_result(response: LLMResult) -> dict[str, Any]:
    """Token usage from the message's `usage_metadata` (provider-agnostic), with fallbacks."""
    for gens in response.generations:
        for g in gens:
            msg = getattr(g, "message", None)
            um = getattr(msg, "usage_metadata", None)
            if um:
                out = {
                    "input_tokens": um.get("input_tokens", 0),
                    "output_tokens": um.get("output_tokens", 0),
                    "total_tokens": um.get("total_tokens", 0),
                }
                details = um.get("output_token_details") or {}
                if "reasoning" in details:
                    out["reasoning_tokens"] = details["reasoning"]
                in_details = um.get("input_token_details") or {}
                if "cache_read" in in_details:
                    out["cached_input_tokens"] = in_details["cache_read"]
                return out
    tu = (response.llm_output or {}).get("token_usage") or {}
    return {
        "input_tokens": tu.get("prompt_tokens", 0),
        "output_tokens": tu.get("completion_tokens", 0),
        "total_tokens": tu.get("total_tokens", 0),
    }


def summarize_usage(trace_path: Path) -> dict[str, dict[str, int]]:
    """Token totals grouped by `agent | model`, plus an overall `TOTAL` row."""
    totals: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    if not trace_path.exists():
        return {}
    with trace_path.open(encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            if rec.get("event") != "llm_call":
                continue
            key = f"{rec.get('agent') or rec.get('node') or '?'} | {rec.get('model') or '?'}"
            for bucket in (key, "TOTAL"):
                t = totals[bucket]
                t["calls"] += 1
                for k in ("input_tokens", "output_tokens", "total_tokens", "reasoning_tokens", "cached_input_tokens"):
                    t[k] += int(rec.get(k) or 0)
    return {k: dict(v) for k, v in totals.items()}
