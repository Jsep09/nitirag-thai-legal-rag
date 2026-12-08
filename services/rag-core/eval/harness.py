"""Shared evaluation helpers: parallel retrieval scoring, config parsing, usage and logging."""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from statistics import mean, quantiles
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler

from eval.dataset import EvalExample
from eval.metrics import retrieval_metrics
from rag_core.config import EXPERIMENT_KEYS
from rag_core.ingest.chunking import section_key

KS = (1, 3, 5, 10)
# gpt-4o-mini list price per 1M tokens (USD), used only for cost estimates.
PRICE_IN, PRICE_OUT = 0.15, 0.60
REPORT_DIR = Path(os.environ.get("EVAL_REPORT_DIR", Path(__file__).parent / "reports"))
LOG_FILE = "experiment-log.jsonl"  # append-only

log = logging.getLogger("eval.harness")


def pct(values: list[float], p: int) -> float:
    if len(values) < 2:
        return round(values[0], 1) if values else 0.0
    return round(quantiles(values, n=100, method="inclusive")[p - 1], 1)


def retrieve_one(
    retriever: Any, ex: EvalExample, top_k: int, ks: Sequence[int] = KS
) -> tuple[dict[str, float], float]:
    t0 = time.perf_counter()
    hits = retriever.retrieve(ex.question, top_k)  # only the question reaches the retriever
    ms = (time.perf_counter() - t0) * 1000
    ids = [section_key(h.law, h.section) for h in hits]
    return retrieval_metrics(ids, ex.gold, ks), ms


def evaluate_retrieval(
    retriever: Any,
    examples: list[EvalExample],
    workers: int,
    top_k: int = 10,
    ks: Sequence[int] = KS,
) -> dict[str, Any]:
    """Mean retrieval metrics + latency percentiles over `examples` (no example is dropped)."""
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(lambda ex: retrieve_one(retriever, ex, top_k, ks), examples))
    per_q = [m for m, _ in results]
    lat = [ms for _, ms in results]
    metrics = {k: round(mean(m[k] for m in per_q), 4) for k in per_q[0]} if per_q else {}
    return {
        "n": len(examples),
        "metrics": metrics,
        "latency_ms": {"p50": pct(lat, 50), "p95": pct(lat, 95)},
    }


# ---------- experiment configs ----------


def parse_config(raw: str | dict[str, Any]) -> dict[str, Any]:
    """Validate an experiment config: a JSON object using EXPERIMENT_KEYS (+ optional 'mode')."""
    cfg = json.loads(raw) if isinstance(raw, str) else dict(raw)
    if not isinstance(cfg, dict):
        raise ValueError("config must be a JSON object")
    bad = set(cfg) - EXPERIMENT_KEYS - {"mode"}
    if bad:
        raise ValueError(f"unknown config keys {sorted(bad)}; allowed: {sorted(EXPERIMENT_KEYS)}")
    return cfg


def split_config(cfg: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """(retriever mode, settings overrides). Mode defaults to hybrid, or hybrid_rerank when a
    reranker is requested."""
    overrides = {k: v for k, v in cfg.items() if k != "mode"}
    mode = cfg.get("mode") or (
        "hybrid_rerank" if overrides.get("reranker", "noop") != "noop" else "hybrid"
    )
    return mode, overrides


class UsageCounter(BaseCallbackHandler):
    """Thread-safe token counter for the auxiliary (expansion / rerank) LLM calls."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.tokens_in = 0
        self.tokens_out = 0
        self.calls = 0

    def on_llm_end(self, response: Any, **kwargs: Any) -> None:
        tin = tout = 0
        for gens in response.generations:
            for g in gens:
                usage = getattr(getattr(g, "message", None), "usage_metadata", None) or {}
                tin += int(usage.get("input_tokens", 0))
                tout += int(usage.get("output_tokens", 0))
        with self._lock:
            self.tokens_in += tin
            self.tokens_out += tout
            self.calls += 1

    def snapshot(self) -> tuple[int, int, int]:
        with self._lock:
            return self.tokens_in, self.tokens_out, self.calls


def usd(tokens_in: float, tokens_out: float) -> float:
    return (tokens_in * PRICE_IN + tokens_out * PRICE_OUT) / 1_000_000


def git_commit() -> str:
    return os.environ.get("RAILWAY_GIT_COMMIT_SHA") or "unknown"


def experiment_record(
    *,
    name: str,
    config: dict[str, Any],
    dataset: str,
    split: str,
    result: dict[str, Any],
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """One log record per evaluated config; always emitted, including configs that got worse."""
    return {
        "timestamp": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_commit": git_commit(),
        "name": name,
        "config": config,
        "dataset": dataset,
        "split": split,
        "n": result["n"],
        "metrics": result["metrics"],
        "latency_ms": result.get("latency_ms"),
        **(extra or {}),
    }


def emit_record(marker: str, record: dict[str, Any]) -> None:
    """Print the record (durable copy in deployment logs) and append it to the JSONL log."""
    line = json.dumps(record, ensure_ascii=False)
    print(f"{marker} {line}", flush=True)
    try:
        REPORT_DIR.mkdir(parents=True, exist_ok=True)
        with (REPORT_DIR / LOG_FILE).open("a", encoding="utf-8") as f:  # append-only
            f.write(line + "\n")
    except OSError as e:
        log.warning("could not append to %s (%s); the printed line is the record", LOG_FILE, e)
