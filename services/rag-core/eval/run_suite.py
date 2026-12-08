"""Full evaluation suite on NitiBench-CCL: every retrieval mode + an end-to-end sample.

uv run python -m eval.run_suite [--modes dense,bm25,hybrid] [--limit N] [--e2e 100] [--workers 8]

Retrieval: Hit/Recall/Precision@k, MRR, nDCG@10 against the multi-label gold sections,
plus per-query retrieval latency (p50/p95).
End-to-end (sample): citation precision/recall/F1 of the generated answer vs gold
sections, answerable rate, end-to-end latency and token cost.

The combined report is written to eval/reports/suite-<timestamp>.json and printed on one
line prefixed with EVAL_SUITE_RESULT, so it can be read back from deployment logs.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from statistics import mean, quantiles
from typing import Any

from eval.dataset import EvalExample, load_examples
from eval.metrics import citation_prf, retrieval_metrics
from rag_core.config import get_settings
from rag_core.ingest.chunking import section_key

# Writable in the non-root container (HOME=/app/data); falls back to eval/reports locally.
REPORT_DIR = Path(os.environ.get("EVAL_REPORT_DIR", Path(__file__).parent / "reports"))
KS = (1, 3, 5, 10)
MARKER = "EVAL_SUITE_RESULT"

# gpt-4o-mini list price per 1M tokens (USD), used only for the cost estimate.
PRICE_IN, PRICE_OUT = 0.15, 0.60

log = logging.getLogger("eval.suite")


def pct(values: list[float], p: int) -> float:
    if len(values) < 2:
        return round(values[0], 1) if values else 0.0
    return round(quantiles(values, n=100, method="inclusive")[p - 1], 1)


def _retrieve_one(retriever: Any, ex: EvalExample, top_k: int) -> tuple[dict[str, float], float]:
    t0 = time.perf_counter()
    hits = retriever.retrieve(ex.question, top_k)
    ms = (time.perf_counter() - t0) * 1000
    ids = [section_key(h.law, h.section) for h in hits]
    return retrieval_metrics(ids, ex.gold, KS), ms


def eval_retrieval(rt: Any, mode: str, examples: list[EvalExample], workers: int) -> dict:
    retriever = rt.retriever(mode)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(lambda ex: _retrieve_one(retriever, ex, 10), examples))
    per_q = [m for m, _ in results]
    lat = [ms for _, ms in results]
    metrics = {k: round(mean(m[k] for m in per_q), 4) for k in per_q[0]}
    return {
        "mode": mode,
        "n": len(examples),
        "metrics": metrics,
        "latency_ms": {"p50": pct(lat, 50), "p95": pct(lat, 95)},
    }


def eval_e2e(rt: Any, mode: str, examples: list[EvalExample]) -> dict:
    from langchain_community.callbacks import get_openai_callback

    from rag_core.generation.chain import generate

    rows: list[dict[str, float]] = []
    lat: list[float] = []
    tok_in = tok_out = 0
    for ex in examples:
        t0 = time.perf_counter()
        with get_openai_callback() as cb:
            hits = rt.retriever(mode).retrieve(ex.question, rt.settings.top_k)
            res = generate(rt.chain, ex.question, hits, rt.config, rt.settings.max_context_chars)
        lat.append((time.perf_counter() - t0) * 1000)
        tok_in += cb.prompt_tokens
        tok_out += cb.completion_tokens
        cited = {section_key(h.law, h.section) for h in res.citations}
        p, r, f = citation_prf(cited, ex.gold)
        rows.append(
            {
                "citation_precision": p,
                "citation_recall": r,
                "citation_f1": f,
                "answerable_rate": float(res.is_answerable),
                "dropped_citation_rate": float(bool(res.dropped_citations)),
            }
        )
    n = len(rows)
    cost = (tok_in * PRICE_IN + tok_out * PRICE_OUT) / 1_000_000
    return {
        "mode": mode,
        "n": n,
        "metrics": {k: round(mean(r[k] for r in rows), 4) for k in rows[0]} if rows else {},
        "latency_ms": {"p50": pct(lat, 50), "p95": pct(lat, 95)},
        "cost_usd_per_query": round(cost / n, 6) if n else 0.0,
        "model": rt.settings.openai_chat_model,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--modes", default="dense,bm25,hybrid")
    ap.add_argument("--limit", type=int, default=None, help="retrieval questions (default: all)")
    ap.add_argument("--e2e", type=int, default=100, help="end-to-end sample size (0 to skip)")
    ap.add_argument("--e2e-mode", default="hybrid")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")

    from rag_core.api import build_runtime

    rt = build_runtime(get_settings())
    examples = load_examples()
    log.info("loaded %d NitiBench-CCL questions", len(examples))
    retr_set = examples[: args.limit] if args.limit else examples

    report: dict[str, Any] = {
        "dataset": "VISAI-AI/nitibench (ccl)",
        "timestamp": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "embedding_model": rt.settings.openai_embed_model,
        "retrieval": [],
        "e2e": None,
    }
    for mode in [m.strip() for m in args.modes.split(",") if m.strip()]:
        log.info("retrieval eval: %s on %d questions", mode, len(retr_set))
        report["retrieval"].append(eval_retrieval(rt, mode, retr_set, args.workers))
        log.info("done %s: %s", mode, report["retrieval"][-1])

    if args.e2e:
        sample = random.Random(args.seed).sample(examples, min(args.e2e, len(examples)))
        log.info("end-to-end eval: %s on %d sampled questions", args.e2e_mode, len(sample))
        report["e2e"] = eval_e2e(rt, args.e2e_mode, sample)
        log.info("done e2e: %s", report["e2e"])

    # Print first: the log line is the durable copy (container disks are ephemeral).
    print(f"{MARKER} {json.dumps(report, ensure_ascii=False)}", flush=True)
    try:
        REPORT_DIR.mkdir(parents=True, exist_ok=True)
        out = REPORT_DIR / f"suite-{report['timestamp'].replace(':', '')}.json"
        out.write_text(json.dumps(report, indent=2, ensure_ascii=False))
        log.info("wrote %s", out)
    except OSError as e:
        log.warning("could not write report file (%s); result is in the log line above", e)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
