"""Full evaluation suite on NitiBench-CCL: every retrieval mode + an end-to-end sample.

uv run python -m eval.run_suite [--modes dense,bm25,hybrid] [--limit N] [--e2e 100] [--workers 8]
    [--config '{"hybrid_weights":[0.4,0.6],"answer_top_k":8}']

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
import random
import time
from datetime import UTC, datetime
from statistics import mean
from typing import Any

from eval.dataset import EvalExample, load_examples
from eval.harness import (
    KS,
    PRICE_IN,
    PRICE_OUT,
    REPORT_DIR,
    UsageCounter,
    emit_record,
    evaluate_retrieval,
    experiment_record,
    git_commit,
    parse_config,
    pct,
    split_config,
)
from eval.metrics import citation_prf
from rag_core.config import get_settings
from rag_core.ingest.chunking import section_key

MARKER = "EVAL_SUITE_RESULT"
NITIBENCH_CCL_SIZE = 3729

log = logging.getLogger("eval.suite")


def eval_retrieval(
    rt: Any,
    mode: str,
    examples: list[EvalExample],
    workers: int,
    overrides: dict[str, Any] | None = None,
) -> dict:
    retriever = rt.retriever(mode, overrides) if overrides else rt.retriever(mode)
    return {"mode": mode, **evaluate_retrieval(retriever, examples, workers, top_k=10, ks=KS)}


def eval_e2e(
    rt: Any, mode: str, examples: list[EvalExample], overrides: dict[str, Any] | None = None
) -> dict:
    from langchain_community.callbacks import get_openai_callback

    from rag_core.generation.chain import generate

    eff = rt.effective_settings(overrides) if overrides else rt.settings
    retriever = rt.retriever(mode, overrides) if overrides else rt.retriever(mode)
    rows: list[dict[str, float]] = []
    lat: list[float] = []
    tok_in = tok_out = 0
    for ex in examples:
        t0 = time.perf_counter()
        with get_openai_callback() as cb:
            hits = retriever.retrieve(ex.question, eff.answer_k)
            res = generate(rt.chain, ex.question, hits, rt.config, eff.max_context_chars)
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
        "answer_k": eff.answer_k,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--modes", default="dense,bm25,hybrid")
    ap.add_argument("--limit", type=int, default=None, help="retrieval questions (default: all)")
    ap.add_argument("--e2e", type=int, default=100, help="end-to-end sample size (0 to skip)")
    ap.add_argument("--e2e-mode", default="hybrid")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--config",
        default=None,
        help="JSON experiment config (e.g. the dev-set winner); replaces --modes/--e2e-mode",
    )
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")

    from rag_core.api import build_runtime

    rt = build_runtime(get_settings())
    # Never drop NitiBench questions: the full run must see the whole CCL split.
    examples = load_examples(expected_n=None if args.limit else NITIBENCH_CCL_SIZE)
    if not args.limit:
        assert len(examples) <= NITIBENCH_CCL_SIZE
    log.info("loaded %d NitiBench-CCL questions", len(examples))
    cfg = parse_config(args.config) if args.config else None
    overrides: dict[str, Any] = {}
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    e2e_mode = args.e2e_mode
    if cfg is not None:
        e2e_mode, overrides = split_config(cfg)
        modes = [e2e_mode]
        counter = UsageCounter()
        if getattr(rt, "aux_llm", None) is not None:
            rt.aux_llm = rt.aux_llm.with_config(callbacks=[counter])
    retr_set = examples[: args.limit] if args.limit else examples

    report: dict[str, Any] = {
        "dataset": "VISAI-AI/nitibench (ccl)",
        "timestamp": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "embedding_model": rt.settings.openai_embed_model,
        "git_commit": git_commit(),
        "config": cfg,
        "retrieval": [],
        "e2e": None,
    }
    for mode in modes:
        log.info("retrieval eval: %s on %d questions", mode, len(retr_set))
        report["retrieval"].append(eval_retrieval(rt, mode, retr_set, args.workers, overrides))
        log.info("done %s: %s", mode, report["retrieval"][-1])
        if cfg is not None:  # every config is logged, better or worse
            emit_record(
                "EVAL_EXPERIMENT_RESULT",
                experiment_record(
                    name="nitibench-final",
                    config=cfg,
                    dataset="VISAI-AI/nitibench",
                    split="ccl",
                    result=report["retrieval"][-1],
                ),
            )

    if args.e2e:
        sample = random.Random(args.seed).sample(examples, min(args.e2e, len(examples)))
        log.info("end-to-end eval: %s on %d sampled questions", e2e_mode, len(sample))
        report["e2e"] = eval_e2e(rt, e2e_mode, sample, overrides)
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
