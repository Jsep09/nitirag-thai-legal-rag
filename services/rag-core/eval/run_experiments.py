"""Retrieval experiment grid on the DEV set (WangchanX-Legal-ThaiCCL-RAG, train split).

uv run python -m eval.run_experiments [--dev-size 1000] [--workers 8] [--configs '[{...}, ...]']

NEVER evaluates on NitiBench. Default grid (each stage uses the best config so far, ranked by
recall@5 then MRR):
  1. hybrid_weights [0.5,0.5] / [0.4,0.6] / [0.3,0.7]  x  candidate_k 20 / 40
  2. bm25_tokenizer newmm_clean (newmm is covered by stage 1)
  3. query_expansion multi, hyde
  4. reranker llm (top 20 candidates)
One `EVAL_EXPERIMENT_RESULT {json}` line per config (worse ones included), then a ranked table.
Records are also appended to eval/reports/experiment-log.jsonl.
"""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Callable, Sequence
from typing import Any

from eval.dataset import EvalExample
from eval.devset import DEV_DATASET, DEV_SPLIT, LeakageIndex, assert_dev_only, load_devset
from eval.harness import (
    UsageCounter,
    emit_record,
    evaluate_retrieval,
    experiment_record,
    parse_config,
    split_config,
    usd,
)

MARKER = "EVAL_EXPERIMENT_RESULT"
SUMMARY_MARKER = "EVAL_EXPERIMENT_SUMMARY"

# Rough per-question LLM token budgets (input, output) for the cost estimate.
MULTI_TOKENS = (220, 130)
HYDE_TOKENS = (200, 260)
RERANK_OVERHEAD_IN, RERANK_OUT = 250, 80
CHARS_PER_TOKEN = 2.0  # conservative for Thai on gpt-4o tokenizers
RERANK_CHARS = 600

log = logging.getLogger("eval.experiments")

Config = dict[str, Any]
Stage = Callable[[Config], list[Config]]


def config_name(cfg: Config) -> str:
    return json.dumps(cfg, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def rank_key(result: dict[str, Any]) -> tuple[float, float]:
    m = result["metrics"]
    return (-m["recall@5"], -m["mrr"])


def ranked(results: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(results, key=rank_key)


BASELINE: Config = {"hybrid_weights": [0.5, 0.5], "candidate_k": 20}


def default_stages() -> list[Stage]:
    def weights_grid(_: Config) -> list[Config]:
        return [
            {"hybrid_weights": w, "candidate_k": k}
            for w in ([0.5, 0.5], [0.4, 0.6], [0.3, 0.7])
            for k in (20, 40)
        ]

    return [
        weights_grid,
        lambda best: [{**best, "bm25_tokenizer": "newmm_clean"}],
        lambda best: [{**best, "query_expansion": "multi"}, {**best, "query_expansion": "hyde"}],
        lambda best: [{**best, "reranker": "llm"}],
    ]


def estimate_cost(
    configs: Sequence[Config] | None, n: int, avg_candidate_chars: float = RERANK_CHARS
) -> dict[str, float]:
    """Estimated gpt-4o-mini spend. Default grid (configs=None): every LLM stage that will run."""
    if configs is None:
        configs = [{"query_expansion": "multi"}, {"query_expansion": "hyde"}, {"reranker": "llm"}]
    tin = tout = 0.0
    for c in configs:
        if c.get("query_expansion") == "multi":
            tin, tout = tin + n * MULTI_TOKENS[0], tout + n * MULTI_TOKENS[1]
        elif c.get("query_expansion") == "hyde":
            tin, tout = tin + n * HYDE_TOKENS[0], tout + n * HYDE_TOKENS[1]
        if c.get("reranker") == "llm":
            top_n = c.get("rerank_top_n", 20)
            per_doc = min(avg_candidate_chars, RERANK_CHARS) / CHARS_PER_TOKEN
            tin += n * (RERANK_OVERHEAD_IN + top_n * per_doc)
            tout += n * RERANK_OUT
    return {"tokens_in": tin, "tokens_out": tout, "usd": round(usd(tin, tout), 4)}


def run_config(
    rt: Any,
    cfg: Config,
    examples: list[EvalExample],
    workers: int,
    counter: UsageCounter | None,
    dev_stats: dict[str, Any],
) -> dict[str, Any]:
    mode, overrides = split_config(cfg)
    before = counter.snapshot() if counter else (0, 0, 0)
    res = evaluate_retrieval(rt.retriever(mode, overrides), examples, workers, top_k=10)
    after = counter.snapshot() if counter else (0, 0, 0)
    tin, tout = after[0] - before[0], after[1] - before[1]
    record = experiment_record(
        name=config_name(cfg),
        config=cfg,
        dataset=DEV_DATASET,
        split=DEV_SPLIT,
        result=res,
        extra={
            "mode": mode,
            "llm_usage": {"tokens_in": tin, "tokens_out": tout, "usd": round(usd(tin, tout), 4)},
            "dev_stats": dev_stats,
        },
    )
    emit_record(MARKER, record)
    return record


def run_grid(
    rt: Any,
    examples: list[EvalExample],
    stages: Sequence[Stage],
    workers: int,
    counter: UsageCounter | None,
    dev_stats: dict[str, Any],
) -> list[dict[str, Any]]:
    """Run stages in order; each stage receives the best config so far (by rank_key)."""
    results: list[dict[str, Any]] = []
    best: Config = dict(BASELINE)
    for stage in stages:
        stage_results = [
            run_config(rt, parse_config(c), examples, workers, counter, dev_stats)
            for c in stage(best)
        ]
        results.extend(stage_results)
        best = ranked(results)[0]["config"]
    return results


def format_table(results: Sequence[dict[str, Any]]) -> str:
    cols = ("recall@5", "mrr", "hit@5", "ndcg@10")
    lines = [f"{'#':>2}  " + "  ".join(f"{c:>8}" for c in cols) + "  p50ms  config"]
    for i, r in enumerate(ranked(results), start=1):
        m = r["metrics"]
        lat = (r.get("latency_ms") or {}).get("p50", 0.0)
        lines.append(
            f"{i:>2}  " + "  ".join(f"{m[c]:>8.4f}" for c in cols) + f"  {lat:>5.0f}  {r['name']}"
        )
    return "\n".join(lines)


def _read_questions_file(path: str) -> list[str]:
    with open(path, encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--dev-size", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--configs", default=None, help="JSON list of configs (overrides the grid)")
    ap.add_argument(
        "--max-cost-usd", type=float, default=5.0, help="abort if the estimate is higher"
    )
    ap.add_argument(
        "--nitibench-questions-file",
        default=None,
        help="one NitiBench-CCL question per line for the leakage check "
        "(default: read the question column only from the HF dataset)",
    )
    ap.add_argument("--skip-leakage-check", action="store_true", help="recorded in the output")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    assert_dev_only(DEV_DATASET, DEV_SPLIT)  # refuses NitiBench / non-train splits

    configs = [parse_config(c) for c in json.loads(args.configs)] if args.configs else None
    if configs is not None and not configs:
        raise SystemExit("--configs is empty")

    from rag_core.api import build_runtime
    from rag_core.config import get_settings

    rt = build_runtime(get_settings())
    corpus_ids = [d.metadata["uid"] for d in rt.corpus]
    avg_chars = sum(len(d.page_content) for d in rt.corpus) / max(len(rt.corpus), 1)

    leakage = None
    if not args.skip_leakage_check:
        if args.nitibench_questions_file:
            ref = _read_questions_file(args.nitibench_questions_file)
        else:
            from eval.dataset import load_questions  # question texts only, no gold

            ref = load_questions()
        leakage = LeakageIndex(ref)
        log.info("leakage index built from %d reference questions", len(leakage))
    examples, dev_stats = load_devset(
        corpus_ids, size=args.dev_size, seed=args.seed, leakage=leakage
    )
    if not examples:
        raise SystemExit(f"no usable dev questions; stats: {dev_stats}")

    est = estimate_cost(configs, len(examples), avg_chars)
    print(
        f"ESTIMATED_COST_USD {est['usd']} (gpt-4o-mini, ~{est['tokens_in']:.0f} in / "
        f"{est['tokens_out']:.0f} out tokens; excludes embeddings, <$0.05)",
        flush=True,
    )
    if est["usd"] > args.max_cost_usd:
        raise SystemExit(f"estimate ${est['usd']} exceeds --max-cost-usd {args.max_cost_usd}")

    counter = UsageCounter()
    if rt.aux_llm is not None:
        rt.aux_llm = rt.aux_llm.with_config(callbacks=[counter])

    stages: list[Stage] = [lambda _: configs] if configs is not None else default_stages()
    results = run_grid(rt, examples, stages, args.workers, counter, dev_stats)

    table = format_table(results)
    tin, tout, calls = counter.snapshot()
    summary = {
        "dataset": DEV_DATASET,
        "split": DEV_SPLIT,
        "n": len(examples),
        "dev_stats": dev_stats,
        "estimated_usd": est["usd"],
        "actual_llm_usd": round(usd(tin, tout), 4),
        "llm_calls": calls,
        "ranking": [r["name"] for r in ranked(results)],
        "best": ranked(results)[0]["config"],
    }
    print(table, flush=True)
    print(f"{SUMMARY_MARKER} {json.dumps(summary, ensure_ascii=False)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
