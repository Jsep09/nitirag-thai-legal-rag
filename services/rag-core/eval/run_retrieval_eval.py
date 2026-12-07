"""Retrieval evaluation on NitiBench CCL.

uv run python -m eval.run_retrieval_eval --mode hybrid --limit 100 [--ignore-law]
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import UTC, datetime
from pathlib import Path
from statistics import mean

from eval.dataset import EvalExample, load_examples
from eval.metrics import retrieval_metrics
from rag_core.config import get_settings
from rag_core.ingest.chunking import normalize_section, section_key
from rag_core.retrieval import MODES, Retriever

REPORT_DIR = Path(__file__).parent / "reports"
KS = (1, 3, 5, 10)


def evaluate(
    retriever: Retriever, examples: list[EvalExample], *, top_k: int = 10, ignore_law: bool = False
) -> dict[str, float]:
    per_q: list[dict[str, float]] = []
    for ex in examples:
        hits = retriever.retrieve(ex.question, top_k)
        ids = [
            normalize_section(h.section) if ignore_law else section_key(h.law, h.section)
            for h in hits
        ]
        per_q.append(retrieval_metrics(ids, ex.gold, KS))
    return {k: round(mean(m[k] for m in per_q), 4) for k in per_q[0]} if per_q else {}


def to_markdown(report: dict) -> str:
    rows = "\n".join(f"| {k} | {v:.4f} |" for k, v in report["metrics"].items())
    return (
        f"# Retrieval eval: {report['mode']}\n\n"
        f"- timestamp: {report['timestamp']}\n- n: {report['n']}\n"
        f"- ignore_law: {report['ignore_law']}\n\n"
        f"| metric | value |\n|---|---|\n{rows}\n"
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=MODES, default="hybrid")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--split", default=None)
    ap.add_argument("--ignore-law", action="store_true", help="match on section number only")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO)

    from rag_core.api import build_runtime

    settings = get_settings()
    rt = build_runtime(settings)
    examples = load_examples(args.split, ignore_law=args.ignore_law)
    if args.limit:
        examples = examples[: args.limit]
    metrics = evaluate(rt.retriever(args.mode), examples, ignore_law=args.ignore_law)

    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    report = {
        "timestamp": stamp,
        "mode": args.mode,
        "n": len(examples),
        "ignore_law": args.ignore_law,
        "metrics": metrics,
    }
    REPORT_DIR.mkdir(exist_ok=True)
    base = REPORT_DIR / f"{stamp}-{args.mode}"
    base.with_suffix(".json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    base.with_suffix(".md").write_text(to_markdown(report))
    print(to_markdown(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
