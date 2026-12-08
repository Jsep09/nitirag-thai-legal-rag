"""Eval suite helpers (no network)."""

from __future__ import annotations

from dataclasses import dataclass

from eval.dataset import EvalExample
from eval.run_suite import eval_retrieval, pct


@dataclass
class _Hit:
    law: str
    section: str


class _FakeRetriever:
    def retrieve(self, query: str, top_k: int, config=None):
        return [_Hit("ป.พ.พ.", "849"), _Hit("ป.พ.พ.", "850")][:top_k]


class _FakeRuntime:
    def retriever(self, mode: str) -> _FakeRetriever:
        return _FakeRetriever()


def test_pct_handles_small_inputs() -> None:
    assert pct([], 95) == 0.0
    assert pct([12.0], 95) == 12.0
    assert pct([1.0, 2.0, 3.0, 4.0], 50) == 2.5


def test_eval_retrieval_aggregates_metrics_and_latency() -> None:
    from rag_core.ingest.chunking import section_key

    gold = frozenset({section_key("ป.พ.พ.", "849")})
    examples = [EvalExample("q1", gold), EvalExample("q2", frozenset({section_key("x", "1")}))]
    out = eval_retrieval(_FakeRuntime(), "dense", examples, workers=2)
    assert out["n"] == 2
    assert out["metrics"]["hit@1"] == 0.5
    assert out["metrics"]["mrr"] == 0.5
    assert set(out["latency_ms"]) == {"p50", "p95"}
