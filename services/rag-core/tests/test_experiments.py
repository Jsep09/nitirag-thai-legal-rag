import json

from eval.dataset import EvalExample
from eval.harness import parse_config, split_config
from eval.run_experiments import default_stages, estimate_cost, format_table, ranked, run_grid
from rag_core.config import Settings


class Hit:
    def __init__(self, law, section):
        self.law, self.section = law, section


class FakeRetriever:
    def __init__(self, good_rank):
        self.good_rank = good_rank

    def retrieve(self, query, top_k, config=None):
        hits = [Hit("L", str(i)) for i in range(10, 10 + top_k)]
        hits[self.good_rank - 1] = Hit("L", "1")
        return hits


class FakeRuntime:
    """Quality improves with each 'feature' in the config, to exercise the staged grid."""

    def __init__(self):
        self.seen = []

    def retriever(self, mode, overrides=None):
        o = overrides or {}
        self.seen.append((mode, o))
        rank = 6
        rank -= 1 if o.get("hybrid_weights") == [0.3, 0.7] else 0
        rank -= 1 if o.get("bm25_tokenizer") == "newmm_clean" else 0
        rank -= 2 if o.get("query_expansion") == "hyde" else 0
        rank += 3 if o.get("reranker") == "llm" else 0  # this one gets worse
        return FakeRetriever(rank)


def test_grid_runs_all_stages_logs_every_config_and_ranks(capsys, tmp_path, monkeypatch):
    import eval.harness as h

    monkeypatch.setattr(h, "REPORT_DIR", tmp_path)
    ex = [EvalExample("q", frozenset({"L|1"}))]
    results = run_grid(FakeRuntime(), ex, default_stages(), 2, None, {"kept": 1})
    assert len(results) == 6 + 1 + 2 + 1
    lines = [ln for ln in capsys.readouterr().out.splitlines() if ln.startswith("EVAL_EXPERIMENT")]
    assert len(lines) == len(results)  # including the configs that got worse
    rec = json.loads(lines[0].split(" ", 1)[1])
    assert {"git_commit", "config", "dataset", "split", "n", "metrics"} <= set(rec)
    assert rec["dataset"] == "airesearch/WangchanX-Legal-ThaiCCL-RAG" and rec["split"] == "train"
    log = (tmp_path / h.LOG_FILE).read_text().splitlines()
    assert len(log) == len(results)
    best = ranked(results)[0]
    assert best["config"]["query_expansion"] == "hyde"
    assert best["metrics"]["recall@5"] >= ranked(results)[-1]["metrics"]["recall@5"]
    assert "hyde" in format_table(results).splitlines()[1]


def test_split_config_and_validation():
    assert split_config({"candidate_k": 40}) == ("hybrid", {"candidate_k": 40})
    assert split_config({"reranker": "llm"})[0] == "hybrid_rerank"
    try:
        parse_config('{"labels": 1}')
    except ValueError:
        pass
    else:
        raise AssertionError("unknown key accepted")


def test_cost_estimate_default_grid_is_small():
    est = estimate_cost(None, 1000)
    assert 0.5 < est["usd"] < 3
    assert estimate_cost([{"candidate_k": 20}], 1000)["usd"] == 0


def test_defaults_unchanged_and_overrides_validated():
    s = Settings()
    assert (s.top_k, s.candidate_k, s.weights, s.reranker) == (5, 20, (0.5, 0.5), "noop")
    assert (s.rrf_c, s.query_expansion, s.bm25_tokenizer, s.answer_k) == (60, "none", "newmm", 5)
    assert s.with_overrides(None) is s
    o = s.with_overrides({"hybrid_weights": [0.4, 0.6], "answer_top_k": 8, "reranker": "llm"})
    assert o.weights == (0.4, 0.6) and o.answer_k == 8 and o.reranker == "llm"
    assert s.answer_k == 5


def test_suite_eval_retrieval_passes_overrides():
    from eval.run_suite import eval_retrieval

    out = eval_retrieval(
        FakeRuntime(), "hybrid", [EvalExample("q", frozenset({"L|1"}))], 1, {"reranker": "llm"}
    )
    assert out["mode"] == "hybrid" and out["n"] == 1
