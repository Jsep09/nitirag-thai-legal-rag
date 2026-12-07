import math

import pytest

from eval.check_thresholds import check
from eval.dataset import gold_ids, rows_to_examples
from eval.metrics import citation_prf, hit_at_k, mrr, ndcg_at_k, precision_at_k, recall_at_k

R = ["a", "x", "b", "y", "c"]
G = {"a", "b", "z"}


def test_hit():
    assert hit_at_k(R, G, 1) == 1.0
    assert hit_at_k(["x", "y"], G, 5) == 0.0


def test_recall():
    assert recall_at_k(R, G, 1) == pytest.approx(1 / 3)
    assert recall_at_k(R, G, 3) == pytest.approx(2 / 3)
    assert recall_at_k(R, set(), 3) == 0.0


def test_precision():
    assert precision_at_k(R, G, 3) == pytest.approx(2 / 3)
    assert precision_at_k([], G, 3) == 0.0


def test_mrr():
    assert mrr(["x", "y", "b"], G) == pytest.approx(1 / 3)
    assert mrr(["x"], G) == 0.0


def test_ndcg():
    # hits at ranks 1 and 3; ideal has 3 relevant at ranks 1..3
    dcg = 1 + 1 / math.log2(4)
    ideal = 1 + 1 / math.log2(3) + 1 / math.log2(4)
    assert ndcg_at_k(R, G, 3) == pytest.approx(dcg / ideal)
    assert ndcg_at_k(["a"], {"a"}, 5) == pytest.approx(1.0)
    assert ndcg_at_k(["a", "a"], {"a"}, 5) == pytest.approx(1.0)  # duplicates not double counted


def test_citation_prf():
    p, r, f = citation_prf({"a", "q"}, {"a", "b"})
    assert (p, r) == (0.5, 0.5)
    assert f == pytest.approx(0.5)
    assert citation_prf(set(), {"a"}) == (0.0, 0.0, 0.0)


def test_gold_and_examples():
    raw = [{"law_name": "L  X", "section_num": "๕"}, {"law_name": "M", "section_num": "6"}]
    assert gold_ids(raw) == frozenset({"L X|5", "M|6"})
    assert gold_ids(raw, ignore_law=True) == frozenset({"5", "6"})
    ex = rows_to_examples(
        [{"question": "q", "relevant_laws": raw}, {"question": "e", "relevant_laws": []}]
    )
    assert len(ex) == 1


def test_thresholds():
    assert check({"recall@5": 0.5}, {"recall@5": 0.4}) == []
    assert check({"recall@5": 0.3}, {"recall@5": 0.4})
    assert check({}, {"recall@5": 0.0})
