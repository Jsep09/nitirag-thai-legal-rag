"""Dev set for retrieval experiments: WangchanX-Legal-ThaiCCL-RAG, TRAIN split only.

The `test` split of this dataset likely overlaps NitiBench-CCL, so it is never loaded.
Dev questions that duplicate a NitiBench-CCL question (normalized exact match, or character
3-gram Jaccard >= 0.8) are removed. Only NitiBench question *texts* are read for that check.
"""

from __future__ import annotations

import json
import logging
import random
import re
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from eval.dataset import EvalExample
from rag_core.ingest.chunking import SchemaError, normalize_section, section_key

DEV_DATASET = "airesearch/WangchanX-Legal-ThaiCCL-RAG"
DEV_SPLIT = "train"
QUESTION_COL = "question"
POSITIVES_COL = "positive_contexts"
NEAR_DUP_JACCARD = 0.8

log = logging.getLogger("eval.devset")

_THAI_DIGITS = str.maketrans("๐๑๒๓๔๕๖๗๘๙", "0123456789")
_BE_VARIANTS = re.compile(r"พ\s*\.?\s*ศ\s*\.?")  # พ.ศ. / พ.ศ / พศ. / พ. ศ.


def assert_dev_only(dataset: str, split: str) -> None:
    """Experiments must never evaluate on NitiBench, nor on the dev dataset's test split."""
    if "nitibench" in dataset.lower():
        raise AssertionError(f"experiments must not run on NitiBench (got {dataset!r})")
    if split != DEV_SPLIT:
        raise AssertionError(f"dev set must use split {DEV_SPLIT!r} only (got {split!r})")


# ---------- normalisation ----------


def normalize_law(title: str) -> str:
    """Law title key tolerant to spacing, Thai digits, and 'พ.ศ.' spelling variants."""
    s = unicodedata.normalize("NFC", str(title)).translate(_THAI_DIGITS)
    s = _BE_VARIANTS.sub("", s)
    return "".join(c for c in s if c.isalnum() or unicodedata.category(c).startswith("M")).lower()


def normalize_question(q: str) -> str:
    s = unicodedata.normalize("NFC", str(q)).translate(_THAI_DIGITS).lower()
    return "".join(c for c in s if not (c.isspace() or unicodedata.category(c)[0] in "PSZC"))


def _grams(s: str, n: int = 3) -> frozenset[str]:
    return frozenset(s[i : i + n] for i in range(max(len(s) - n + 1, 1))) if s else frozenset()


class LeakageIndex:
    """Detect dev questions that duplicate reference (NitiBench-CCL) questions."""

    def __init__(self, reference_questions: Iterable[str], threshold: float = NEAR_DUP_JACCARD):
        self.threshold = threshold
        self._exact: set[str] = set()
        self._grams: list[frozenset[str]] = []
        self._postings: dict[str, list[int]] = defaultdict(list)
        for q in reference_questions:
            norm = normalize_question(q)
            if not norm or norm in self._exact:
                continue
            self._exact.add(norm)
            g = _grams(norm)
            idx = len(self._grams)
            self._grams.append(g)
            for gram in g:
                self._postings[gram].append(idx)

    def __len__(self) -> int:
        return len(self._grams)

    def check(self, question: str) -> str | None:
        """'exact' | 'near' | None."""
        norm = normalize_question(question)
        if norm in self._exact:
            return "exact"
        g = _grams(norm)
        if not g:
            return None
        overlap: Counter[int] = Counter()
        for gram in g:
            overlap.update(self._postings.get(gram, ()))
        for idx, inter in overlap.items():
            union = len(g) + len(self._grams[idx]) - inter
            if union and inter / union >= self.threshold:
                return "near"
        return None


# ---------- parsing ----------


def _as_obj(v: Any) -> Any:
    if isinstance(v, str):
        try:
            return json.loads(v)
        except ValueError:
            return v
    return v


def parse_positives(raw: Any) -> list[tuple[str, str]]:
    """positive_contexts -> [(law_title, section)] (items lacking either are skipped)."""
    out: list[tuple[str, str]] = []
    for item in _as_obj(raw) or []:
        if not isinstance(item, Mapping):
            continue
        meta = _as_obj(item.get("metadata")) or {}
        if not isinstance(meta, Mapping):
            continue
        law, sec = meta.get("law_title"), meta.get("section")
        if law is None or sec is None or not str(sec).strip():
            continue
        out.append((str(law), str(sec)))
    return out


class GoldMapper:
    """Map (law_title, section) to corpus ids: exact key, then normalised law title, then a
    unique containment match on normalised titles. Tracks per-tier counts."""

    def __init__(self, corpus_ids: Iterable[str]):
        self.ids = set(corpus_ids)
        self._by_law: dict[str, dict[str, str]] = defaultdict(dict)  # norm law -> {section: id}
        for cid in self.ids:
            law, _, sec = cid.rpartition("|")
            self._by_law[normalize_law(law)][sec] = cid
        self.counts: Counter[str] = Counter()

    def map(self, law: str, section: str) -> str | None:
        exact = section_key(law, section)
        if exact in self.ids:
            self.counts["exact"] += 1
            return exact
        sec = normalize_section(section)
        nl = normalize_law(law)
        if nl in self._by_law and sec in self._by_law[nl]:
            self.counts["normalized"] += 1
            return self._by_law[nl][sec]
        if nl:
            cands = {
                self._by_law[k][sec]
                for k in self._by_law
                if sec in self._by_law[k] and (nl in k or k in nl)
            }
            if len(cands) == 1:
                self.counts["contains"] += 1
                return next(iter(cands))
        self.counts["unmatched"] += 1
        return None

    def match_rate(self) -> float:
        total = sum(self.counts.values())
        return round(1 - self.counts["unmatched"] / total, 4) if total else 0.0


def _columns_check(cols: list[str]) -> None:
    if QUESTION_COL not in cols or POSITIVES_COL not in cols:
        raise SchemaError(
            f"Expected columns {QUESTION_COL!r} and {POSITIVES_COL!r} in {DEV_DATASET}. "
            f"Available columns: {cols}"
        )


def build_devset(
    rows: Iterable[Mapping[str, Any]],
    corpus_ids: Iterable[str],
    *,
    size: int | None = 1000,
    seed: int = 13,
    leakage: LeakageIndex | None = None,
) -> tuple[list[EvalExample], dict[str, Any]]:
    """Seeded, lazily-filtered dev sample. Rows are visited in a seeded random order; a row is
    dropped if none of its gold sections is in the corpus, or if it leaks from NitiBench; the
    first `size` survivors are kept. Stats describe the rows visited."""
    rows = list(rows)
    if rows:
        _columns_check(list(rows[0].keys()))
    mapper = GoldMapper(corpus_ids)
    order = list(range(len(rows)))
    random.Random(seed).shuffle(order)
    kept: list[EvalExample] = []
    stats: Counter[str] = Counter()
    for i in order:
        if size and len(kept) >= size:
            break
        row = rows[i]
        stats["visited"] += 1
        pos = parse_positives(row[POSITIVES_COL])
        gold = {g for law, sec in pos if (g := mapper.map(law, sec))}
        if not gold:
            stats["dropped_gold_not_in_corpus"] += 1
            continue
        if len(gold) < len({(law, normalize_section(sec)) for law, sec in pos}):
            stats["partial_gold"] += 1
        q = str(row[QUESTION_COL])
        if leakage is not None and (verdict := leakage.check(q)):
            stats[f"dropped_leak_{verdict}"] += 1
            continue
        kept.append(EvalExample(q, frozenset(gold)))
    out = {
        "dataset": DEV_DATASET,
        "split": DEV_SPLIT,
        "rows_total": len(rows),
        "seed": seed,
        "requested": size,
        "kept": len(kept),
        "visited": stats["visited"],
        "dropped_gold_not_in_corpus": stats["dropped_gold_not_in_corpus"],
        "partial_gold": stats["partial_gold"],
        "leakage_check": leakage is not None,
        "dropped_leak_exact": stats["dropped_leak_exact"],
        "dropped_leak_near": stats["dropped_leak_near"],
        "gold_match": dict(mapper.counts),
        "gold_match_rate": mapper.match_rate(),
    }
    log.info("dev set: %s", out)
    if size and len(kept) < size:
        log.warning("only %d usable dev questions (requested %d)", len(kept), size)
    return kept, out


def load_dev_rows(split: str = DEV_SPLIT) -> Sequence[Mapping[str, Any]]:
    assert_dev_only(DEV_DATASET, split)
    from datasets import load_dataset

    ds = load_dataset(DEV_DATASET, split=split)
    _columns_check(list(ds.column_names))
    return ds


def load_devset(
    corpus_ids: Iterable[str],
    *,
    size: int | None = 1000,
    seed: int = 13,
    leakage: LeakageIndex | None = None,
) -> tuple[list[EvalExample], dict[str, Any]]:
    return build_devset(load_dev_rows(), corpus_ids, size=size, seed=seed, leakage=leakage)
