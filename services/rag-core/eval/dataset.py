"""Defensive loader for NitiBench CCL questions with multi-label gold sections."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from rag_core.ingest.chunking import SchemaError, normalize_section, section_key

DATASET = "VISAI-AI/nitibench"
CONFIG = "ccl"
QUESTION_FIELDS = ("question", "query", "input")
GOLD_FIELDS = ("relevant_laws", "relevant_sections", "gold_sections", "sections", "laws")
LAW_KEYS = ("law_name", "law", "title", "statute")
SECTION_KEYS = ("section_num", "section_number", "section", "section_id")


@dataclass(frozen=True)
class EvalExample:
    question: str
    gold: frozenset[str]  # section ids: "law|section" (or bare section if ignore_law)


def _first(d: Mapping[str, Any], keys: tuple[str, ...]) -> Any:
    for k in keys:
        if k in d and d[k] is not None:
            return d[k]
    return None


def gold_ids(raw: Any, *, ignore_law: bool = False) -> frozenset[str]:
    """Accepts a list of {law_name, section_num} dicts (or 'law|section' strings)."""
    ids: set[str] = set()
    for item in raw or []:
        if isinstance(item, Mapping):
            law, sec = _first(item, LAW_KEYS), _first(item, SECTION_KEYS)
            if sec is None:
                continue
            ids.add(normalize_section(sec) if ignore_law else section_key(str(law or ""), str(sec)))
        elif isinstance(item, str) and "|" in item:
            law, sec = item.rsplit("|", 1)
            ids.add(normalize_section(sec) if ignore_law else section_key(law, sec))
    return frozenset(ids)


def rows_to_examples(
    rows: Iterable[Mapping[str, Any]], *, ignore_law: bool = False
) -> list[EvalExample]:
    out: list[EvalExample] = []
    cols: list[str] | None = None
    q_col = g_col = ""
    for row in rows:
        if cols is None:
            cols = list(row.keys())
            q_col = next((c for c in QUESTION_FIELDS if c in cols), "")
            g_col = next((c for c in GOLD_FIELDS if c in cols), "")
            if not q_col or not g_col:
                raise SchemaError(
                    f"Cannot find question/gold columns (tried {QUESTION_FIELDS} / {GOLD_FIELDS}). "
                    f"Available columns: {cols}"
                )
        gold = gold_ids(row[g_col], ignore_law=ignore_law)
        if gold:
            out.append(EvalExample(str(row[q_col]), gold))
    return out


def load_examples(split: str | None = None, *, ignore_law: bool = False) -> list[EvalExample]:
    from datasets import load_dataset

    ds = load_dataset(DATASET, CONFIG, **({"split": split} if split else {}))
    if hasattr(ds, "keys"):  # DatasetDict: prefer test
        name = "test" if "test" in ds else next(iter(ds.keys()))
        ds = ds[name]
    return rows_to_examples(ds, ignore_law=ignore_law)
