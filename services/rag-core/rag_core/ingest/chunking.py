"""Section-based chunking: one Document per legal section."""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from langchain_core.documents import Document

STATUTE_DATASET = "VISAI-AI/nitibench-statute"
STATUTE_SPLIT = "ccl"

LAW_FIELDS = ("law_name", "law", "title", "statute", "statute_name", "act_name", "name")
CONTENT_FIELDS = ("section_content", "content", "text", "section_text", "body", "description")
SECTION_FIELDS = ("section_num", "section_number", "section", "section_id")


class SchemaError(ValueError):
    """Raised when a dataset does not expose the fields we need."""


def _pick(columns: Iterable[str], candidates: tuple[str, ...], what: str) -> str:
    cols = list(columns)
    for c in candidates:
        if c in cols:
            return c
    raise SchemaError(
        f"Could not find a {what} column (tried {list(candidates)}). Available columns: {cols}"
    )


def normalize_section(value: Any) -> str:
    """Canonical section id: Thai digits -> ASCII, drop 'มาตรา', strip spaces."""
    s = str(value).strip().translate(str.maketrans("๐๑๒๓๔๕๖๗๘๙", "0123456789"))
    for prefix in ("มาตรา", "section", "Section"):
        s = s.removeprefix(prefix)
    return "".join(s.split())


def section_key(law: str, section: str) -> str:
    return f"{' '.join(law.split())}|{normalize_section(section)}"


def rows_to_documents(rows: Iterable[Mapping[str, Any]]) -> list[Document]:
    """Convert dataset rows to one Document per section (empty content skipped)."""
    docs: list[Document] = []
    columns: list[str] | None = None
    law_col = content_col = sec_col = ""
    for row in rows:
        if columns is None:
            columns = list(row.keys())
            law_col = _pick(columns, LAW_FIELDS, "law-name")
            content_col = _pick(columns, CONTENT_FIELDS, "content")
            sec_col = _pick(columns, SECTION_FIELDS, "section")
        content = str(row.get(content_col) or "").strip()
        if not content:
            continue
        law = " ".join(str(row[law_col]).split())
        section = normalize_section(row[sec_col])
        docs.append(
            Document(
                page_content=content,
                metadata={"law": law, "section": section, "uid": section_key(law, section)},
            )
        )
    return docs


def load_statute_documents(
    dataset: str = STATUTE_DATASET, split: str = STATUTE_SPLIT
) -> list[Document]:
    from datasets import load_dataset  # heavy import, keep lazy

    ds = load_dataset(dataset, split=split)
    return rows_to_documents(ds)


def save_corpus(docs: Iterable[Document], path: str | Path) -> int:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with p.open("w", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps({"text": d.page_content, **d.metadata}, ensure_ascii=False) + "\n")
            n += 1
    return n


def load_corpus(path: str | Path) -> list[Document]:
    docs: list[Document] = []
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            text = rec.pop("text")
            docs.append(Document(page_content=text, metadata=rec))
    return docs


def doc_uuid(doc: Document) -> str:
    """Deterministic UUID per section (PGVectorStore ids are UUID columns)."""
    import uuid

    return str(uuid.uuid5(uuid.NAMESPACE_URL, doc.metadata["uid"]))
