"""LLM query expansion (multi-paraphrase / HyDE) and reciprocal-rank fusion.

The prompts receive ONLY the user question: no answers, labels or dataset fields.
"""

from __future__ import annotations

import logging
import re
import threading
from collections.abc import Sequence
from typing import Any

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable

log = logging.getLogger("rag_core.expansion")

N_PARAPHRASES = 3

MULTI_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "คุณเป็นผู้เชี่ยวชาญกฎหมายไทย เขียนคำถามต่อไปนี้ใหม่เป็นภาษาไทย 3 แบบ "
            "โดยใช้ศัพท์กฎหมายที่ตรงกับถ้อยคำในบทบัญญัติ (เช่น ชื่อกฎหมาย นิติกรรม สิทธิ หน้าที่ "
            "โทษ) แต่ละแบบอยู่คนละบรรทัด ไม่ต้องใส่หมายเลขหรือคำอธิบายอื่น",
        ),
        ("human", "{question}"),
    ]
)

HYDE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "คุณเป็นผู้เชี่ยวชาญกฎหมายไทย เขียนข้อความสั้น ๆ (ไม่เกิน 3 ประโยค) ในรูปแบบบทบัญญัติ "
            'ที่น่าจะตอบคำถามต่อไปนี้ เช่น "มาตรา … บัญญัติว่า …" ใช้ถ้อยคำแบบกฎหมาย '
            "ตอบเฉพาะข้อความบทบัญญัติ",
        ),
        ("human", "{question}"),
    ]
)

_BULLET = re.compile(r"^\s*(?:[-*•]+|\(?\d+[.)]|\d+\s)\s*")


def parse_paraphrases(text: str, original: str = "", limit: int = N_PARAPHRASES) -> list[str]:
    out: list[str] = []
    for line in text.splitlines():
        line = _BULLET.sub("", line).strip().strip("\"'")
        if line and line != original.strip() and line not in out:
            out.append(line)
    return out[:limit]


class QueryExpander:
    """kind='multi' -> paraphrases; kind='hyde' -> [hypothetical statute passage].

    One LLM call per distinct question, cached for the lifetime of the process.
    Any error yields [] (retrieval then proceeds with the original query only).
    """

    def __init__(self, llm: Runnable[Any, Any], kind: str, max_tokens: int = 300) -> None:
        if kind not in ("multi", "hyde"):
            raise ValueError(f"unknown expansion kind {kind!r}")
        self.kind = kind
        prompt = MULTI_PROMPT if kind == "multi" else HYDE_PROMPT
        self._chain = prompt | llm.bind(max_tokens=max_tokens, temperature=0) | StrOutputParser()
        self._cache: dict[str, list[str]] = {}
        self._lock = threading.Lock()

    def expand(self, question: str, config: Any = None) -> list[str]:
        with self._lock:
            if question in self._cache:
                return self._cache[question]
        try:
            text = self._chain.invoke({"question": question}, config=config)
        except Exception:
            log.warning("query expansion (%s) failed; using original query", self.kind)
            return []
        result = parse_paraphrases(text, question) if self.kind == "multi" else [text.strip()]
        result = [r for r in result if r]
        with self._lock:
            self._cache[question] = result
        return result


def rrf_fuse(
    lists: Sequence[Sequence[Document]], *, c: int = 60, id_key: str = "uid"
) -> list[Document]:
    """Reciprocal rank fusion (unweighted) across ranked lists, de-duplicated on id_key."""
    scores: dict[str, float] = {}
    first: dict[str, Document] = {}
    for docs in lists:
        for rank, d in enumerate(docs, start=1):
            key = d.metadata[id_key]
            scores[key] = scores.get(key, 0.0) + 1.0 / (c + rank)
            first.setdefault(key, d)
    order = sorted(scores, key=lambda k: -scores[k])  # stable: ties keep first-seen order
    return [first[k] for k in order]
