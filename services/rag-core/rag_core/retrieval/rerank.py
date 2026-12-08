"""Rerankers. NoOp by default; cross-encoder is an optional dependency (`rerank` extra)."""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Protocol

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable

log = logging.getLogger("rag_core.rerank")


class Reranker(Protocol):
    def rerank(self, query: str, docs: list[Document], top_k: int) -> list[Document]: ...


class NoOpReranker:
    def rerank(self, query: str, docs: list[Document], top_k: int) -> list[Document]:
        return docs[:top_k]


class CrossEncoderReranker:
    """sentence-transformers CrossEncoder, imported lazily."""

    def __init__(self, model_name: str = "BAAI/bge-reranker-v2-m3") -> None:
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as e:  # pragma: no cover - depends on optional extra
            raise RuntimeError(
                "CrossEncoderReranker needs the 'rerank' extra: uv sync --extra rerank"
            ) from e
        self._model = CrossEncoder(model_name)

    def rerank(self, query: str, docs: list[Document], top_k: int) -> list[Document]:
        if not docs:
            return []
        scores = self._model.predict([(query, d.page_content) for d in docs])
        ranked = sorted(zip(scores, docs, strict=True), key=lambda x: float(x[0]), reverse=True)
        return [
            d.model_copy(update={"metadata": {**d.metadata, "score": float(s)}})
            for s, d in ranked[:top_k]
        ]


RERANK_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You rank Thai legal statute sections by relevance to a question. Sections are "
            'numbered. Return ONLY JSON of the form {{"ranking": [ids...]}} listing the ids of '
            "the sections that help answer the question, most relevant first.",
        ),
        ("human", "Question: {question}\n\nSections:\n{candidates}"),
    ]
)


def parse_ranking(text: str, n: int) -> list[int]:
    """Extract 1-based ids from an LLM reply; tolerant of fences/prose; valid unique ids only."""
    raw: Any = None
    try:
        raw = json.loads(text)
    except (ValueError, TypeError):
        m = re.search(r"\{.*\}", text or "", re.S) or re.search(r"\[.*\]", text or "", re.S)
        if m:
            try:
                raw = json.loads(m.group(0))
            except ValueError:
                raw = None
    if isinstance(raw, dict):
        raw = raw.get("ranking")
    if not isinstance(raw, list):
        return []
    ids: list[int] = []
    for x in raw:
        try:
            i = int(str(x).strip().strip("[]"))
        except ValueError:
            continue
        if 1 <= i <= n and i not in ids:
            ids.append(i)
    return ids


class LLMReranker:
    """Listwise rerank of the top_n fused candidates with a chat LLM.

    The prompt contains only the question and the numbered candidate texts. Candidates the
    LLM omits keep their fused order after the ranked ones; any error keeps the fused order.
    """

    def __init__(
        self,
        llm: Runnable[Any, Any],
        top_n: int = 20,
        max_chars: int = 600,
        max_tokens: int = 200,
    ) -> None:
        self.top_n = top_n
        self.max_chars = max_chars
        self._chain = (
            RERANK_PROMPT
            | llm.bind(
                max_tokens=max_tokens, temperature=0, response_format={"type": "json_object"}
            )
            | StrOutputParser()
        )

    def prompt_inputs(self, query: str, docs: list[Document]) -> dict[str, str]:
        cands = "\n\n".join(
            f"[{i}] {d.page_content[: self.max_chars]}" for i, d in enumerate(docs, start=1)
        )
        return {"question": query, "candidates": cands}

    def rerank(self, query: str, docs: list[Document], top_k: int) -> list[Document]:
        head, tail = docs[: self.top_n], docs[self.top_n :]
        if len(head) < 2:
            return docs[:top_k]
        try:
            text = self._chain.invoke(self.prompt_inputs(query, head))
            ranked = parse_ranking(text, len(head))
        except Exception:
            log.warning("LLM rerank failed; keeping fused order")
            return docs[:top_k]
        picked = set(ranked)
        order = [head[i - 1] for i in ranked] + [
            d for i, d in enumerate(head, 1) if i not in picked
        ]
        return (order + tail)[:top_k]


def build_reranker(
    kind: str,
    model_name: str,
    *,
    llm: Runnable[Any, Any] | None = None,
    top_n: int = 20,
    max_tokens: int = 200,
) -> Reranker:
    if kind == "llm":
        if llm is None:
            raise RuntimeError("reranker=llm needs an LLM (OPENAI_API_KEY)")
        return LLMReranker(llm, top_n=top_n, max_tokens=max_tokens)
    return CrossEncoderReranker(model_name) if kind == "cross_encoder" else NoOpReranker()
