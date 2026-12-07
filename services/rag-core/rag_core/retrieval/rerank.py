"""Rerankers. NoOp by default; cross-encoder is an optional dependency (`rerank` extra)."""

from __future__ import annotations

from typing import Protocol

from langchain_core.documents import Document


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


def build_reranker(kind: str, model_name: str) -> Reranker:
    return CrossEncoderReranker(model_name) if kind == "cross_encoder" else NoOpReranker()
