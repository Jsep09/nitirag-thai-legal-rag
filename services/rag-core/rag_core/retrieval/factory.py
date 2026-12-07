"""Retriever factory: dense | bm25 | hybrid | hybrid_rerank."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol, get_args

from langchain_classic.retrievers import EnsembleRetriever
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_core.vectorstores import VectorStore

from rag_core.config import Settings
from rag_core.retrieval.bm25 import build_bm25
from rag_core.retrieval.rerank import NoOpReranker, Reranker

Mode = Literal["dense", "bm25", "hybrid", "hybrid_rerank"]
MODES: tuple[str, ...] = get_args(Mode)


@dataclass(frozen=True)
class Hit:
    law: str
    section: str
    text: str
    score: float


class Retriever(Protocol):
    def retrieve(self, query: str, top_k: int, config: Any = None) -> list[Hit]: ...


class _DenseRetriever(BaseRetriever):
    """Dense retriever exposing cosine similarity in metadata['score']."""

    store: Any
    k: int

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[Document]:
        pairs = self.store.similarity_search_with_score(query, k=self.k)
        # PGVectorStore default strategy is cosine *distance*; convert to similarity.
        return [
            d.model_copy(update={"metadata": {**d.metadata, "score": 1.0 - float(dist)}})
            for d, dist in pairs
        ]


class _Pipeline:
    def __init__(self, base: BaseRetriever, reranker: Reranker, *, rank_scores: bool) -> None:
        self._base = base
        self._reranker = reranker
        self._rank_scores = rank_scores

    def retrieve(self, query: str, top_k: int, config: Any = None) -> list[Hit]:
        docs: Sequence[Document] = self._base.invoke(query, config=config)
        if self._rank_scores:  # sub-retriever scores are not comparable after fusion
            docs = [
                d.model_copy(
                    update={"metadata": {k: v for k, v in d.metadata.items() if k != "score"}}
                )
                for d in docs
            ]
        docs = self._reranker.rerank(query, list(docs), top_k)
        hits = []
        for rank, d in enumerate(docs[:top_k], start=1):
            # Ensemble (RRF) output carries no native score: use a rank-derived one.
            score = (
                1.0 / rank
                if self._rank_scores and "score" not in d.metadata
                else d.metadata.get("score", 0.0)
            )
            hits.append(Hit(d.metadata["law"], d.metadata["section"], d.page_content, float(score)))
        return hits


def build_retriever(
    mode: Mode,
    *,
    settings: Settings,
    corpus: list[Document] | None = None,
    vectorstore: VectorStore | None = None,
    reranker: Reranker | None = None,
) -> Retriever:
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}; expected one of {MODES}")
    k = settings.candidate_k

    def need_corpus() -> list[Document]:
        if not corpus:
            raise RuntimeError("corpus is required for bm25/hybrid modes")
        return corpus

    def need_store() -> VectorStore:
        if vectorstore is None:
            raise RuntimeError("vectorstore is required for dense/hybrid modes")
        return vectorstore

    if mode == "dense":
        return _Pipeline(
            _DenseRetriever(store=need_store(), k=k), NoOpReranker(), rank_scores=False
        )
    if mode == "bm25":
        return _Pipeline(build_bm25(need_corpus(), k), NoOpReranker(), rank_scores=False)

    ensemble = EnsembleRetriever(
        retrievers=[_DenseRetriever(store=need_store(), k=k), build_bm25(need_corpus(), k)],
        weights=list(settings.weights),
        id_key="uid",
    )
    rr = (reranker or NoOpReranker()) if mode == "hybrid_rerank" else NoOpReranker()
    return _Pipeline(ensemble, rr, rank_scores=True)
