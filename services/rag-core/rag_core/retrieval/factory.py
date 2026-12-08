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
from rag_core.retrieval.expansion import QueryExpander, rrf_fuse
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
    def __init__(
        self,
        base: BaseRetriever,
        reranker: Reranker,
        *,
        rank_scores: bool,
        expander: QueryExpander | None = None,
        dense: BaseRetriever | None = None,
        rrf_c: int = 60,
    ) -> None:
        self._base = base
        self._reranker = reranker
        self._expander = expander
        self._dense = dense  # dense-only side, used for the HyDE passage
        self._rrf_c = rrf_c
        self._rank_scores = rank_scores or expander is not None

    def _candidates(self, query: str, config: Any) -> Sequence[Document]:
        docs: Sequence[Document] = self._base.invoke(query, config=config)
        if self._expander is None:
            return docs
        extra = self._expander.expand(query, config)
        if self._expander.kind == "multi":
            lists = [docs] + [self._base.invoke(q, config=config) for q in extra]
        else:  # hyde: the passage is embedded for the dense side only
            target = self._dense if self._dense is not None else self._base
            lists = [docs] + [target.invoke(q, config=config) for q in extra]
        return rrf_fuse(lists, c=self._rrf_c)

    def retrieve(self, query: str, top_k: int, config: Any = None) -> list[Hit]:
        docs = self._candidates(query, config)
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
    expander: QueryExpander | None = None,
    bm25_cache: dict[str, Any] | None = None,
) -> Retriever:
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}; expected one of {MODES}")
    k = settings.candidate_k
    if settings.query_expansion != "none" and expander is None:
        raise RuntimeError("query_expansion needs a QueryExpander")
    if expander is not None and settings.query_expansion == "none":
        expander = None

    def bm25() -> Any:
        # Tokenising the whole corpus is the slow part: share it across k / weights variants.
        cache = bm25_cache if bm25_cache is not None else {}
        tok = settings.bm25_tokenizer
        if tok not in cache:
            cache[tok] = build_bm25(need_corpus(), k, tok)
        return cache[tok].model_copy(update={"k": k})

    def need_corpus() -> list[Document]:
        if not corpus:
            raise RuntimeError("corpus is required for bm25/hybrid modes")
        return corpus

    def need_store() -> VectorStore:
        if vectorstore is None:
            raise RuntimeError("vectorstore is required for dense/hybrid modes")
        return vectorstore

    if mode == "dense":
        dense = _DenseRetriever(store=need_store(), k=k)
        return _Pipeline(
            dense,
            NoOpReranker(),
            rank_scores=False,
            expander=expander,
            dense=dense,
            rrf_c=settings.rrf_c,
        )
    if mode == "bm25":
        return _Pipeline(
            bm25(), NoOpReranker(), rank_scores=False, expander=expander, rrf_c=settings.rrf_c
        )

    dense = _DenseRetriever(store=need_store(), k=k)
    ensemble = EnsembleRetriever(
        retrievers=[dense, bm25()],
        weights=list(settings.weights),
        c=settings.rrf_c,
        id_key="uid",
    )
    rr = (reranker or NoOpReranker()) if mode == "hybrid_rerank" else NoOpReranker()
    return _Pipeline(
        ensemble, rr, rank_scores=True, expander=expander, dense=dense, rrf_c=settings.rrf_c
    )
