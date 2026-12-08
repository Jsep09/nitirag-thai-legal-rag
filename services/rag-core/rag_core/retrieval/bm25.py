"""BM25 retriever over the local JSONL corpus (Thai-segmented)."""

from __future__ import annotations

from typing import Any

from langchain_community.retrievers import BM25Retriever
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document

from rag_core.retrieval.tokenize import get_tokenizer


class ScoredBM25Retriever(BM25Retriever):
    """BM25Retriever that also exposes the raw BM25 score in metadata['score']."""

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[Document]:
        scores = self.vectorizer.get_scores(self.preprocess_func(query))
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[: self.k]
        return [
            self.docs[i].model_copy(
                update={"metadata": {**self.docs[i].metadata, "score": float(scores[i])}}
            )
            for i in order
        ]


def build_bm25(docs: list[Document], k: int, tokenizer: str = "newmm") -> BM25Retriever:
    kwargs: dict[str, Any] = {"preprocess_func": get_tokenizer(tokenizer), "k": k}
    return ScoredBM25Retriever.from_documents(docs, **kwargs)
