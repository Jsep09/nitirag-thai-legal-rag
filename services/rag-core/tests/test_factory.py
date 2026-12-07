import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.vectorstores import InMemoryVectorStore

from rag_core.config import Settings
from rag_core.retrieval import build_retriever
from rag_core.retrieval.rerank import NoOpReranker

DOCS = [
    Document(page_content=t, metadata={"law": "L", "section": str(i), "uid": f"L|{i}"})
    for i, t in enumerate(["การจดทะเบียนห้างหุ้นส่วน", "โทษฐานลักทรัพย์", "สัญญาซื้อขาย"], 1)
]


@pytest.fixture
def store():
    s = InMemoryVectorStore(DeterministicFakeEmbedding(size=16))
    s.add_documents(DOCS)
    return s


@pytest.mark.parametrize("mode", ["dense", "bm25", "hybrid", "hybrid_rerank"])
def test_modes(mode, store):
    r = build_retriever(
        mode, settings=Settings(), corpus=DOCS, vectorstore=store, reranker=NoOpReranker()
    )
    hits = r.retrieve("ลักทรัพย์", 2)
    assert 1 <= len(hits) <= 2
    if mode in ("bm25", "hybrid", "hybrid_rerank"):
        assert "2" in [h.section for h in hits]


def test_unknown_mode():
    with pytest.raises(ValueError):
        build_retriever("x", settings=Settings())  # type: ignore[arg-type]
