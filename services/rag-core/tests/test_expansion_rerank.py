import json

from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.vectorstores import InMemoryVectorStore

from rag_core.config import Settings
from rag_core.retrieval import build_retriever
from rag_core.retrieval.expansion import QueryExpander, parse_paraphrases, rrf_fuse
from rag_core.retrieval.rerank import LLMReranker, parse_ranking
from tests.fakes import docs, make_llm


def test_parse_ranking_variants():
    assert parse_ranking('{"ranking": [3, 1, 2]}', 3) == [3, 1, 2]
    assert parse_ranking('```json\n{"ranking": ["2", 2, 9, 0, 1]}\n```', 3) == [2, 1]
    assert parse_ranking("[2, 1]", 2) == [2, 1]
    assert parse_ranking("not json", 3) == []
    assert parse_ranking('{"other": 1}', 3) == []


def test_llm_reranker_orders_and_keeps_omitted_in_fused_order():
    d = docs(6)
    llm = make_llm(json.dumps({"ranking": [4, 2]}))
    out = LLMReranker(llm, top_n=5).rerank("q", d, 6)
    assert [x.metadata["section"] for x in out] == ["4", "2", "1", "3", "5", "6"]


def test_llm_reranker_falls_back_on_garbage_and_errors():
    d = docs(4)
    assert LLMReranker(make_llm("garbage"), top_n=4).rerank("q", d, 3) == d[:3]

    class Boom(type(make_llm("x"))):
        def _generate(self, *a, **k):
            raise RuntimeError("down")

    assert LLMReranker(Boom(responses=["x"], calls=[]), top_n=4).rerank("q", d, 2) == d[:2]


def test_reranker_prompt_contains_only_question_and_candidates():
    d = docs(3)
    llm = make_llm('{"ranking":[1]}')
    rr = LLMReranker(llm, top_n=3, max_chars=5)
    assert set(rr.prompt_inputs("คำถาม", d)) == {"question", "candidates"}
    rr.rerank("คำถาม", d, 3)
    (call,) = llm.calls
    human = next(t for role, t in call if role == "human")
    assert human == "Question: คำถาม\n\nSections:\n" + "\n\n".join(
        f"[{i}] {x.page_content[:5]}" for i, x in enumerate(d, 1)
    )
    assert "uid" not in human and "L|" not in human  # no ids/labels from metadata


def test_expander_prompt_has_only_question_and_calls_once_with_cache():
    llm = make_llm("ก\nข\nค\nง")
    ex = QueryExpander(llm, "multi")
    assert ex.expand("คำถามเดียว") == ["ก", "ข", "ค"]
    assert ex.expand("คำถามเดียว") == ["ก", "ข", "ค"]
    assert len(llm.calls) == 1
    assert [t for role, t in llm.calls[0] if role == "human"] == ["คำถามเดียว"]


def test_parse_paraphrases_strips_numbering_and_original():
    assert parse_paraphrases("1. ก\n2) ข\n- ค\nต้นฉบับ", "ต้นฉบับ") == ["ก", "ข", "ค"]


def test_rrf_fuse_prefers_docs_in_both_lists():
    a, b, c = docs(3)
    out = rrf_fuse([[a, b], [c, b]], c=60)
    assert out[0].metadata["uid"] == b.metadata["uid"]


def _retriever(expansion, llm):
    corpus = docs(5)
    store = InMemoryVectorStore(DeterministicFakeEmbedding(size=16))
    store.add_documents(corpus)
    s = Settings(query_expansion=expansion)
    exp = QueryExpander(llm, expansion) if expansion != "none" else None
    return build_retriever("hybrid", settings=s, corpus=corpus, vectorstore=store, expander=exp)


def test_multi_and_hyde_call_llm_once_per_question_and_cache():
    for kind, reply in (("multi", "เนื้อหามาตรา 2\nมาตรา 3\nมาตรา 4"), ("hyde", "มาตรา 2 บัญญัติว่า")):
        llm = make_llm(reply)
        r = _retriever(kind, llm)
        a = r.retrieve("คำถาม", 5)
        b = r.retrieve("คำถาม", 5)
        assert len(llm.calls) == 1
        assert a and [h.section for h in a] == [h.section for h in b]
        r.retrieve("คำถามอื่น", 5)
        assert len(llm.calls) == 2
