from langchain_core.documents import Document

from rag_core.retrieval.bm25 import build_bm25
from rag_core.retrieval.tokenize import thai_tokenize


def test_thai_tokenize_segments_and_drops_whitespace():
    toks = thai_tokenize("ห้างหุ้นส่วน  จดทะเบียน\n")
    assert len(toks) >= 2
    assert all(t.strip() for t in toks)
    assert "".join(toks) == "ห้างหุ้นส่วนจดทะเบียน"


def test_bm25_ranks_matching_doc_first_with_score():
    docs = [
        Document(page_content="การจดทะเบียนห้างหุ้นส่วน", metadata={"law": "L", "section": "1"}),
        Document(page_content="โทษฐานลักทรัพย์", metadata={"law": "L", "section": "2"}),
        Document(page_content="สัญญาซื้อขาย", metadata={"law": "L", "section": "3"}),
    ]
    r = build_bm25(docs, k=3)
    out = r.invoke("ลักทรัพย์")
    assert out[0].metadata["section"] == "2"
    assert out[0].metadata["score"] > out[1].metadata["score"]
