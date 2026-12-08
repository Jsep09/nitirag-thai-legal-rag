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


def test_clean_tokenize_variant():
    from rag_core.retrieval.tokenize import clean_tokenize, get_tokenizer

    assert get_tokenizer("newmm_clean") is clean_tokenize
    toks = clean_tokenize("ตาม มาตรา ๔๒๐ (ABC) , -- ฟ้อง!")
    assert "มาตรา420" in toks  # Thai digits normalised, kept as one token
    assert "abc" in toks  # Latin lowercased
    assert not any(t.strip() == "" or all(not c.isalnum() for c in t) for t in toks)
    assert clean_tokenize("มาตรา 420") == clean_tokenize("มาตรา๔๒๐") == ["มาตรา420"]
    assert clean_tokenize("มาตรา 1/1")[0] == "มาตรา1/1"
