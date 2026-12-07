import pytest

from rag_core.ingest.chunking import (
    SchemaError,
    load_corpus,
    normalize_section,
    rows_to_documents,
    save_corpus,
)

ROWS = [
    {
        "law_name": "ประมวลกฎหมายแพ่งและพาณิชย์",
        "section_num": "๑๐๗๗",
        "section_content": "  ข้อความ A ",
    },
    {"law_name": "ประมวลกฎหมายอาญา", "section_num": "288", "section_content": "ข้อความ B"},
    {"law_name": "ประมวลกฎหมายอาญา", "section_num": "289", "section_content": "  "},
]


def test_one_document_per_section_and_empty_skipped():
    docs = rows_to_documents(ROWS)
    assert len(docs) == 2
    assert docs[0].page_content == "ข้อความ A"
    assert docs[0].metadata["law"] == "ประมวลกฎหมายแพ่งและพาณิชย์"
    assert docs[0].metadata["section"] == "1077"  # Thai digits normalised


def test_alternate_field_names():
    docs = rows_to_documents([{"title": "L", "section_num": 5, "content": "x"}])
    assert docs[0].metadata == {"law": "L", "section": "5", "uid": "L|5"}


def test_missing_columns_lists_available():
    with pytest.raises(SchemaError, match=r"Available columns: .*foo"):
        rows_to_documents([{"foo": 1, "section_num": 1}])


def test_normalize_section():
    assert normalize_section(" มาตรา ๑๒ ") == "12"
    assert normalize_section("1 /2") == "1/2"


def test_corpus_roundtrip(tmp_path):
    docs = rows_to_documents(ROWS)
    p = tmp_path / "sub" / "c.jsonl"
    assert save_corpus(docs, p) == 2
    back = load_corpus(p)
    assert [d.page_content for d in back] == [d.page_content for d in docs]
    assert back[1].metadata == docs[1].metadata
