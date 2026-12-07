from rag_core.generation.citations import extract_section, guard_citations
from rag_core.retrieval import Hit

H = [
    Hit("กฎหมาย ก", "1077", "t1", 0.9),
    Hit("กฎหมาย ข", "1077", "t2", 0.8),
    Hit("กฎหมาย ก", "12/1", "t3", 0.7),
]


def test_extract_section_variants():
    assert extract_section("มาตรา ๑๐๗๗") == "1077"
    assert extract_section("ป.พ.พ. มาตรา 12/1") == "12/1"
    assert extract_section("none") is None


def test_keeps_retrieved_drops_others():
    r = guard_citations(["มาตรา 12/1", "999", "garbage"], H)
    assert [h.section for h in r.kept] == ["12/1"]
    assert r.dropped == ["999", "garbage"]


def test_ambiguous_section_keeps_all_laws_unless_law_named():
    assert len(guard_citations(["1077"], H).kept) == 2
    only = guard_citations(["กฎหมาย ข มาตรา 1077"], H).kept
    assert [h.law for h in only] == ["กฎหมาย ข"]


def test_dedupes():
    assert len(guard_citations(["12/1", "มาตรา 12/1"], H).kept) == 1
