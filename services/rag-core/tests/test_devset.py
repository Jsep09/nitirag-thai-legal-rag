import pytest

from eval.devset import (
    DEV_DATASET,
    GoldMapper,
    LeakageIndex,
    assert_dev_only,
    build_devset,
    normalize_law,
    parse_positives,
)
from rag_core.ingest.chunking import SchemaError

CORPUS = ["ประมวลกฎหมายแพ่งและพาณิชย์|420", "พระราชบัญญัติบริษัทมหาชนจำกัด พ.ศ.2535|10", "ก|1"]


def row(q, *pos):
    return {
        "question": q,
        "positive_contexts": [
            {"context": "x", "metadata": {"law_code": "c", "law_title": law, "section": sec}}
            for law, sec in pos
        ],
    }


def test_parse_positives_skips_incomplete_and_accepts_json_strings():
    raw = [
        {"context": "x", "metadata": {"law_title": "ก", "section": "1"}},
        {"context": "x", "metadata": {"law_title": "ก"}},
        {"context": "x", "metadata": '{"law_title": "ข", "section": "2"}'},
    ]
    assert parse_positives(raw) == [("ก", "1"), ("ข", "2")]


def test_gold_mapping_exact_and_normalized_fallback():
    m = GoldMapper(CORPUS)
    assert m.map("ประมวลกฎหมายแพ่งและพาณิชย์", "มาตรา 420") == CORPUS[0]
    # spacing and 'พ.ศ.' variants differ from the corpus name
    assert m.map("พระราชบัญญัติบริษัทมหาชนจำกัด  พ.ศ. ๒๕๓๕", "10") == CORPUS[1]
    assert m.map("ไม่มี", "5") is None
    assert m.counts["exact"] == 1 and m.counts["normalized"] == 1 and m.counts["unmatched"] == 1
    assert m.match_rate() == pytest.approx(2 / 3, abs=1e-3)
    assert normalize_law("พ.ศ. 2535") == normalize_law("พศ.2535")


def test_build_devset_drops_missing_gold_samples_and_reports():
    rows = [row(f"คำถามที่ {i}", ("ประมวลกฎหมายแพ่งและพาณิชย์", "420")) for i in range(10)]
    rows.append(row("ไม่มีในคลัง", ("กฎหมายอื่น", "9")))
    ex, _st = build_devset(rows, CORPUS, size=5, seed=13)
    assert len(ex) == 5 and all(e.gold == {CORPUS[0]} for e in ex)
    ex2, _ = build_devset(rows, CORPUS, size=5, seed=13)
    assert [e.question for e in ex] == [e.question for e in ex2]  # seeded
    ex_all, st_all = build_devset(rows, CORPUS, size=None)
    assert len(ex_all) == 10
    assert st_all["dropped_gold_not_in_corpus"] == 1
    assert st_all["gold_match"]["unmatched"] == 1 and st_all["rows_total"] == 11
    assert st_all["dataset"] == DEV_DATASET and st_all["split"] == "train"


def test_schema_error_lists_columns():
    with pytest.raises(SchemaError, match=r"Available columns: .*foo"):
        build_devset([{"foo": 1}], CORPUS)


def test_leakage_exact_and_near_duplicates_removed():
    ref = ["นาย ก. ทำสัญญา ๑๐๐ บาท เมื่อไหร่ต้องจดทะเบียน?", "ข้อเท็จจริงอีกเรื่องหนึ่งเกี่ยวกับห้างหุ้นส่วนจำกัด"]
    idx = LeakageIndex(ref)
    rows = [
        row("นาย ก ทำสัญญา 100 บาท เมื่อไหร่ต้องจดทะเบียน", ("ก", "1")),  # exact after normalizing
        row("ข้อเท็จจริงอีกเรื่องหนึ่งเกี่ยวกับห้างหุ้นส่วนจำกัดครับ", ("ก", "1")),  # near
        row("คำถามเรื่องการค้ำประกันที่ไม่ซ้ำกับใคร", ("ก", "1")),
    ]
    ex, st = build_devset(rows, CORPUS, size=None, leakage=idx)
    assert [e.question for e in ex] == ["คำถามเรื่องการค้ำประกันที่ไม่ซ้ำกับใคร"]
    assert st["dropped_leak_exact"] == 1 and st["dropped_leak_near"] == 1


def test_experiments_refuse_nitibench_and_test_split():
    with pytest.raises(AssertionError):
        assert_dev_only("VISAI-AI/nitibench", "train")
    with pytest.raises(AssertionError):
        assert_dev_only(DEV_DATASET, "test")
    assert_dev_only(DEV_DATASET, "train")
