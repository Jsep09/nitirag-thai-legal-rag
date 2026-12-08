"""Corpus loading order at startup and DATABASE_URL normalisation (no network/DB)."""

from __future__ import annotations

import pytest
from langchain_core.documents import Document

from rag_core import api
from rag_core.config import Settings
from rag_core.ingest.chunking import save_corpus
from rag_core.retrieval import stores


def _settings(tmp_path, **kw) -> Settings:
    return Settings(
        corpus_path=str(tmp_path / "corpus.jsonl"),
        database_url="postgresql://u:p@h:5432/d",
        **kw,
    )


@pytest.mark.parametrize(
    "raw",
    ["postgres://u:p@h:5432/d", "postgresql://u:p@h:5432/d", "postgresql+psycopg://u:p@h:5432/d"],
)
def test_database_url_normalised_to_psycopg(raw: str) -> None:
    s = Settings(database_url=raw)
    assert s.database_url is not None
    assert s.database_url.get_secret_value() == "postgresql+psycopg://u:p@h:5432/d"
    assert s.psycopg_dsn == "postgresql://u:p@h:5432/d"


def test_prefers_local_cache(tmp_path, monkeypatch) -> None:
    s = _settings(tmp_path)
    save_corpus([Document(page_content="ก", metadata={"law": "L", "section": "1"})], s.corpus_path)
    monkeypatch.setattr(stores, "count_rows", lambda _s: pytest.fail("should not hit DB"))
    docs = api._load_or_ingest_corpus(s)
    assert [d.page_content for d in docs] == ["ก"]


def test_falls_back_to_vector_table(tmp_path, monkeypatch) -> None:
    s = _settings(tmp_path)
    monkeypatch.setattr(stores, "count_rows", lambda _s: 2)
    monkeypatch.setattr(
        stores,
        "load_corpus_from_db",
        lambda _s: [Document(page_content=t, metadata={}) for t in ("a", "b")],
    )
    assert len(api._load_or_ingest_corpus(s)) == 2


def test_ingests_once_when_table_empty(tmp_path, monkeypatch) -> None:
    from rag_core.ingest import run

    s = _settings(tmp_path)
    monkeypatch.setattr(stores, "count_rows", lambda _s: 0)
    calls: list[Settings] = []
    monkeypatch.setattr(run, "ingest", lambda st: calls.append(st) or [Document(page_content="x")])
    assert len(api._load_or_ingest_corpus(s)) == 1
    assert calls == [s]


def test_empty_table_without_auto_ingest_raises(tmp_path, monkeypatch) -> None:
    s = _settings(tmp_path, ingest_on_start=False)
    monkeypatch.setattr(stores, "count_rows", lambda _s: 0)
    with pytest.raises(RuntimeError, match="empty"):
        api._load_or_ingest_corpus(s)
