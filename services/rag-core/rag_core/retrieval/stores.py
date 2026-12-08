"""Dense vector store (Postgres + pgvector).

Dense only: Postgres full-text search cannot segment Thai (no whitespace between
words), so lexical matching is done by BM25 over PyThaiNLP tokens instead.
"""

from __future__ import annotations

from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_postgres import PGEngine, PGVectorStore

from rag_core.config import Settings


def _engine(settings: Settings) -> PGEngine:
    if not settings.database_url:
        raise RuntimeError("DATABASE_URL is not set")
    return PGEngine.from_connection_string(url=settings.database_url.get_secret_value())


def get_embeddings(settings: Settings) -> OpenAIEmbeddings:
    if settings.openai_api_key is None:
        raise RuntimeError("OPENAI_API_KEY is not set")
    return OpenAIEmbeddings(
        model=settings.openai_embed_model,
        api_key=settings.openai_api_key,
        dimensions=settings.embed_dim,
    )


def init_table(settings: Settings) -> None:
    """Create the vector table if missing (idempotent)."""
    _engine(settings).init_vectorstore_table(
        table_name=settings.table_name,
        vector_size=settings.embed_dim,
        overwrite_existing=False,
    )


def _connect(settings: Settings):
    import psycopg

    dsn = settings.psycopg_dsn
    if not dsn:
        raise RuntimeError("DATABASE_URL is not set")
    return psycopg.connect(dsn)


def count_rows(settings: Settings) -> int:
    """Rows in the vector table; 0 if the table does not exist yet."""
    from psycopg import sql

    with _connect(settings) as conn:
        exists = conn.execute("SELECT to_regclass(%s)", (settings.table_name,)).fetchone()
        if not exists or exists[0] is None:
            return 0
        q = sql.SQL("SELECT count(*) FROM {}").format(sql.Identifier(settings.table_name))
        row = conn.execute(q).fetchone()
        return int(row[0]) if row else 0


def load_corpus_from_db(settings: Settings) -> list[Document]:
    """Rebuild the BM25 corpus from the vector table (the durable source of truth).

    Container disks on Railway are ephemeral, so the JSONL cache is only an optimisation.
    """
    from psycopg import sql

    q = sql.SQL("SELECT content, langchain_metadata FROM {} ORDER BY langchain_id").format(
        sql.Identifier(settings.table_name)
    )
    with _connect(settings) as conn:
        rows = conn.execute(q).fetchall()
    return [Document(page_content=content, metadata=dict(meta or {})) for content, meta in rows]


def get_vectorstore(settings: Settings) -> PGVectorStore:
    return PGVectorStore.create_sync(
        engine=_engine(settings),
        table_name=settings.table_name,
        embedding_service=get_embeddings(settings),
    )
