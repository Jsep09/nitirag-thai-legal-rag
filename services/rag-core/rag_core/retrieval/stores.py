"""Dense vector store (Postgres + pgvector).

Dense only: Postgres full-text search cannot segment Thai (no whitespace between
words), so lexical matching is done by BM25 over PyThaiNLP tokens instead.
"""

from __future__ import annotations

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


def get_vectorstore(settings: Settings) -> PGVectorStore:
    return PGVectorStore.create_sync(
        engine=_engine(settings),
        table_name=settings.table_name,
        embedding_service=get_embeddings(settings),
    )
