"""Ingest CLI: load statutes -> embed -> upsert into PGVectorStore + JSONL cache.

uv run python -m rag_core.ingest.run [--limit N] [--batch-size 100] [--no-embed]

The same `ingest()` function runs automatically at service startup when the vector
table is empty and INGEST_ON_START is true (see rag_core.api.build_runtime).
"""

from __future__ import annotations

import argparse
import logging

from langchain_core.documents import Document

from rag_core.config import Settings, get_settings
from rag_core.ingest.chunking import doc_uuid, load_statute_documents, save_corpus

log = logging.getLogger("rag_core.ingest")


def ingest(
    settings: Settings, *, limit: int | None = None, batch_size: int = 100
) -> list[Document]:
    """Download the statute corpus, embed it and upsert it. Idempotent (deterministic ids)."""
    from rag_core.retrieval.stores import get_vectorstore, init_table

    if not settings.backend_configured:
        raise RuntimeError("OPENAI_API_KEY and DATABASE_URL are required to embed and upsert")

    docs = load_statute_documents()
    if limit:
        docs = docs[:limit]
    init_table(settings)
    store = get_vectorstore(settings)
    for i in range(0, len(docs), batch_size):
        batch = docs[i : i + batch_size]
        store.add_documents(batch, ids=[doc_uuid(d) for d in batch])
        log.info("upserted %d/%d", min(i + batch_size, len(docs)), len(docs))
    save_corpus(docs, settings.corpus_path)
    return docs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=None, help="only ingest first N sections")
    parser.add_argument("--batch-size", type=int, default=100)
    parser.add_argument("--no-embed", action="store_true", help="write the JSONL cache only")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    settings = get_settings()

    if args.no_embed:
        docs = load_statute_documents()
        if args.limit:
            docs = docs[: args.limit]
        n = save_corpus(docs, settings.corpus_path)
        log.info("wrote %d sections to %s", n, settings.corpus_path)
        return 0

    try:
        docs = ingest(settings, limit=args.limit, batch_size=args.batch_size)
    except RuntimeError as e:
        log.error("%s", e)
        return 2
    log.info("ingested %d sections", len(docs))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
