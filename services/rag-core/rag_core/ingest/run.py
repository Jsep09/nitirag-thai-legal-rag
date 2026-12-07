"""Ingest CLI: load statutes -> embed -> upsert into PGVectorStore + JSONL cache.

uv run python -m rag_core.ingest.run [--limit N] [--batch-size 100] [--no-embed]
"""

from __future__ import annotations

import argparse
import logging

from rag_core.config import get_settings
from rag_core.ingest.chunking import doc_uuid, load_statute_documents, save_corpus

log = logging.getLogger("rag_core.ingest")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=None, help="only ingest first N sections")
    parser.add_argument("--batch-size", type=int, default=100)
    parser.add_argument("--no-embed", action="store_true", help="write the JSONL cache only")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    settings = get_settings()

    docs = load_statute_documents()
    if args.limit:
        docs = docs[: args.limit]
    n = save_corpus(docs, settings.corpus_path)
    log.info("wrote %d sections to %s", n, settings.corpus_path)
    if args.no_embed:
        return 0

    if not settings.backend_configured:
        log.error("OPENAI_API_KEY and DATABASE_URL are required to embed and upsert")
        return 2

    from rag_core.retrieval.stores import get_vectorstore, init_table

    init_table(settings)
    store = get_vectorstore(settings)
    for i in range(0, len(docs), args.batch_size):
        batch = docs[i : i + args.batch_size]
        # Deterministic ids make re-ingestion idempotent (upsert).
        store.add_documents(batch, ids=[doc_uuid(d) for d in batch])
        log.info("upserted %d/%d", min(i + args.batch_size, len(docs)), len(docs))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
