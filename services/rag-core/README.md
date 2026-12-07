# rag-core

Thai legal RAG service (FastAPI + LangChain v1 + pgvector), evaluated on
[NitiBench](https://huggingface.co/datasets/VISAI-AI/nitibench) (EMNLP 2025).
API shapes: `docs/api-contract.md` (`/health`, `/retrieve`, `/answer`, `/answer/stream`).

## Design
- One chunk per legal section (`law`, `section` metadata).
- Dense: OpenAI embeddings in Postgres/pgvector (`PGVectorStore`). Dense only: Postgres FTS cannot segment Thai.
- BM25: `rank_bm25` over PyThaiNLP `newmm` tokens, built at startup from the JSONL corpus cache.
- Hybrid: `EnsembleRetriever` (weighted RRF). Optional cross-encoder rerank (`--extra rerank`, `RERANKER=cross_encoder`).
- Generation: JSON-mode chat model, streamed via `astream()`; citation guard drops sections not in the retrieved set.
- Without DB/keys the service starts; `/health` reports `retriever_ready: false` and other endpoints return 503.

## Run
```bash
uv sync                       # add --extra rerank / --group observability / --group eval as needed
cp .env.example .env          # fill in OPENAI_API_KEY and DATABASE_URL
uv run python -m rag_core.ingest.run            # load -> embed -> upsert + data/corpus.jsonl
uv run python -m rag_core.ingest.run --no-embed # corpus cache only
uv run uvicorn rag_core.api:app --port 8000
```
Postgres needs the `vector` extension (`CREATE EXTENSION IF NOT EXISTS vector;`).

## Evaluate
```bash
uv run python -m eval.run_retrieval_eval --mode hybrid --limit 100   # writes eval/reports/<ts>-<mode>.{json,md}
uv run python -m eval.check_thresholds eval/reports/<report>.json    # non-zero exit if below thresholds
```
`eval/thresholds.json` is a placeholder (`{"recall@5": 0.0}`); set real values after the first baseline run.
Gold sections are matched on `law|section`; use `--ignore-law` to match section number only (law names may differ
between datasets). The NitiBench field names are detected defensively; a clear error lists available columns.
`eval/run_e2e_eval.py` is a stub (Ragas faithfulness, `--group eval`).

## Dev
```bash
uv run ruff check . && uv run ruff format --check . && uv run pytest -q   # no network or keys needed
docker build -t rag-core .
```
