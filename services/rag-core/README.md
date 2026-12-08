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

## Multi-turn chat
Stateless: clients send `history` (<=10 turns, <=2000 chars each, <=8000 total; else 422); only the last 6 are used.
With history, `generation/condense.py` rewrites the follow-up into a standalone Thai question (temperature 0,
`CONDENSE_MAX_TOKENS`=200; history goes in as Human/AI messages, falls back to the original question on error),
retrieval runs on it, and generation sees the history as messages. Empty history: no extra LLM call. `/answer` returns
`standalone_question`; `/answer/stream` emits `status {"stage":"condensing"}` (history only), then
`status {"stage":"retrieving","standalone_question":...}`. The condense call shares the request's single LLM slot.

## Run
```bash
uv sync                       # add --extra rerank / --group observability / --group eval as needed
cp .env.example .env          # fill in OPENAI_API_KEY, INTERNAL_API_TOKEN and DATABASE_URL
uv run python -m rag_core.ingest.run            # load -> embed -> upsert + data/corpus.jsonl
uv run python -m rag_core.ingest.run --no-embed # corpus cache only
uv run uvicorn rag_core.api:app --port 8000
```
Postgres needs the `vector` extension (`CREATE EXTENSION IF NOT EXISTS vector;`).

## Security
- **Service auth**: every endpoint except `GET /health` requires header `X-Internal-Token` equal to
  `INTERNAL_API_TOKEN` (constant-time compare). Missing/wrong -> `401 {"detail":"unauthorized"}`; token not
  configured -> `503` (fail closed). Only the gateway holds the token; the browser never sees it or rag-core.
  Generate: `python -c "import secrets;print(secrets.token_urlsafe(48))"` (min 32 chars).
- **Secrets**: `OPENAI_API_KEY`, `INTERNAL_API_TOKEN`, `DATABASE_URL`, `LANGFUSE_SECRET_KEY` are `SecretStr`
  (never in repr/logs); the key is only unwrapped where the OpenAI client is built and is never in a prompt.
  Logs pass through a scrubber (sk- keys, Authorization/X-Internal-Token, configured secrets).
- **Errors**: unhandled errors return `{"detail":"internal error"}`; SSE `error` events carry a generic message.
- **Docs**: `/docs`, `/redoc`, `/openapi.json` are off unless `ENV=development`.
- **Cost guard**: `OPENAI_MAX_TOKENS` (800), `OPENAI_TIMEOUT_S` (30), 2 retries, `MAX_QUESTION_CHARS` (1000),
  context capped at `MAX_CONTEXT_CHARS` (12000), at most `MAX_CONCURRENT_LLM_CALLS` (4) concurrent LLM calls
  per process, else `429`. Also set a hard monthly budget on the OpenAI project; rotate the key if exposed.
- Docker image excludes `.env*`, `data/`, tests; runs as non-root.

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
