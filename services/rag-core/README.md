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

## Experiments
Goal: raise retrieval accuracy without tuning on the NitiBench test set.

- **Dev set**: `airesearch/WangchanX-Legal-ThaiCCL-RAG`, **train split only** (its `test` split likely overlaps
  NitiBench-CCL, so it is never loaded). Gold = `section_key(law_title, section)` from `positive_contexts`.
  Rows are sampled with a seed (default 1000 / seed 13); rows whose gold is not in the corpus are dropped and counted
  (law titles are matched exactly, then on a normalised title: spaces, Thai digits, `พ.ศ.` variants). Questions that
  duplicate a NitiBench-CCL question (normalised exact match or char 3-gram Jaccard >= 0.8) are removed; only the
  NitiBench question *texts* are read for that check. `run_experiments` refuses to run on NitiBench.
- **Knobs** (all off by default; production behaviour is unchanged): `hybrid_weights`, `candidate_k`, `rrf_c`,
  `bm25_tokenizer` (`newmm|newmm_clean`), `query_expansion` (`none|multi|hyde`, gpt-4o-mini, cached per question),
  `reranker` (`noop|cross_encoder|llm`; `rerank_top_n`=20), and `answer_top_k` (sections given to the answer LLM,
  default `top_k`; with 8 sections consider raising `max_context_chars`). Each is a `Settings` field (env var) and a
  per-call override via `Runtime.retriever(mode, overrides)`.
- **Run on the dev set** (prints the estimated USD cost first, one `EVAL_EXPERIMENT_RESULT {json}` per config, then a
  ranking table by recall@5 then MRR and an `EVAL_EXPERIMENT_SUMMARY` line):
  ```bash
  uv run python -m eval.run_experiments --dev-size 1000 --workers 8
  uv run python -m eval.run_experiments --configs '[{"hybrid_weights":[0.4,0.6],"candidate_k":40}]'
  ```
  Every config is logged, including worse ones, and appended to `eval/reports/experiment-log.jsonl` with the git
  commit (`RAILWAY_GIT_COMMIT_SHA`), config, dataset/split/n and all metrics.
- **Promote a winner**: pick the best dev config, run it once on NitiBench with the same code path
  (`uv run python -m eval.run_suite --e2e 100 --config '<json>'`; the full run asserts the CCL split has 3729 rows),
  and only if it also beats the baseline there set the matching env vars (e.g. `HYBRID_WEIGHTS`, `CANDIDATE_K`,
  `QUERY_EXPANSION`, `RERANKER=llm`, `ANSWER_TOP_K`). Never iterate on NitiBench results.

## Dev
```bash
uv run ruff check . && uv run ruff format --check . && uv run pytest -q   # no network or keys needed
docker build -t rag-core .
```
