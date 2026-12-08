# NitiRAG gateway

Public Express 5 / TypeScript API in front of the internal `rag-core` service. See `docs/api-contract.md`.

## Endpoints
- `GET /health` -> `{"status":"ok","ragCore":"ok"|"down"}` (always 200)
- `POST /api/chat` `{question, history?}` -> rag-core `/answer` JSON (snake_case preserved)
- `POST /api/chat/stream` `{question, history?}` -> SSE proxied from rag-core `/answer/stream`, events forwarded unchanged (status, citations_candidates, token, result, error); a single `error` event if upstream fails to start
- Errors: `{error, requestId}` (400 / 429 / 502)

## Configuration
See `.env.example`. `RAG_CORE_URL` and `INTERNAL_API_TOKEN` (>= 32 chars) are required; `CORS_ORIGIN` is a comma-separated origin list.

## Run
    npm install
    cp .env.example .env   # export the vars (the app reads process.env)
    RAG_CORE_URL=http://localhost:8000 npm run dev

## Test / check
    npm test
    npm run typecheck
    npm run lint
    npm run build && npm start

## Security
- **The OpenAI key lives only in rag-core.** The gateway never sees it and refuses to start (exit 1) if any `OPENAI_*` environment variable is present, to catch keys pasted into the wrong service.
- Every call to rag-core carries `X-Internal-Token` (`INTERNAL_API_TOKEN`); rag-core rejects calls without it. The token is redacted from logs (`x-internal-token`, `authorization`, `cookie`).
- Upstream error bodies are never returned to clients; failures map to generic messages (`Upstream service failed`).
- Cost controls: per-IP rate limit (`RATE_LIMIT_PER_MIN`), per-IP daily cap (`DAILY_LIMIT_PER_IP`, default 50), global daily cap (`GLOBAL_DAILY_LIMIT`, default 1000), max concurrent streams per IP (`MAX_CONCURRENT_STREAMS_PER_IP`, default 2), 64kb body limit, 1000-char questions, optional `history` (max 10 turns of `{role: "user"|"assistant", content: 1..2000 chars}`, 8000 chars total; violations return 400; forwarded unchanged to rag-core, default `[]`; stateless, nothing stored; counts as one request toward daily caps). Exceeding a cap returns `429 {error, requestId}`. Daily caps reset at 00:00 UTC.
- These limits are in memory: they reset on redeploy/restart and are not shared across instances. TODO: Redis-backed store before scaling to multiple instances.
- Helmet defaults, `x-powered-by` disabled, `trust proxy` = 1. CORS is a strict `CORS_ORIGIN` allowlist: requests with an unknown `Origin` get 403, and an empty allowlist rejects all browser origins (never `*`).
- Secret scanning: gitleaks in CI and an optional pre-commit hook (see repo root).

## Deploy on Railway
1. Create a service from this folder (root directory `apps/gateway`); Railway uses the `Dockerfile`.
2. Set variables: `RAG_CORE_URL`, `CORS_ORIGIN` (the web origin), `INTERNAL_API_TOKEN` (same value as on rag-core), optionally `RATE_LIMIT_PER_MIN`, `DAILY_LIMIT_PER_IP`, `GLOBAL_DAILY_LIMIT`, `MAX_CONCURRENT_STREAMS_PER_IP`, `REQUEST_TIMEOUT_MS`. Railway injects `PORT`.
3. `RAG_CORE_URL` should use Railway private networking, e.g. `http://rag-core.railway.internal:8000`, so rag-core is never exposed publicly.
4. Set the healthcheck path to `/health`.

## TODO
- `TODO(prisma)`: persist chat history.
