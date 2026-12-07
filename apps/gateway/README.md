# NitiRAG gateway

Public Express 5 / TypeScript API in front of the internal `rag-core` service. See `docs/api-contract.md`.

## Endpoints
- `GET /health` -> `{"status":"ok","ragCore":"ok"|"down"}` (always 200)
- `POST /api/chat` `{question}` -> rag-core `/answer` JSON (snake_case preserved)
- `POST /api/chat/stream` `{question}` -> SSE proxied from rag-core `/answer/stream`, events forwarded unchanged (status, citations_candidates, token, result, error); a single `error` event if upstream fails to start
- Errors: `{error, requestId}` (400 / 429 / 502)

## Configuration
See `.env.example`. `RAG_CORE_URL` is required; `CORS_ORIGIN` is a comma-separated origin list.

## Run
    npm install
    cp .env.example .env   # export the vars (the app reads process.env)
    RAG_CORE_URL=http://localhost:8000 npm run dev

## Test / check
    npm test
    npm run typecheck
    npm run lint
    npm run build && npm start

## Deploy on Railway
1. Create a service from this folder (root directory `apps/gateway`); Railway uses the `Dockerfile`.
2. Set variables: `RAG_CORE_URL`, `CORS_ORIGIN` (the web origin), optionally `RATE_LIMIT_PER_MIN`, `REQUEST_TIMEOUT_MS`. Railway injects `PORT`.
3. `RAG_CORE_URL` should use Railway private networking, e.g. `http://rag-core.railway.internal:8000`, so rag-core is never exposed publicly.
4. Set the healthcheck path to `/health`.

## TODO
- `TODO(prisma)`: persist chat history.
