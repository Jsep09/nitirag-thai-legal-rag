# API contract (shared by all services)

Single source of truth for request/response shapes. Any change here must be reflected in web, gateway and rag-core.

## rag-core (FastAPI, internal only — reached by gateway over Railway private network)

Base URL: `RAG_CORE_URL` (e.g. `http://rag-core.railway.internal:8000`)

**Auth:** every endpoint except `GET /health` requires header `X-Internal-Token: <INTERNAL_API_TOKEN>` (gateway-only secret, min 32 chars). Missing/wrong → `401 {"detail":"unauthorized"}`; token not configured on rag-core → `503` (fail closed). Other errors: `429 {"detail":"too many concurrent requests"}` when LLM concurrency is saturated; unhandled → `500 {"detail":"internal error"}`. SSE `error` messages are generic. `/docs`, `/redoc`, `/openapi.json` are disabled in production.

### `GET /health` (public, no auth)
`200 {"status": "ok", "version": "0.1.0", "retriever_ready": bool}`

### `POST /retrieve`
Request: `{"question": str (1..1000), "mode": "dense" | "bm25" | "hybrid" | "hybrid_rerank" = "hybrid_rerank", "top_k": int (1..50) = 5}`
Response:
```json
{
  "results": [
    {"law": "ประมวลกฎหมายแพ่งและพาณิชย์", "section": "1077", "text": "...", "score": 0.83, "rank": 1}
  ],
  "latency_ms": 123
}
```

### `POST /answer`
Request: `{"question": str (1..1000), "mode": same as above}`
Response:
```json
{
  "answer": "...",
  "is_answerable": true,
  "citations": [
    {"law": "...", "section": "1077", "text": "..."}
  ],
  "dropped_citations": ["..."],
  "latency_ms": 1234,
  "model": "gpt-4o-mini"
}
```
`dropped_citations` = sections the LLM cited that were not in the retrieved set (removed by the citation guard).

### `POST /answer/stream` (token streaming — primary path for the chat UI)
Request: same as `/answer`. Response: `text/event-stream`, events in order:
- `event: status` `data: {"stage":"retrieving"}`
- `event: citations_candidates` `data: {"results": [<same items as /retrieve>]}` (optional, sent after retrieval)
- `event: status` `data: {"stage":"generating"}`
- `event: token` `data: {"delta": "<next piece of the answer text>"}` (many)
- `event: result` `data: <full /answer JSON, after citation guard>` (exactly once, last)
- `event: error` `data: {"message": str}` (instead of result on failure)

Implementation note: stream the LLM with JSON output (`prompt | llm.bind(response_format={"type":"json_object"}) | JsonOutputParser()`), whose `.astream()` yields growing partial dicts; emit the new suffix of `answer` as `token` deltas, then validate the final dict with the `Answer` pydantic model and run the citation guard.

Errors: `{"detail": str}` with 4xx/5xx. 503 when retriever is not ready (DB/keys missing).

## gateway (Express, public)

Base URL for web: `VITE_API_BASE_URL`

- `GET /health` → `{"status":"ok","ragCore":"ok"|"down"}`
- `POST /api/chat` body `{"question": string}` → proxies to rag-core `/answer`, returns the same JSON as `/answer` (camelCase NOT applied; keep snake_case keys as-is).
- `POST /api/chat/stream` body `{"question": string}` → `text/event-stream`. Proxies rag-core `/answer/stream` and forwards its events unchanged (status, citations_candidates, token, result, error), flushing each event immediately (no buffering; set `X-Accel-Buffering: no`, `Cache-Control: no-cache`). Abort upstream when the client disconnects. If rag-core fails before streaming starts, emit a single `error` event. Then the stream closes.
- Errors: `{"error": string, "requestId": string}`; 400 on validation, 429 on rate limit, 502 when rag-core fails.
