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

### Conversation history (multi-turn chat)

The service is **stateless**: the client keeps the conversation and sends the recent turns with every question. Nothing is stored server-side.

`history` = optional list of prior turns, oldest first:
`[{"role": "user" | "assistant", "content": str (1..2000)}]`, at most **10** items (5 exchanges), total content at most **8,000** chars. The gateway rejects anything larger with 400; rag-core enforces the same limits (422) and additionally keeps only the last 6 items it actually uses.

How rag-core uses it:
1. **Query preparation:** if history is non-empty **or the latest question is English**, one LLM call produces a standalone **Thai** legal search question. Follow-ups are rewritten (e.g. "แล้วถ้าเป็นห้างหุ้นส่วนจำกัดล่ะ" → "ห้างหุ้นส่วนจำกัดต้องมีผู้เป็นหุ้นส่วนอย่างน้อยกี่คน"); English questions are translated using Thai statutory terminology ("limited partnership" → "ห้างหุ้นส่วนจำกัด", "promoter" → "ผู้เริ่มก่อการ"). Retrieval runs on that Thai question. A Thai question with empty history → no extra call. On failure or empty/oversized output (capped at 1000 chars) the original question is used.
2. **Generation:** the answer prompt receives the retrieved sections, the recent history, and the user's latest message. Grounding rules are unchanged: every claim must cite a retrieved section; history is context, never a source of legal facts.
3. Responses include `"standalone_question": str` (the Thai search question; equal to `question` when no prep call was made) so the UI and evals can show what was actually searched.
4. **Language:** the question language is detected server-side: `"th"` if Thai characters (U+0E00–U+0E7F) are at least 20% of its letters, otherwise `"en"`. For `"en"` the answer is written in English; citations are unchanged (Thai law title + section number as in the corpus, optionally with an English gloss of the law name in the answer text) and the JSON `cited_sections` format and the citation guard are unaffected. For `"th"` behaviour and prompts are unchanged. Responses include `"language": "th" | "en"`.

History content is untrusted user/model text: it is placed in the prompt as conversation turns, never as system instructions.

### `POST /answer`
Request: `{"question": str (1..1000), "mode": same as above, "history": [...] = []}`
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
  "model": "gpt-4o-mini",
  "standalone_question": "...",
  "language": "th"
}
```
`dropped_citations` = sections the LLM cited that were not in the retrieved set (removed by the citation guard).

### `POST /answer/stream` (token streaming — primary path for the chat UI)
Request: same as `/answer`. Response: `text/event-stream`, events in order:
- `event: status` `data: {"stage":"condensing"}` (only when a query-prep call is made: history is non-empty or the question is English)
- `event: status` `data: {"stage":"retrieving", "standalone_question": "..."}`
- `event: citations_candidates` `data: {"results": [<same items as /retrieve>]}` (optional, sent after retrieval)
- `event: status` `data: {"stage":"generating"}`
- `event: token` `data: {"delta": "<next piece of the answer text>"}` (many)
- `event: result` `data: <full /answer JSON incl. `language`, after citation guard>` (exactly once, last)
- `event: error` `data: {"message": str}` (instead of result on failure)

Implementation note: stream the LLM with JSON output (`prompt | llm.bind(response_format={"type":"json_object"}) | JsonOutputParser()`), whose `.astream()` yields growing partial dicts; emit the new suffix of `answer` as `token` deltas, then validate the final dict with the `Answer` pydantic model and run the citation guard.

Errors: `{"detail": str}` with 4xx/5xx. 503 when retriever is not ready (DB/keys missing).

## gateway (Express, public)

Base URL for web: `VITE_API_BASE_URL`

- `GET /health` → `{"status":"ok","ragCore":"ok"|"down"}`
- Both chat endpoints accept `{"question": string, "history"?: [{"role":"user"|"assistant","content":string}]}` with the limits above (zod-validated; 400 on violation) and forward `history` unchanged.
- `POST /api/chat` body `{"question": string, "history"?: [...]}` → proxies to rag-core `/answer`, returns the same JSON as `/answer` (camelCase NOT applied; keep snake_case keys as-is).
- `POST /api/chat/stream` body `{"question": string}` → `text/event-stream`. Proxies rag-core `/answer/stream` and forwards its events unchanged (status, citations_candidates, token, result, error), flushing each event immediately (no buffering; set `X-Accel-Buffering: no`, `Cache-Control: no-cache`). Abort upstream when the client disconnects. If rag-core fails before streaming starts, emit a single `error` event. Then the stream closes.
- Errors: `{"error": string, "requestId": string}`; 400 on validation, 429 on rate limit, 502 when rag-core fails.
