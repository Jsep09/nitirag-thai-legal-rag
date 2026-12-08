"""FastAPI app for rag-core. See docs/api-contract.md."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from langchain_core.runnables import Runnable
from pydantic import BaseModel, Field, field_validator
from starlette.background import BackgroundTask
from starlette.concurrency import run_in_threadpool

from rag_core import __version__
from rag_core.config import Settings, get_settings
from rag_core.generation.chain import (
    GuardedAnswer,
    build_aux_llm,
    build_chain,
    build_condense_llm,
    build_llm,
    generate,
    stream_generate,
)
from rag_core.generation.condense import build_condense_chain, condense_question, needs_prep
from rag_core.generation.history import (
    MAX_HISTORY_ITEMS,
    MAX_HISTORY_TOTAL_CHARS,
    Turn,
    recent_turns,
)
from rag_core.generation.language import Language, detect_language
from rag_core.ingest.chunking import load_corpus
from rag_core.retrieval import Hit, Mode, Retriever, build_retriever
from rag_core.retrieval.expansion import QueryExpander
from rag_core.retrieval.rerank import build_reranker
from rag_core.security import install_scrubber, require_internal_token, scrub

log = logging.getLogger("rag_core.api")


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {"ts": self.formatTime(record), "level": record.levelname, "logger": record.name}
        payload["msg"] = record.getMessage()
        payload.update(getattr(record, "extra_fields", {}))
        if record.exc_info:
            payload["exc"] = record.exc_text or self.formatException(record.exc_info)
        return scrub(json.dumps(payload, ensure_ascii=False))  # defence in depth


def configure_logging(secrets: list[str] | None = None) -> None:
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger()
    root.handlers = [handler]
    root.setLevel(os.environ.get("LOG_LEVEL", "INFO"))
    install_scrubber(secrets or [])


# ---------- schemas ----------

# Contract limit (docs/api-contract.md); the MAX_QUESTION_CHARS setting can only be
# enforced at import time, so it is read from the environment here.
MAX_QUESTION_CHARS = int(os.environ.get("MAX_QUESTION_CHARS", "1000"))


class RetrieveRequest(BaseModel):
    question: str = Field(min_length=1, max_length=MAX_QUESTION_CHARS)
    mode: Mode = "hybrid_rerank"
    top_k: int = Field(default=5, ge=1, le=50)


class AnswerRequest(BaseModel):
    question: str = Field(min_length=1, max_length=MAX_QUESTION_CHARS)
    mode: Mode = "hybrid_rerank"
    history: list[Turn] = Field(default_factory=list, max_length=MAX_HISTORY_ITEMS)

    @field_validator("history")
    @classmethod
    def _history_total(cls, v: list[Turn]) -> list[Turn]:
        if sum(len(t.content) for t in v) > MAX_HISTORY_TOTAL_CHARS:
            raise ValueError(f"history total content exceeds {MAX_HISTORY_TOTAL_CHARS} chars")
        return v


class RetrievedItem(BaseModel):
    law: str
    section: str
    text: str
    score: float
    rank: int


class RetrieveResponse(BaseModel):
    results: list[RetrievedItem]
    latency_ms: int


class Citation(BaseModel):
    law: str
    section: str
    text: str


class AnswerResponse(BaseModel):
    answer: str
    is_answerable: bool
    citations: list[Citation]
    dropped_citations: list[str]
    latency_ms: int
    model: str
    standalone_question: str
    language: Language = "th"


class HealthResponse(BaseModel):
    status: str = "ok"
    version: str = __version__
    retriever_ready: bool


# ---------- runtime ----------


class Runtime:
    """Everything that needs DB/keys. Retrievers are built lazily per mode."""

    def __init__(
        self,
        settings: Settings,
        *,
        corpus: list[Any],
        vectorstore: Any,
        chain: Runnable[Any, Any],
        condense_chain: Runnable[Any, Any] | None = None,
        aux_llm: Runnable[Any, Any] | None = None,
    ):
        self.settings = settings
        self._corpus = corpus
        self._store = vectorstore
        self.chain = chain
        self.condense_chain = condense_chain
        self.aux_llm = aux_llm  # query expansion / LLM rerank (experiments)
        self._retrievers: dict[str, Retriever] = {}
        self._rerankers: dict[tuple[Any, ...], Any] = {}
        self._expanders: dict[str, QueryExpander] = {}
        self._bm25_cache: dict[str, Any] = {}
        self.callbacks: list[Any] = _langfuse_callbacks(settings)

    @property
    def config(self) -> dict[str, Any] | None:
        return {"callbacks": self.callbacks} if self.callbacks else None

    @property
    def corpus(self) -> list[Any]:
        return self._corpus

    def effective_settings(self, overrides: dict[str, Any] | None = None) -> Settings:
        return self.settings.with_overrides(overrides)

    def retriever(self, mode: Mode, overrides: dict[str, Any] | None = None) -> Retriever:
        """Retriever for `mode`; `overrides` (experiment keys only) are cached per combination."""
        key = mode if not overrides else f"{mode}|{json.dumps(overrides, sort_keys=True)}"
        if key not in self._retrievers:
            eff = self.effective_settings(overrides)
            reranker = None
            if mode == "hybrid_rerank":
                rk = (eff.reranker, eff.rerank_model, eff.rerank_top_n, eff.rerank_max_tokens)
                if rk not in self._rerankers:
                    self._rerankers[rk] = build_reranker(
                        eff.reranker,
                        eff.rerank_model,
                        llm=self.aux_llm,
                        top_n=eff.rerank_top_n,
                        max_tokens=eff.rerank_max_tokens,
                    )
                reranker = self._rerankers[rk]
            expander = None
            if eff.query_expansion != "none":
                if self.aux_llm is None:
                    raise RuntimeError("query_expansion needs an LLM (OPENAI_API_KEY)")
                if eff.query_expansion not in self._expanders:  # shares its cache across configs
                    self._expanders[eff.query_expansion] = QueryExpander(
                        self.aux_llm, eff.query_expansion, eff.expansion_max_tokens
                    )
                expander = self._expanders[eff.query_expansion]
            self._retrievers[key] = build_retriever(
                mode,
                settings=eff,
                corpus=self._corpus,
                vectorstore=self._store,
                reranker=reranker,
                expander=expander,
                bm25_cache=self._bm25_cache,
            )
        return self._retrievers[key]


def _langfuse_callbacks(settings: Settings) -> list[Any]:
    if not settings.langfuse_enabled:
        return []
    try:
        from langfuse import Langfuse
        from langfuse.langchain import CallbackHandler

        assert settings.langfuse_secret_key is not None
        Langfuse(
            public_key=settings.langfuse_public_key,
            secret_key=settings.langfuse_secret_key.get_secret_value(),
            host=settings.langfuse_host,
        )
        return [CallbackHandler()]
    except Exception:
        log.warning("langfuse requested but unavailable; tracing disabled", exc_info=True)
        return []


def _load_or_ingest_corpus(settings: Settings) -> list[Any]:
    """BM25 corpus: local JSONL cache -> vector table -> one-time ingest if the table is empty."""
    from rag_core.retrieval.stores import count_rows, load_corpus_from_db

    corpus_path = Path(settings.corpus_path)
    if corpus_path.exists():
        return load_corpus(corpus_path)
    if count_rows(settings) > 0:
        docs = load_corpus_from_db(settings)
        log.info("loaded %d sections from the vector table", len(docs))
        return docs
    if not settings.ingest_on_start:
        raise RuntimeError("vector table is empty; run the ingest CLI or set INGEST_ON_START=true")
    from rag_core.ingest.run import ingest

    log.info("vector table empty: running one-time ingest")
    return ingest(settings)


def build_runtime(settings: Settings) -> Runtime:
    from rag_core.retrieval.stores import get_vectorstore

    if not settings.backend_configured:
        raise RuntimeError("OPENAI_API_KEY and DATABASE_URL must be set")
    if settings.internal_api_token is None:
        raise RuntimeError("INTERNAL_API_TOKEN must be set")
    return Runtime(
        settings,
        corpus=_load_or_ingest_corpus(settings),
        vectorstore=get_vectorstore(settings),
        chain=build_chain(build_llm(settings)),
        condense_chain=build_condense_chain(build_condense_llm(settings)),
        aux_llm=build_aux_llm(settings),
    )


# ---------- app ----------


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    configure_logging(settings.secret_values())
    app.state.settings = settings
    app.state.runtime = None
    app.state.llm_slots = asyncio.Semaphore(settings.max_concurrent_llm_calls)

    async def _build() -> None:
        # Runs in the background so /health answers immediately, even while a
        # first-boot ingest (download + embed) is in progress.
        try:
            rt = await run_in_threadpool(build_runtime, settings)
            # Build the default retriever now (BM25 tokenises the whole corpus with
            # PyThaiNLP) so the first user request doesn't pay for it.
            await run_in_threadpool(rt.retriever, "hybrid_rerank")
            app.state.runtime = rt
            log.info("retriever runtime ready")
        except Exception as e:
            log.warning("retriever runtime not ready: %s", type(e).__name__)

    task = asyncio.create_task(_build())
    yield
    if not task.done():
        task.cancel()


def create_app(env: str | None = None) -> FastAPI:
    env = (env or os.environ.get("ENV", "production")).lower()
    docs = env == "development"
    application = FastAPI(
        title="rag-core",
        version=__version__,
        lifespan=lifespan,
        docs_url="/docs" if docs else None,
        redoc_url="/redoc" if docs else None,
        openapi_url="/openapi.json" if docs else None,
    )

    @application.exception_handler(Exception)
    async def _unhandled(request: Request, exc: Exception) -> JSONResponse:
        log.error("unhandled error on %s %s", request.method, request.url.path, exc_info=exc)
        return JSONResponse(status_code=500, content={"detail": "internal error"})

    return application


app = create_app()


def _runtime() -> Runtime:
    rt: Runtime | None = app.state.runtime
    if rt is None:
        raise HTTPException(
            status_code=503, detail="retriever not ready (database or API keys missing)"
        )
    return rt


def _ms(start: float) -> int:
    return int((time.perf_counter() - start) * 1000)


def _items(hits: list[Hit]) -> list[RetrievedItem]:
    return [RetrievedItem(**asdict(h), rank=i) for i, h in enumerate(hits, start=1)]


def _answer_response(
    rt: Runtime, res: GuardedAnswer, start: float, standalone_question: str, language: Language
) -> AnswerResponse:
    return AnswerResponse(
        answer=res.answer,
        is_answerable=res.is_answerable,
        citations=[Citation(law=h.law, section=h.section, text=h.text) for h in res.citations],
        dropped_citations=res.dropped_citations,
        latency_ms=_ms(start),
        model=rt.settings.openai_chat_model,
        standalone_question=standalone_question,
        language=language,
    )


async def _condense(rt: Runtime, req: AnswerRequest) -> str:
    """Standalone Thai search question.

    No LLM call for a Thai question with empty history, or when no condenser is configured.
    """
    history = recent_turns(req.history)
    chain = getattr(rt, "condense_chain", None)
    if chain is None or not needs_prep(req.question, history):
        return req.question
    return await run_in_threadpool(condense_question, chain, req.question, history, rt.config)


async def _acquire_llm_slot() -> Callable[[], None]:
    """Non-blocking: 429 when all LLM slots are busy. Returns an idempotent release().

    Semaphore.acquire() on an unlocked semaphore never suspends, so check+acquire is atomic.
    """
    slots: asyncio.Semaphore = app.state.llm_slots
    if slots.locked():
        raise HTTPException(status_code=429, detail="too many concurrent requests")
    await slots.acquire()
    released = False

    def release() -> None:
        nonlocal released
        if not released:
            released = True
            slots.release()

    return release


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(retriever_ready=app.state.runtime is not None)


PROTECTED = [Depends(require_internal_token)]


@app.post("/retrieve", response_model=RetrieveResponse, dependencies=PROTECTED)
def retrieve(req: RetrieveRequest) -> RetrieveResponse:
    rt = _runtime()
    start = time.perf_counter()
    hits = rt.retriever(req.mode).retrieve(req.question, req.top_k, rt.config)
    log.info(
        "retrieve", extra={"extra_fields": {"mode": req.mode, "n": len(hits), "ms": _ms(start)}}
    )
    return RetrieveResponse(results=_items(hits), latency_ms=_ms(start))


@app.post("/answer", response_model=AnswerResponse, dependencies=PROTECTED)
async def answer(req: AnswerRequest) -> AnswerResponse:
    rt = _runtime()
    release = await _acquire_llm_slot()
    try:
        start = time.perf_counter()
        language = detect_language(req.question)
        standalone = await _condense(rt, req)
        hits = await run_in_threadpool(
            rt.retriever(req.mode).retrieve, standalone, rt.settings.answer_k, rt.config
        )
        res = await run_in_threadpool(
            generate,
            rt.chain,
            req.question,
            hits,
            rt.config,
            rt.settings.max_context_chars,
            recent_turns(req.history),
            language,
        )
        log.info(
            "answer",
            extra={
                "extra_fields": {
                    "mode": req.mode,
                    "history": len(req.history),
                    "ms": _ms(start),
                }
            },
        )
        return _answer_response(rt, res, start, standalone, language)
    finally:
        release()


def _sse(event: str, data: Any) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@app.post("/answer/stream", dependencies=PROTECTED)
async def answer_stream(req: AnswerRequest) -> StreamingResponse:
    rt = _runtime()
    release = await _acquire_llm_slot()

    async def events() -> AsyncIterator[str]:
        start = time.perf_counter()
        try:
            language = detect_language(req.question)
            if needs_prep(req.question, req.history):
                yield _sse("status", {"stage": "condensing"})
            standalone = await _condense(rt, req)
            yield _sse("status", {"stage": "retrieving", "standalone_question": standalone})
            hits = await run_in_threadpool(
                rt.retriever(req.mode).retrieve, standalone, rt.settings.answer_k, rt.config
            )
            yield _sse("citations_candidates", {"results": [r.model_dump() for r in _items(hits)]})
            yield _sse("status", {"stage": "generating"})
            async for item in stream_generate(
                rt.chain,
                req.question,
                hits,
                rt.config,
                rt.settings.max_context_chars,
                recent_turns(req.history),
                language,
            ):
                if isinstance(item, str):
                    yield _sse("token", {"delta": item})
                else:
                    yield _sse(
                        "result",
                        _answer_response(rt, item, start, standalone, language).model_dump(),
                    )
        except Exception:
            log.exception("answer stream failed")
            # Generic on purpose: SDK exception text could echo request details.
            yield _sse("error", {"message": "generation failed"})
        finally:
            release()

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        background=BackgroundTask(release),  # frees the slot if the generator never ran
    )
