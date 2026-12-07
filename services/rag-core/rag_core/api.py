"""FastAPI app for rag-core. See docs/api-contract.md."""

from __future__ import annotations

import json
import logging
import os
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from langchain_core.runnables import Runnable
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from rag_core import __version__
from rag_core.config import Settings, get_settings
from rag_core.generation.chain import (
    GuardedAnswer,
    build_chain,
    build_llm,
    generate,
    stream_generate,
)
from rag_core.ingest.chunking import load_corpus
from rag_core.retrieval import Hit, Mode, Retriever, build_retriever
from rag_core.retrieval.rerank import build_reranker

log = logging.getLogger("rag_core.api")


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {"ts": self.formatTime(record), "level": record.levelname, "logger": record.name}
        payload["msg"] = record.getMessage()
        payload.update(getattr(record, "extra_fields", {}))
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False)


def configure_logging() -> None:
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger()
    root.handlers = [handler]
    root.setLevel(os.environ.get("LOG_LEVEL", "INFO"))


# ---------- schemas ----------


class RetrieveRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    mode: Mode = "hybrid_rerank"
    top_k: int = Field(default=5, ge=1, le=50)


class AnswerRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    mode: Mode = "hybrid_rerank"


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


class HealthResponse(BaseModel):
    status: str = "ok"
    version: str = __version__
    retriever_ready: bool


# ---------- runtime ----------


class Runtime:
    """Everything that needs DB/keys. Retrievers are built lazily per mode."""

    def __init__(
        self, settings: Settings, *, corpus: list[Any], vectorstore: Any, chain: Runnable[Any, Any]
    ):
        self.settings = settings
        self._corpus = corpus
        self._store = vectorstore
        self.chain = chain
        self._retrievers: dict[str, Retriever] = {}
        self._reranker: Any = None
        self.callbacks: list[Any] = _langfuse_callbacks(settings)

    @property
    def config(self) -> dict[str, Any] | None:
        return {"callbacks": self.callbacks} if self.callbacks else None

    def retriever(self, mode: Mode) -> Retriever:
        if mode not in self._retrievers:
            reranker = None
            if mode == "hybrid_rerank":
                if self._reranker is None:
                    self._reranker = build_reranker(
                        self.settings.reranker, self.settings.rerank_model
                    )
                reranker = self._reranker
            self._retrievers[mode] = build_retriever(
                mode,
                settings=self.settings,
                corpus=self._corpus,
                vectorstore=self._store,
                reranker=reranker,
            )
        return self._retrievers[mode]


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


def build_runtime(settings: Settings) -> Runtime:
    from rag_core.retrieval.stores import get_vectorstore

    if not settings.backend_configured:
        raise RuntimeError("OPENAI_API_KEY and DATABASE_URL must be set")
    corpus_path = Path(settings.corpus_path)
    if not corpus_path.exists():
        raise RuntimeError(f"corpus cache {corpus_path} missing; run the ingest CLI first")
    return Runtime(
        settings,
        corpus=load_corpus(corpus_path),
        vectorstore=get_vectorstore(settings),
        chain=build_chain(build_llm(settings)),
    )


# ---------- app ----------


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    configure_logging()
    settings = get_settings()
    app.state.settings = settings
    app.state.runtime = None
    try:
        app.state.runtime = await run_in_threadpool(build_runtime, settings)
        log.info("retriever runtime ready")
    except Exception as e:
        log.warning("retriever runtime not ready: %s", e)
    yield


app = FastAPI(title="rag-core", version=__version__, lifespan=lifespan)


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


def _answer_response(rt: Runtime, res: GuardedAnswer, start: float) -> AnswerResponse:
    return AnswerResponse(
        answer=res.answer,
        is_answerable=res.is_answerable,
        citations=[Citation(law=h.law, section=h.section, text=h.text) for h in res.citations],
        dropped_citations=res.dropped_citations,
        latency_ms=_ms(start),
        model=rt.settings.openai_chat_model,
    )


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(retriever_ready=app.state.runtime is not None)


@app.post("/retrieve", response_model=RetrieveResponse)
def retrieve(req: RetrieveRequest) -> RetrieveResponse:
    rt = _runtime()
    start = time.perf_counter()
    hits = rt.retriever(req.mode).retrieve(req.question, req.top_k, rt.config)
    log.info(
        "retrieve", extra={"extra_fields": {"mode": req.mode, "n": len(hits), "ms": _ms(start)}}
    )
    return RetrieveResponse(results=_items(hits), latency_ms=_ms(start))


@app.post("/answer", response_model=AnswerResponse)
def answer(req: AnswerRequest) -> AnswerResponse:
    rt = _runtime()
    start = time.perf_counter()
    hits = rt.retriever(req.mode).retrieve(req.question, rt.settings.top_k, rt.config)
    res = generate(rt.chain, req.question, hits, rt.config)
    log.info("answer", extra={"extra_fields": {"mode": req.mode, "ms": _ms(start)}})
    return _answer_response(rt, res, start)


def _sse(event: str, data: Any) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@app.post("/answer/stream")
async def answer_stream(req: AnswerRequest) -> StreamingResponse:
    rt = _runtime()

    async def events() -> AsyncIterator[str]:
        start = time.perf_counter()
        try:
            yield _sse("status", {"stage": "retrieving"})
            hits = await run_in_threadpool(
                rt.retriever(req.mode).retrieve, req.question, rt.settings.top_k, rt.config
            )
            yield _sse("citations_candidates", {"results": [r.model_dump() for r in _items(hits)]})
            yield _sse("status", {"stage": "generating"})
            async for item in stream_generate(rt.chain, req.question, hits, rt.config):
                if isinstance(item, str):
                    yield _sse("token", {"delta": item})
                else:
                    yield _sse("result", _answer_response(rt, item, start).model_dump())
        except Exception:
            log.exception("answer stream failed")
            yield _sse("error", {"message": "generation failed"})

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
