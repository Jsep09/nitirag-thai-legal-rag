"""Answer generation: JSON-mode LLM chain, usable both blocking and streaming."""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.runnables import Runnable, RunnableBranch
from pydantic import BaseModel, Field

from rag_core.config import Settings
from rag_core.generation.citations import guard_citations
from rag_core.generation.history import Turn, to_messages
from rag_core.generation.language import Language
from rag_core.generation.prompts import PROMPT, PROMPT_EN
from rag_core.retrieval.factory import Hit


class Answer(BaseModel):
    answer: str
    cited_sections: list[str] = Field(default_factory=list)
    is_answerable: bool = True


@dataclass(frozen=True)
class GuardedAnswer:
    answer: str
    is_answerable: bool
    citations: list[Hit]
    dropped_citations: list[str]


def build_llm(settings: Settings) -> BaseChatModel:
    from langchain_openai import ChatOpenAI

    if settings.openai_api_key is None:
        raise RuntimeError("OPENAI_API_KEY is not set")
    # The single place the chat client (and its key) is constructed.
    return ChatOpenAI(
        model=settings.openai_chat_model,
        temperature=0,
        api_key=settings.openai_api_key.get_secret_value(),
        max_tokens=settings.openai_max_tokens,
        timeout=settings.openai_timeout_s,
        max_retries=2,
    )


def build_condense_llm(settings: Settings) -> BaseChatModel:
    from langchain_openai import ChatOpenAI

    if settings.openai_api_key is None:
        raise RuntimeError("OPENAI_API_KEY is not set")
    return ChatOpenAI(
        model=settings.openai_chat_model,
        temperature=0,
        api_key=settings.openai_api_key.get_secret_value(),
        max_tokens=settings.condense_max_tokens,
        timeout=settings.openai_timeout_s,
        max_retries=2,
    )


def build_aux_llm(settings: Settings) -> BaseChatModel:
    """Chat model for retrieval-side helpers (expansion, rerank); callers bind max_tokens."""
    from langchain_openai import ChatOpenAI

    if settings.openai_api_key is None:
        raise RuntimeError("OPENAI_API_KEY is not set")
    return ChatOpenAI(
        model=settings.openai_chat_model,
        temperature=0,
        api_key=settings.openai_api_key.get_secret_value(),
        max_tokens=settings.expansion_max_tokens,
        timeout=settings.openai_timeout_s,
        max_retries=2,
    )


def build_chain(llm: BaseChatModel) -> Runnable[dict[str, Any], Any]:
    """prompt | llm(json_object) | JsonOutputParser. astream() yields growing partial dicts."""
    bound = llm.bind(response_format={"type": "json_object"})
    return RunnableBranch(
        (lambda x: x.get("answer_language") == "en", PROMPT_EN | bound | JsonOutputParser()),
        PROMPT | bound | JsonOutputParser(),
    )


def cap_hits(hits: list[Hit], max_chars: int = 12000) -> list[Hit]:
    """Keep leading hits while total text stays within max_chars (cost guard).

    The first hit is always kept (truncated if needed); only capped hits are citable.
    """
    kept: list[Hit] = []
    total = 0
    for h in hits:
        if total + len(h.text) > max_chars:
            if not kept:
                kept.append(Hit(h.law, h.section, h.text[:max_chars], h.score))
            break
        kept.append(h)
        total += len(h.text)
    return kept


def format_context(hits: list[Hit]) -> str:
    return "\n\n".join(f"[{h.law} มาตรา {h.section}]\n{h.text}" for h in hits)


def finalize(raw: dict[str, Any], hits: list[Hit]) -> GuardedAnswer:
    ans = Answer.model_validate(raw)
    guard = guard_citations(ans.cited_sections, hits)
    return GuardedAnswer(ans.answer, ans.is_answerable, guard.kept, guard.dropped)


def generate(
    chain: Runnable[dict[str, Any], Any],
    question: str,
    hits: list[Hit],
    config: Any = None,
    max_context_chars: int = 12000,
    history: list[Turn] | None = None,
    answer_language: Language = "th",
) -> GuardedAnswer:
    hits = cap_hits(hits, max_context_chars)
    raw = chain.invoke(
        {
            "question": question,
            "context": format_context(hits),
            "history": to_messages(history),
            "answer_language": answer_language,
        },
        config=config,
    )
    return finalize(raw, hits)


async def stream_generate(
    chain: Runnable[dict[str, Any], Any],
    question: str,
    hits: list[Hit],
    config: Any = None,
    max_context_chars: int = 12000,
    history: list[Turn] | None = None,
    answer_language: Language = "th",
) -> AsyncIterator[str | GuardedAnswer]:
    """Yield answer-text deltas (str), then a final GuardedAnswer."""
    hits = cap_hits(hits, max_context_chars)
    sent = ""
    last: dict[str, Any] = {}
    inputs = {
        "question": question,
        "context": format_context(hits),
        "history": to_messages(history),
        "answer_language": answer_language,
    }
    async for partial in chain.astream(inputs, config=config):
        if not isinstance(partial, dict):
            continue
        last = partial
        text = partial.get("answer")
        if isinstance(text, str) and text.startswith(sent) and len(text) > len(sent):
            delta = text[len(sent) :]
            sent = text
            yield delta
    yield finalize(last, hits)
