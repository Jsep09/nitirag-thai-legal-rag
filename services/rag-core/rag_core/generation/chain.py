"""Answer generation: JSON-mode LLM chain, usable both blocking and streaming."""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.runnables import Runnable
from pydantic import BaseModel, Field

from rag_core.config import Settings
from rag_core.generation.citations import guard_citations
from rag_core.generation.prompts import PROMPT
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

    return ChatOpenAI(
        model=settings.openai_chat_model, temperature=0, api_key=settings.openai_api_key
    )


def build_chain(llm: BaseChatModel) -> Runnable[dict[str, str], Any]:
    """prompt | llm(json_object) | JsonOutputParser. astream() yields growing partial dicts."""
    return PROMPT | llm.bind(response_format={"type": "json_object"}) | JsonOutputParser()


def format_context(hits: list[Hit]) -> str:
    return "\n\n".join(f"[{h.law} มาตรา {h.section}]\n{h.text}" for h in hits)


def finalize(raw: dict[str, Any], hits: list[Hit]) -> GuardedAnswer:
    ans = Answer.model_validate(raw)
    guard = guard_citations(ans.cited_sections, hits)
    return GuardedAnswer(ans.answer, ans.is_answerable, guard.kept, guard.dropped)


def generate(
    chain: Runnable[dict[str, str], Any], question: str, hits: list[Hit], config: Any = None
) -> GuardedAnswer:
    raw = chain.invoke({"question": question, "context": format_context(hits)}, config=config)
    return finalize(raw, hits)


async def stream_generate(
    chain: Runnable[dict[str, str], Any], question: str, hits: list[Hit], config: Any = None
) -> AsyncIterator[str | GuardedAnswer]:
    """Yield answer-text deltas (str), then a final GuardedAnswer."""
    sent = ""
    last: dict[str, Any] = {}
    inputs = {"question": question, "context": format_context(hits)}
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
