"""Query condensation: rewrite a follow-up into a standalone Thai question."""

from __future__ import annotations

import logging
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import Runnable

from rag_core.generation.history import Turn, to_messages
from rag_core.generation.prompts import CONDENSE_PROMPT

log = logging.getLogger("rag_core.condense")

MAX_STANDALONE_CHARS = 1000


def build_condense_chain(llm: BaseChatModel) -> Runnable[dict[str, Any], str]:
    """prompt | llm | str. Build the llm with temperature 0 and a small max_tokens."""
    return CONDENSE_PROMPT | llm | StrOutputParser()


def condense_question(
    chain: Runnable[dict[str, Any], str],
    question: str,
    history: list[Turn] | None,
    config: Any = None,
) -> str:
    """Standalone question; empty history -> `question` unchanged with no LLM call.

    Any failure (or empty output) falls back to the original question.
    """
    if not history:
        return question
    try:
        out = chain.invoke({"question": question, "history": to_messages(history)}, config=config)
        text = " ".join(str(out).split())[:MAX_STANDALONE_CHARS].strip()
        return text or question
    except Exception as e:
        log.warning("condense failed: %s", type(e).__name__)  # type only: no request text
        return question
