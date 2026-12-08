"""Query preparation: standalone Thai search question (condense follow-ups, translate English)."""

from __future__ import annotations

import logging
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import Runnable, RunnableBranch

from rag_core.generation.history import Turn, to_messages
from rag_core.generation.language import detect_language
from rag_core.generation.prompts import CONDENSE_PROMPT, TRANSLATE_PROMPT

log = logging.getLogger("rag_core.condense")

MAX_STANDALONE_CHARS = 1000


def needs_prep(question: str, history: list[Turn] | None) -> bool:
    """One LLM call is needed when there is history or the question is not Thai."""
    return bool(history) or detect_language(question) == "en"


def build_condense_chain(llm: BaseChatModel) -> Runnable[dict[str, Any], str]:
    """Input {"question", "history", "language"}: Thai -> condense prompt, English -> translate.

    Build the llm with temperature 0 and a small max_tokens.
    """
    return RunnableBranch(
        (lambda x: x.get("language") == "en", TRANSLATE_PROMPT | llm | StrOutputParser()),
        CONDENSE_PROMPT | llm | StrOutputParser(),
    )


def condense_question(
    chain: Runnable[dict[str, Any], str],
    question: str,
    history: list[Turn] | None,
    config: Any = None,
) -> str:
    """Standalone Thai search question.

    Thai question with empty history -> `question` unchanged with no LLM call.
    Any failure (or empty output) falls back to the original question.
    """
    if not needs_prep(question, history):
        return question
    try:
        out = chain.invoke(
            {
                "question": question,
                "history": to_messages(history),
                "language": detect_language(question),
            },
            config=config,
        )
        text = " ".join(str(out).split())[:MAX_STANDALONE_CHARS].strip()
        return text or question
    except Exception as e:
        log.warning("condense failed: %s", type(e).__name__)  # type only: no request text
        return question
