"""Conversation history: request model, limits and message conversion."""

from __future__ import annotations

from typing import Literal

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from pydantic import BaseModel, Field

MAX_HISTORY_ITEMS = 10
MAX_HISTORY_TOTAL_CHARS = 8000
MAX_TURN_CHARS = 2000
USED_HISTORY_TURNS = 6  # only the most recent turns reach the LLM


class Turn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=MAX_TURN_CHARS)


def recent_turns(history: list[Turn] | None) -> list[Turn]:
    return list(history or [])[-USED_HISTORY_TURNS:]


def to_messages(history: list[Turn] | None) -> list[BaseMessage]:
    """Turns as real chat messages (never interpolated into a system prompt)."""
    return [
        HumanMessage(content=t.content) if t.role == "user" else AIMessage(content=t.content)
        for t in recent_turns(history)
    ]
