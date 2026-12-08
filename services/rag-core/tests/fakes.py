"""Offline fakes shared by retrieval/eval tests."""

from __future__ import annotations

from typing import Any

from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import FakeListChatModel


class RecordingLLM(FakeListChatModel):
    """Fake chat model that records every rendered prompt (list of (role, text) pairs)."""

    calls: list[Any] = []  # noqa: RUF012

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.calls.append([(m.type, m.content) for m in messages])
        return super()._generate(messages, stop, run_manager, **kwargs)


def make_llm(*responses: str) -> RecordingLLM:
    return RecordingLLM(responses=list(responses), calls=[])


def docs(n: int, law: str = "L") -> list[Document]:
    return [
        Document(
            page_content=f"เนื้อหามาตรา {i}",
            metadata={"law": law, "section": str(i), "uid": f"{law}|{i}"},
        )
        for i in range(1, n + 1)
    ]
