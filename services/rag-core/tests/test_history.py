from types import SimpleNamespace
from typing import ClassVar

import pytest
from fastapi.testclient import TestClient
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

import rag_core.api as api
from rag_core.config import Settings
from rag_core.generation.chain import build_chain
from rag_core.generation.condense import build_condense_chain, condense_question
from rag_core.generation.history import Turn
from tests.test_api import AUTH, LLM_JSON, TOKEN, FakeRetriever, parse_sse

STANDALONE = "ห้างหุ้นส่วนจำกัดต้องมีผู้เป็นหุ้นส่วนอย่างน้อยกี่คน"
HISTORY = [
    {"role": "user", "content": "บริษัทจำกัดตั้งอย่างไร"},
    {"role": "assistant", "content": "ต้องมีผู้เริ่มก่อการ"},
]


class RecordingModel(GenericFakeChatModel):
    """Fake chat model that records every prompt it receives."""

    seen: ClassVar[list] = []

    def _generate(self, messages, *args, **kwargs):
        self.seen.append(messages)
        return super()._generate(messages, *args, **kwargs)


def _recording_model(contents):
    class _M(RecordingModel):
        seen: ClassVar[list] = []

    return _M(messages=iter([AIMessage(content=c) for c in contents]))


def recording(*contents):
    return _recording_model(contents)


def runtime(condense_llm, answer_llm=None):
    answer_llm = answer_llm or recording(*[LLM_JSON] * 5)
    retriever = FakeRetriever()
    queries = []
    orig = retriever.retrieve

    def retrieve(query, top_k, config=None):
        queries.append(query)
        return orig(query, top_k, config)

    retriever.retrieve = retrieve
    return SimpleNamespace(
        settings=Settings(openai_chat_model="fake-model", internal_api_token=TOKEN),
        chain=build_chain(answer_llm),
        condense_chain=build_condense_chain(condense_llm),
        config=None,
        retriever=lambda mode: retriever,
        queries=queries,
        answer_llm=answer_llm,
    )


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(
        api,
        "get_settings",
        lambda: Settings(openai_api_key=None, database_url=None, internal_api_token=TOKEN),
    )
    with TestClient(api.app, headers=AUTH) as c:
        yield c


def test_empty_history_makes_no_condense_call():
    llm = recording(STANDALONE)
    chain = build_condense_chain(llm)
    assert condense_question(chain, "คำถาม", [], None) == "คำถาม"
    assert condense_question(chain, "คำถาม", None, None) == "คำถาม"
    assert llm.seen == []


def test_history_rendered_as_messages_not_system_text():
    llm = recording(f"  {STANDALONE}\n")
    chain = build_condense_chain(llm)
    turns = [Turn(**t) for t in HISTORY]
    out = condense_question(chain, "แล้วถ้าเป็นห้างหุ้นส่วนจำกัดล่ะ", turns)
    assert out == STANDALONE
    msgs = llm.seen[0]
    assert isinstance(msgs[0], SystemMessage)
    assert "บริษัทจำกัดตั้งอย่างไร" not in msgs[0].content
    assert [type(m) for m in msgs[1:]] == [HumanMessage, AIMessage, HumanMessage]
    assert msgs[1].content == "บริษัทจำกัดตั้งอย่างไร"
    assert msgs[-1].content == "แล้วถ้าเป็นห้างหุ้นส่วนจำกัดล่ะ"


def test_condense_failure_and_limits():
    turns = [Turn(**t) for t in HISTORY]
    bad = build_condense_chain(GenericFakeChatModel(messages=iter([])))
    assert condense_question(bad, "q", turns) == "q"
    long = build_condense_chain(recording("ก" * 5000))
    assert len(condense_question(long, "q", turns)) == 1000


def test_answer_prompt_has_history_between_system_and_question(client):
    rt = runtime(recording(STANDALONE))
    client.app.state.runtime = rt
    body = {"question": "แล้วถ้าเป็นห้างหุ้นส่วนจำกัดล่ะ", "history": HISTORY}
    r = client.post("/answer", json=body).json()
    assert r["standalone_question"] == STANDALONE
    assert rt.queries == [STANDALONE]
    msgs = rt.answer_llm.seen[0]
    assert [type(m) for m in msgs] == [SystemMessage, HumanMessage, AIMessage, HumanMessage]
    assert "ต้องมีผู้เริ่มก่อการ" not in msgs[0].content
    assert "แล้วถ้าเป็นห้างหุ้นส่วนจำกัดล่ะ" in msgs[-1].content


def test_only_last_six_turns_used(client):
    rt = runtime(recording(STANDALONE))
    client.app.state.runtime = rt
    history = [
        {"role": "user" if i % 2 == 0 else "assistant", "content": f"t{i}"} for i in range(10)
    ]
    client.post("/answer", json={"question": "q", "history": history})
    assert len(rt.answer_llm.seen[0]) == 1 + 6 + 1


def test_answer_without_history_standalone_equals_question(client):
    rt = runtime(recording("should not be called"))
    client.app.state.runtime = rt
    r = client.post("/answer", json={"question": "คำถาม"}).json()
    assert r["standalone_question"] == "คำถาม"
    assert rt.queries == ["คำถาม"]


def test_history_validation(client):
    ok = {"role": "user", "content": "x"}
    assert client.post("/answer", json={"question": "q", "history": [ok] * 11}).status_code == 422
    big = {"role": "user", "content": "x" * 2001}
    assert client.post("/answer", json={"question": "q", "history": [big]}).status_code == 422
    total = [{"role": "user", "content": "x" * 1999}] * 5  # 9995 > 8000
    assert (
        client.post("/answer/stream", json={"question": "q", "history": total}).status_code == 422
    )
    bad_role = {"role": "system", "content": "x"}
    assert client.post("/answer", json={"question": "q", "history": [bad_role]}).status_code == 422
    assert (
        client.post(
            "/answer", json={"question": "q", "history": [{**ok, "content": ""}]}
        ).status_code
        == 422
    )
    assert client.post("/answer", json={"question": "q", "history": [ok] * 10}).status_code == 503


def test_stream_event_order_with_history(client):
    client.app.state.runtime = runtime(recording(STANDALONE))
    body = {"question": "แล้วถ้าเป็นห้างหุ้นส่วนจำกัดล่ะ", "history": HISTORY}
    events = parse_sse(client.post("/answer/stream", json=body).text)
    names = [e for e, _ in events]
    assert names[:5] == ["status", "status", "citations_candidates", "status", "token"]
    assert events[0][1] == {"stage": "condensing"}
    assert events[1][1] == {"stage": "retrieving", "standalone_question": STANDALONE}
    assert events[3][1] == {"stage": "generating"}
    assert events[-1][0] == "result"
    assert events[-1][1]["standalone_question"] == STANDALONE


def test_stream_without_history_skips_condensing(client):
    client.app.state.runtime = runtime(recording("unused"))
    events = parse_sse(client.post("/answer/stream", json={"question": "คำถาม"}).text)
    assert events[0] == ("status", {"stage": "retrieving", "standalone_question": "คำถาม"})
    assert all(d != {"stage": "condensing"} for _, d in events)
