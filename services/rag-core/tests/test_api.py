import json
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

import rag_core.api as api
from rag_core.config import Settings
from rag_core.generation.chain import build_chain
from rag_core.retrieval import Hit

TOKEN = "t" * 48
AUTH = {"X-Internal-Token": TOKEN}
HITS = [Hit("กฎหมาย ก", "1077", "ข้อความมาตรา 1077", 0.9), Hit("กฎหมาย ก", "5", "ข้อความ 5", 0.5)]
LLM_JSON = json.dumps(
    {"answer": "ตอบตามมาตรา 1077 ครับ", "cited_sections": ["1077", "999"], "is_answerable": True},
    ensure_ascii=False,
)


class FakeRetriever:
    def retrieve(self, query, top_k, config=None):
        return HITS[:top_k]


def fake_runtime():
    llm = GenericFakeChatModel(messages=iter([AIMessage(content=LLM_JSON)] * 5))
    return SimpleNamespace(
        settings=Settings(openai_chat_model="fake-model", internal_api_token=TOKEN),
        chain=build_chain(llm),
        config=None,
        retriever=lambda mode: FakeRetriever(),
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


def parse_sse(text):
    events = []
    for block in text.strip().split("\n\n"):
        ev, data = block.split("\n", 1)
        events.append((ev.removeprefix("event: "), json.loads(data.removeprefix("data: "))))
    return events


def test_health_ok_without_backend(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "version": "0.1.0", "retriever_ready": False}


def test_endpoints_503_when_not_ready(client):
    assert client.post("/retrieve", json={"question": "q"}).status_code == 503
    assert client.post("/answer", json={"question": "q"}).status_code == 503
    assert client.post("/answer/stream", json={"question": "q"}).status_code == 503


def test_validation(client):
    assert client.post("/retrieve", json={"question": ""}).status_code == 422
    assert client.post("/retrieve", json={"question": "q", "mode": "nope"}).status_code == 422
    assert client.post("/retrieve", json={"question": "q", "top_k": 51}).status_code == 422


def test_retrieve_and_answer_ready(client):
    client.app.state.runtime = fake_runtime()
    assert client.get("/health").json()["retriever_ready"] is True
    r = client.post("/retrieve", json={"question": "q", "top_k": 1}).json()
    assert r["results"][0]["rank"] == 1 and len(r["results"]) == 1
    a = client.post("/answer", json={"question": "q"}).json()
    assert a["is_answerable"] is True
    assert [c["section"] for c in a["citations"]] == ["1077"]
    assert a["dropped_citations"] == ["999"]
    assert a["model"] == "fake-model"


def test_answer_stream_tokens_accumulate_and_result_last(client):
    client.app.state.runtime = fake_runtime()
    r = client.post("/answer/stream", json={"question": "คำถาม"})
    assert r.headers["content-type"].startswith("text/event-stream")
    events = parse_sse(r.text)
    names = [e for e, _ in events]
    assert names[:3] == ["status", "citations_candidates", "status"]
    assert names[-1] == "result" and names.count("result") == 1
    tokens = [d["delta"] for e, d in events if e == "token"]
    assert len(tokens) > 1
    final = events[-1][1]
    assert "".join(tokens) == final["answer"] == "ตอบตามมาตรา 1077 ครับ"
    assert final["dropped_citations"] == ["999"]


def test_answer_stream_error_event(client):
    rt = fake_runtime()
    rt.chain = build_chain(GenericFakeChatModel(messages=iter([AIMessage(content="not json")])))
    client.app.state.runtime = rt
    events = parse_sse(client.post("/answer/stream", json={"question": "q"}).text)
    assert events[-1][0] == "error"
    assert "result" not in [e for e, _ in events]
