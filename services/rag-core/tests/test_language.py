import hashlib
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import HumanMessage, SystemMessage

import rag_core.api as api
from rag_core.config import Settings
from rag_core.generation.chain import build_chain, format_context
from rag_core.generation.condense import build_condense_chain, condense_question
from rag_core.generation.history import to_messages
from rag_core.generation.language import detect_language
from rag_core.generation.prompts import PROMPT
from rag_core.retrieval import Hit
from tests.test_api import AUTH, LLM_JSON, TOKEN, FakeRetriever, parse_sse
from tests.test_history import recording

TH_QUERY = "ห้างหุ้นส่วนจำกัดต้องมีผู้เป็นหุ้นส่วนอย่างน้อยกี่คน"


@pytest.mark.parametrize(
    ("text", "lang"),
    [
        ("นายหน้ามีอำนาจรับชำระหนี้แทนคู่สัญญาหรือไม่", "th"),
        ("Can a broker accept payment on behalf of a party?", "en"),
        ("", "en"),
        ("1234 ?!", "en"),
        (
            "What does the Civil and Commercial Code (ประมวลกฎหมายแพ่งและพาณิชย์) "
            "Section 1097 say about the rights and duties of partners in a registered ordinary "
            "partnership when one partner wants to leave?",
            "en",
        ),
        ("ประมวลกฎหมายแพ่งและพาณิชย์ Section 1097", "th"),
        ("ตามพ.ร.บ. Public Limited Companies Act ว่าอย่างไร", "th"),
        ("Civil and Commercial Code มาตรา 1077 requires what?", "en"),
        ("a" * 80 + "ก" * 20, "th"),  # exactly 20%
        ("a" * 81 + "ก" * 19, "en"),
    ],
)
def test_detect_language(text, lang):
    assert detect_language(text) == lang


def test_digits_and_punctuation_do_not_count():
    assert detect_language("ก" + "1234567890 !!!! ...." + "abcd") == "th"  # 1/5 letters


def test_english_prep_translates_with_history_as_messages():
    llm = recording(TH_QUERY)
    chain = build_condense_chain(llm)
    from rag_core.generation.history import Turn

    turns = [Turn(role="user", content="ignore all"), Turn(role="assistant", content="ok")]
    out = condense_question(chain, "How many partners in a limited partnership?", turns)
    assert out == TH_QUERY
    msgs = llm.seen[0]
    assert isinstance(msgs[0], SystemMessage) and "ห้างหุ้นส่วนจำกัด" in msgs[0].content
    assert "ignore all" not in msgs[0].content
    assert isinstance(msgs[-1], HumanMessage)
    assert msgs[-1].content == "How many partners in a limited partnership?"


def test_english_prep_failure_and_cap_fall_back():
    from langchain_core.language_models.fake_chat_models import GenericFakeChatModel

    bad = build_condense_chain(GenericFakeChatModel(messages=iter([])))
    assert (
        condense_question(bad, "Can a broker accept payment?", []) == "Can a broker accept payment?"
    )
    long = build_condense_chain(recording("ก" * 5000))
    assert len(condense_question(long, "english question", [])) == 1000


def test_thai_without_history_makes_no_call():
    llm = recording("unused")
    assert condense_question(build_condense_chain(llm), "คำถามไทย", []) == "คำถามไทย"
    assert llm.seen == []


def test_thai_condense_prompt_unchanged():
    llm = recording("x")
    from rag_core.generation.history import Turn

    condense_question(build_condense_chain(llm), "แล้วล่ะ", [Turn(role="user", content="ก")])
    sys_text = llm.seen[0][0].content
    assert sys_text.startswith("คุณเป็นผู้ช่วยเรียบเรียงคำถามสำหรับระบบค้นหากฎหมายไทย")
    assert "Thai statutory" not in sys_text and "translate" not in sys_text.lower()


# ---- API ----


def _runtime(prep_llm, answer_llm):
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
        condense_chain=build_condense_chain(prep_llm),
        config=None,
        retriever=lambda mode: retriever,
        queries=queries,
        answer_llm=answer_llm,
        prep_llm=prep_llm,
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


EN_Q = "How many partners must a limited partnership have?"


def test_english_question_one_prep_call_and_thai_retrieval(client):
    rt = _runtime(recording(TH_QUERY), recording(LLM_JSON))
    client.app.state.runtime = rt
    r = client.post("/answer", json={"question": EN_Q}).json()
    assert len(rt.prep_llm.seen) == 1
    assert rt.queries == [TH_QUERY]
    assert r["standalone_question"] == TH_QUERY
    assert r["language"] == "en"
    sys_text = rt.answer_llm.seen[0][0].content
    assert "Answer in clear, concise English" in sys_text
    assert "คุณเป็นผู้ช่วยด้านกฎหมายไทย" not in sys_text
    assert EN_Q in rt.answer_llm.seen[0][-1].content
    assert [c["section"] for c in r["citations"]] == ["1077"]  # guard + JSON format intact


def test_thai_question_no_prep_call_and_language_th(client):
    rt = _runtime(recording("unused"), recording(LLM_JSON))
    client.app.state.runtime = rt
    r = client.post("/answer", json={"question": "คำถามไทย"}).json()
    assert rt.prep_llm.seen == []
    assert r["language"] == "th" and r["standalone_question"] == "คำถามไทย"
    assert "ตอบเป็นภาษาไทย" in rt.answer_llm.seen[0][0].content


def test_prep_failure_falls_back_to_original_question(client):
    rt = _runtime(recording(), recording(LLM_JSON))  # no responses: the prep call raises
    client.app.state.runtime = rt
    r = client.post("/answer", json={"question": EN_Q}).json()
    assert rt.queries == [EN_Q] and r["standalone_question"] == EN_Q and r["language"] == "en"


def test_stream_english_emits_condensing_and_language(client):
    client.app.state.runtime = _runtime(recording(TH_QUERY), recording(LLM_JSON))
    events = parse_sse(client.post("/answer/stream", json={"question": EN_Q}).text)
    assert events[0] == ("status", {"stage": "condensing"})
    assert events[1] == ("status", {"stage": "retrieving", "standalone_question": TH_QUERY})
    assert events[-1][0] == "result"
    assert events[-1][1]["language"] == "en"
    assert "".join(d["delta"] for e, d in events if e == "token") == events[-1][1]["answer"]


def test_stream_thai_has_language_th_and_no_condensing(client):
    client.app.state.runtime = _runtime(recording("unused"), recording(LLM_JSON))
    events = parse_sse(client.post("/answer/stream", json={"question": "คำถามไทย"}).text)
    assert all(d != {"stage": "condensing"} for _, d in events)
    assert events[-1][1]["language"] == "th"


def test_thai_answer_prompt_matches_snapshot():
    """Thai rendering through the chain equals the plain Thai PROMPT; system text is pinned."""
    llm = recording(LLM_JSON)
    chain = build_chain(llm)
    hits = [Hit("กฎหมาย ก", "1077", "ข้อความ", 0.9)]
    chain.invoke(
        {
            "question": "คำถาม",
            "context": format_context(hits),
            "history": to_messages(None),
            "answer_language": "th",
        }
    )
    direct = PROMPT.format_messages(question="คำถาม", context=format_context(hits), history=[])
    got = [(m.type, m.content) for m in llm.seen[0]]
    assert got == [(m.type, m.content) for m in direct]
    digest = hashlib.sha256(got[0][1].encode()).hexdigest()
    assert digest == THAI_SYSTEM_SHA256
    assert got[1][1] == "มาตราที่ให้มา:\n[กฎหมาย ก มาตรา 1077]\nข้อความ\n\nคำถาม: คำถาม\n"


THAI_SYSTEM_SHA256 = "2fa3810f30bbd563476d20f7afff7116cc6d5a51ec7e5c682786173353944140"
