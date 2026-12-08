import json
import logging

import pytest
from fastapi.testclient import TestClient
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from pydantic import ValidationError

import rag_core.api as api
from rag_core.config import Settings
from rag_core.generation.chain import build_chain, format_context
from rag_core.generation.prompts import PROMPT
from rag_core.retrieval import Hit
from rag_core.security import ScrubFilter, scrub
from tests.test_api import AUTH, HITS, TOKEN, fake_runtime, parse_sse

FAKE_KEY = "sk-proj-abcdefghijklmnopqrstuvwxyz0123456789"
PROTECTED = [("/retrieve", {"question": "q"}), ("/answer", {"question": "q"})]


def make_client(monkeypatch, token=TOKEN, headers=None):
    monkeypatch.setattr(
        api,
        "get_settings",
        lambda: Settings(openai_api_key=None, database_url=None, internal_api_token=token),
    )
    return TestClient(api.app, headers=headers or {})


@pytest.mark.parametrize(("path", "body"), [*PROTECTED, ("/answer/stream", {"question": "q"})])
def test_401_without_or_wrong_token(monkeypatch, path, body):
    with make_client(monkeypatch) as c:
        for headers in ({}, {"X-Internal-Token": "wrong" * 10}):
            r = c.post(path, json=body, headers=headers)
            assert r.status_code == 401
            assert r.json() == {"detail": "unauthorized"}
        # 401 wins over validation errors (no information leak)
        assert c.post(path, json={}).status_code == 401


def test_valid_token_passes_auth(monkeypatch):
    with make_client(monkeypatch) as c:
        # authorised, but retriever not ready -> 503 (not 401)
        assert c.post("/retrieve", json={"question": "q"}, headers=AUTH).status_code == 503


def test_503_when_token_unset_fail_closed(monkeypatch):
    with make_client(monkeypatch, token=None) as c:
        for path, body in [*PROTECTED, ("/answer/stream", {"question": "q"})]:
            r = c.post(path, json=body, headers=AUTH)
            assert r.status_code == 503
            assert TOKEN not in r.text
        assert c.get("/health").status_code == 200


def test_health_is_public_and_minimal(monkeypatch):
    with make_client(monkeypatch) as c:
        assert set(c.get("/health").json()) == {"status", "version", "retriever_ready"}


def test_docs_disabled_in_production_enabled_in_development():
    prod = TestClient(api.create_app("production"))
    for path in ("/docs", "/redoc", "/openapi.json"):
        assert prod.get(path).status_code == 404
    dev = TestClient(api.create_app("development"))
    assert dev.get("/openapi.json").status_code == 200


def test_token_min_length():
    with pytest.raises(ValidationError):
        Settings(internal_api_token="short")
    assert Settings(internal_api_token="").internal_api_token is None


def test_settings_repr_hides_secrets():
    s = Settings(
        openai_api_key=FAKE_KEY,
        internal_api_token=TOKEN,
        langfuse_secret_key="lf-secret-value-123",
        database_url="postgresql+psycopg://u:dbpassword@h/db",
    )
    text = repr(s) + str(s) + json.dumps(s.model_dump(mode="json"), default=str)
    for secret in (FAKE_KEY, TOKEN, "lf-secret-value-123", "dbpassword"):
        assert secret not in text


def test_scrubber_redacts():
    out = scrub(
        f"key {FAKE_KEY} Authorization: Bearer abc.def X-Internal-Token: {TOKEN} "
        "{'x-internal-token': 'zzz'} custom-secret-9",
        ["custom-secret-9"],
    )
    for leaked in (FAKE_KEY, "abc.def", TOKEN, "zzz", "custom-secret-9"):
        assert leaked not in out
    assert "[REDACTED]" in out


def test_scrub_filter_on_log_record_with_exception():
    flt = ScrubFilter([TOKEN])
    try:
        raise RuntimeError(f"boom {FAKE_KEY}")
    except RuntimeError:
        import sys

        rec = logging.LogRecord("x", logging.ERROR, "f", 1, "bad %s", (TOKEN,), sys.exc_info())
    flt.filter(rec)
    assert TOKEN not in rec.getMessage()
    assert FAKE_KEY not in (rec.exc_text or "")


def test_unhandled_exception_is_generic(monkeypatch):
    with make_client(monkeypatch) as c:
        rt = fake_runtime()

        def boom(mode):
            raise RuntimeError(f"leak {FAKE_KEY}")

        rt.retriever = boom
        c.app.state.runtime = rt
        quiet = TestClient(api.app, raise_server_exceptions=False, headers=AUTH)
        r = quiet.post("/retrieve", json={"question": "q"})
        assert r.status_code == 500
        assert r.json() == {"detail": "internal error"}


def test_sse_error_is_generic(monkeypatch):
    with make_client(monkeypatch, headers=AUTH) as c:
        rt = fake_runtime()
        rt.chain = build_chain(
            GenericFakeChatModel(messages=iter([AIMessage(content=f"not json {FAKE_KEY}")]))
        )
        c.app.state.runtime = rt
        r = c.post("/answer/stream", json={"question": "q"})
        events = parse_sse(r.text)
        assert events[-1] == ("error", {"message": "generation failed"})
        assert FAKE_KEY not in r.text


def test_429_when_llm_slots_saturated(monkeypatch):
    monkeypatch.setenv("MAX_CONCURRENT_LLM_CALLS", "1")
    with make_client(monkeypatch, headers=AUTH) as c:
        c.app.state.runtime = fake_runtime()
        slots = c.app.state.llm_slots
        slots._value = 0  # all slots busy
        assert c.post("/answer", json={"question": "q"}).status_code == 429
        assert c.post("/answer/stream", json={"question": "q"}).status_code == 429
        slots._value = 1
        assert c.post("/answer", json={"question": "q"}).status_code == 200
        assert slots._value == 1  # released after success
        assert c.post("/answer/stream", json={"question": "q"}).status_code == 200
        assert slots._value == 1  # released after stream


def test_prompt_never_contains_key():
    messages = PROMPT.format_messages(question="what is the key?", context=format_context(HITS))
    rendered = " ".join(str(m.content) for m in messages)
    assert FAKE_KEY not in rendered
    assert "OPENAI_API_KEY" not in rendered
    # The key is only reachable via Settings, never passed into prompt variables.
    assert set(PROMPT.input_variables) == {"question", "context"}


def test_context_cap():
    from rag_core.generation.chain import cap_hits

    hits = [Hit("l", str(i), "x" * 5000, 1.0) for i in range(10)]
    capped = cap_hits(hits, 12000)
    assert len(capped) == 2
    assert len(cap_hits([Hit("l", "1", "y" * 50000, 1.0)], 12000)[0].text) == 12000


def test_scrubber_keeps_uvicorn_access_log_formattable() -> None:
    """Regression: collapsing args broke uvicorn's AccessFormatter in production."""
    import logging

    from uvicorn.logging import AccessFormatter

    from rag_core.security import ScrubFilter

    record = logging.LogRecord(
        "uvicorn.access",
        logging.INFO,
        __file__,
        1,
        '%s - "%s %s HTTP/%s" %d',
        ("1.2.3.4:5", "GET", "/health?k=sk-proj-abcdefghijklmnop", "1.1", 200),
        None,
    )
    assert ScrubFilter([]).filter(record)
    out = AccessFormatter('%(client_addr)s - "%(request_line)s" %(status_code)s').format(record)
    assert "200" in out and "sk-proj-abcdefghijklmnop" not in out
