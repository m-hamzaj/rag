"""rag/api.py -- offline like every other test here: ask() and count_chunks()
are monkeypatched, so no Chroma server, corpus, or Groq key is needed."""

import httpx
from fastapi.testclient import TestClient

from rag import api

client = TestClient(api.app)

_ANSWER = {
    "answer": "Harden them off over 4-6 weeks [1].",
    "citations": [{"title": "Seedlings", "url": "https://x/1"}],
    "usage": {"prompt_tokens": 100, "completion_tokens": 20},
}


def test_health_is_ok_without_touching_the_database(monkeypatch):
    def boom():
        raise AssertionError("health must not call Chroma")

    monkeypatch.setattr(api, "count_chunks", boom)
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_ready_reports_chunk_count(monkeypatch):
    monkeypatch.setattr(api, "count_chunks", lambda: 1485)
    response = client.get("/ready")
    assert response.status_code == 200
    assert response.json() == {"status": "ready", "chunks": 1485}


def test_ready_is_503_when_the_collection_is_empty(monkeypatch):
    monkeypatch.setattr(api, "count_chunks", lambda: 0)
    assert client.get("/ready").status_code == 503


def test_ready_is_503_when_chroma_is_unreachable(monkeypatch):
    def unreachable():
        raise ConnectionError("no server")

    monkeypatch.setattr(api, "count_chunks", unreachable)
    response = client.get("/ready")
    assert response.status_code == 503
    assert "ConnectionError" in response.json()["detail"]


def test_ask_returns_answer_citations_and_usage(monkeypatch):
    seen = []
    monkeypatch.setattr(api, "ask", lambda q: seen.append(q) or _ANSWER)

    response = client.post("/ask", json={"question": "  when do I harden off seedlings?  "})

    assert response.status_code == 200
    assert response.json() == {**_ANSWER, "refused": False}
    assert seen == ["when do I harden off seedlings?"]  # trimmed before reaching ask()


def test_ask_marks_refusals_explicitly(monkeypatch):
    refusal = {"answer": "I don't know.", "citations": [], "usage": {"prompt_tokens": 0, "completion_tokens": 0}}
    monkeypatch.setattr(api, "ask", lambda q: refusal)

    body = client.post("/ask", json={"question": "who won F1 this year?"}).json()

    assert body["refused"] is True
    assert body["citations"] == []


def test_ask_rejects_blank_and_oversized_questions_without_calling_the_pipeline(monkeypatch):
    called = []
    monkeypatch.setattr(api, "ask", lambda q: called.append(q))

    assert client.post("/ask", json={"question": ""}).status_code == 422
    assert client.post("/ask", json={"question": "   "}).status_code == 422
    assert client.post("/ask", json={"question": "x" * 501}).status_code == 422
    assert client.post("/ask", json={}).status_code == 422
    assert called == []


def test_ask_is_503_when_the_server_has_no_groq_key(monkeypatch):
    def no_key(q):
        raise RuntimeError("GROQ_API_KEY is not set")

    monkeypatch.setattr(api, "ask", no_key)
    response = client.post("/ask", json={"question": "anything"})
    assert response.status_code == 503
    assert response.json()["detail"] == "GROQ_API_KEY is not set"


def test_rate_limit_blocks_a_client_after_the_limit_but_not_others(monkeypatch):
    monkeypatch.setattr(api, "RATE_LIMIT_PER_MINUTE", 2)
    monkeypatch.setattr(api, "_recent", {})
    monkeypatch.setattr(api, "ask", lambda q: _ANSWER)
    a = {"x-forwarded-for": "1.1.1.1"}
    b = {"x-forwarded-for": "2.2.2.2, 10.0.0.1"}

    assert client.post("/ask", json={"question": "q"}, headers=a).status_code == 200
    assert client.post("/ask", json={"question": "q"}, headers=a).status_code == 200
    blocked = client.post("/ask", json={"question": "q"}, headers=a)
    assert blocked.status_code == 429
    assert "Retry-After" in blocked.headers
    assert client.post("/ask", json={"question": "q"}, headers=b).status_code == 200


def test_rate_limit_is_off_by_default(monkeypatch):
    monkeypatch.setattr(api, "RATE_LIMIT_PER_MINUTE", 0)
    monkeypatch.setattr(api, "ask", lambda q: _ANSWER)
    for _ in range(20):
        assert client.post("/ask", json={"question": "q"}).status_code == 200


def test_invalid_questions_do_not_use_up_the_rate_limit(monkeypatch):
    monkeypatch.setattr(api, "RATE_LIMIT_PER_MINUTE", 1)
    monkeypatch.setattr(api, "_recent", {})
    monkeypatch.setattr(api, "ask", lambda q: _ANSWER)
    h = {"x-forwarded-for": "3.3.3.3"}
    assert client.post("/ask", json={"question": "  "}, headers=h).status_code == 422
    assert client.post("/ask", json={"question": "real"}, headers=h).status_code == 200


def test_ask_is_503_with_retry_after_when_groq_rate_limits(monkeypatch):
    def throttled(q):
        req = httpx.Request("POST", "https://api.groq.com/x")
        raise httpx.HTTPStatusError("429", request=req, response=httpx.Response(429, request=req))

    monkeypatch.setattr(api, "ask", throttled)
    response = client.post("/ask", json={"question": "anything"})
    assert response.status_code == 503
    assert response.headers["Retry-After"] == "30"
    assert "busy" in response.json()["detail"]


def test_ask_is_502_when_groq_returns_another_error(monkeypatch):
    def server_error(q):
        req = httpx.Request("POST", "https://api.groq.com/x")
        raise httpx.HTTPStatusError("500", request=req, response=httpx.Response(500, request=req))

    monkeypatch.setattr(api, "ask", server_error)
    response = client.post("/ask", json={"question": "anything"})
    assert response.status_code == 502
    assert response.json()["detail"] == "Language model request failed: HTTP 500"


def test_ask_is_502_when_groq_fails(monkeypatch):
    def groq_down(q):
        raise httpx.ConnectError("groq unreachable")

    monkeypatch.setattr(api, "ask", groq_down)
    assert client.post("/ask", json={"question": "anything"}).status_code == 502
