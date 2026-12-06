import os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pytest
import orchestrator as o
from fastapi.testclient import TestClient


@pytest.fixture(autouse=True)
def env(monkeypatch):
    monkeypatch.setenv("DATABRICKS_HOST", "dbx.example.com")
    monkeypatch.setenv("DATABRICKS_TOKEN", "tok")
    for k in ("GROQ_API_KEY", "OPENROUTER_API_KEY", "VINCENT_API_KEY"):
        monkeypatch.delenv(k, raising=False)


def fake(responses, calls):
    def _post(url, headers, payload, timeout):
        calls.append((url, headers, payload))
        r = responses(url, payload)
        if isinstance(r, Exception):
            raise r
        return {"choices": [{"message": {"content": r}}]}
    return _post


def test_normalize_content():
    assert o.normalize_content("hi") == "hi"
    assert o.normalize_content([{"type": "reasoning", "summary": "x"}, {"type": "text", "text": "ok"}]) == "ok"
    assert o.normalize_content(None) == ""


def test_url_auth_and_min_tokens(monkeypatch):
    calls = []
    monkeypatch.setattr(o, "_http_post", fake(lambda u, p: "answer", calls))
    o.call_model("code_xl", [{"role": "user", "content": "x"}], max_tokens=10)
    url, headers, payload = calls[0]
    assert url == "https://dbx.example.com/serving-endpoints/databricks-qwen35-122b-a10b/invocations"
    assert headers["Authorization"] == "Bearer tok"
    assert payload["max_tokens"] == 1536
    o.call_model("swift_20", [], max_tokens=10)
    assert calls[1][2]["max_tokens"] == 256
    o.call_model("think_xl", [], max_tokens=10)
    assert calls[2][2]["max_tokens"] == 512


def test_empty_string_falls_back(monkeypatch):
    calls = []
    def resp(url, p):
        return "" if "qwen35" in url else ("final" if "qwen3-next" in url else "x")
    monkeypatch.setattr(o, "_http_post", fake(resp, calls))
    r = o.chat("write a python function", model="auto")
    assert r["reply"] == "final" and r["model"] == "code_pro"
    assert r["attempts"][0]["model"] == "code_xl"


def test_exclude_and_manual(monkeypatch):
    calls = []
    monkeypatch.setattr(o, "_http_post", fake(lambda u, p: "ok", calls))
    r = o.chat("hello there friend, how is the weather today? tell me a long story about it please ok", exclude_models=["core_70"])
    assert r["model"] != "core_70"
    r = o.chat("hi", model="lite_8")
    assert r["model"] == "lite_8"
    with pytest.raises(ValueError):
        o.chat("hi", model="nope")


def test_all_fail(monkeypatch):
    monkeypatch.setattr(o, "_http_post", fake(lambda u, p: o.ModelError("HTTP 500"), []))
    with pytest.raises(o.ModelError):
        o.chat("hi")


def test_keyword_and_ai_classification(monkeypatch):
    assert o.keyword_task("please summarize this article") == "summarization"
    assert o.keyword_task("fix this python bug") == "coding"
    assert o.keyword_task("hi") == "fast_chat"
    monkeypatch.setattr(o, "_http_post", fake(lambda u, p: "coding", []))
    assert o.classify_intent("what is the weather") == "coding"
    monkeypatch.setattr(o, "_http_post", fake(lambda u, p: o.ModelError("x"), []))
    assert o.classify_intent("summarize this") == "summarization"


def test_verify_fix_and_identity(monkeypatch):
    def resp(url, p):
        if "maverick" in url:
            return "corrected"
        return "draft"
    monkeypatch.setattr(o, "_http_post", fake(resp, []))
    r = o.chat("what is 2+2? explain step by step", verify=True)
    assert r["reply"] == "corrected" and r["verified"]
    assert "Vincent" in o.scrub_identity("I am Qwen, made by Alibaba")
    assert "Qwen" not in o.scrub_identity("I'm Qwen3")


def test_external_providers(monkeypatch):
    monkeypatch.delenv("DATABRICKS_HOST")
    monkeypatch.setenv("GROQ_API_KEY", "g")
    calls = []
    monkeypatch.setattr(o, "_http_post", fake(lambda u, p: "hey", calls))
    r = o.chat("hello")
    assert r["model"] == "ext_groq" and calls[0][0].startswith("https://api.groq.com")


def test_api(monkeypatch):
    from api.index import app
    c = TestClient(app)
    monkeypatch.setattr(o, "_http_post", fake(lambda u, p: "pong", []))
    assert c.get("/health").json()["status"] == "ok"
    assert "Vincent" in c.get("/").text
    r = c.post("/api/chat", json={"message": "hi", "history": [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}]})
    assert r.status_code == 200 and r.json()["reply"] == "pong"
    assert c.post("/api/chat", json={"message": "hi", "model": "bogus"}).status_code == 400
    assert any(m["id"] == "code_xl" for m in c.get("/api/models").json()["models"])
    r = c.post("/v1/chat/completions", json={"model": "vincent", "messages": [{"role": "system", "content": "be brief"}, {"role": "user", "content": "hi"}]})
    assert r.json()["choices"][0]["message"]["content"] == "pong"
    r = c.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "hi"}], "stream": True})
    assert "[DONE]" in r.text
    assert c.options("/api/chat", headers={"Origin": "chrome-extension://abc", "Access-Control-Request-Method": "POST"}).headers["access-control-allow-origin"] == "*"


def test_auth(monkeypatch):
    from api.index import app
    monkeypatch.setenv("VINCENT_API_KEY", "secret")
    monkeypatch.setattr(o, "_http_post", fake(lambda u, p: "pong", []))
    c = TestClient(app)
    assert c.post("/api/chat", json={"message": "hi"}).status_code == 401
    assert c.post("/api/chat", json={"message": "hi"}, headers={"X-Vincent-Key": "secret"}).status_code == 200
    assert c.post("/api/chat", json={"message": "hi"}, headers={"Authorization": "Bearer secret"}).status_code == 200
    assert c.get("/health").status_code == 200
