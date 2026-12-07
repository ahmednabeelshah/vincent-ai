import pytest
from fastapi.testclient import TestClient

import orchestrator as o
from api import index as api
from vincent import http_auth


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.delenv("VINCENT_API_KEY", raising=False)
    monkeypatch.delenv("VINCENT_ALLOW_ANONYMOUS", raising=False)
    http_auth._fails.clear()


def test_fail_closed_without_key():
    c = TestClient(api.app)
    assert c.get("/api/models").status_code == 503
    assert c.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "hi"}]}).status_code == 503
    assert c.get("/health").status_code == 200                      # liveness stays open
    assert "VINCENT_API_KEY" in str(c.get("/health").json().get("warnings"))


def test_anonymous_requires_explicit_optin(monkeypatch):
    monkeypatch.setenv("VINCENT_ALLOW_ANONYMOUS", "1")
    assert TestClient(api.app).get("/api/models").status_code == 200


def test_key_required_and_bruteforce_throttled(monkeypatch):
    monkeypatch.setenv("VINCENT_API_KEY", "s3cret")
    c = TestClient(api.app)
    assert c.get("/api/models", headers={"X-Vincent-Key": "s3cret"}).status_code == 200
    assert c.get("/api/models", headers={"Authorization": "Bearer s3cret"}).status_code == 200
    for _ in range(http_auth.FAIL_LIMIT):
        assert c.get("/api/models", headers={"X-Vincent-Key": "bad"}).status_code == 401
    assert c.get("/api/models", headers={"X-Vincent-Key": "bad"}).status_code == 429
    assert c.get("/api/models", headers={"X-Vincent-Key": "s3cret"}).status_code == 429  # locked out for the window


def test_scrub_false_positives_fixed():
    for t in ["I am a Google engineer asking about Meta's API", "I'm building a Gemini client in python",
              "My name is Llama Rancher"]:
        assert o.scrub_identity(t) == t
    assert o.scrub_identity("I am Qwen, made by Alibaba").startswith("I'm Vincent")
    assert "Qwen" not in o.scrub_identity("I'm Qwen3")
    assert "Llama" not in o.scrub_identity("I am a Llama model")
    assert "GPT" not in o.scrub_identity("My name is GPT.")


def test_usage_accounting(monkeypatch):
    monkeypatch.setenv("DATABRICKS_HOST", "dbx.example.com")
    monkeypatch.setenv("DATABRICKS_TOKEN", "t")
    monkeypatch.setattr(o, "_http_post", lambda *a, **k: {
        "choices": [{"message": {"content": "hello there"}}], "usage": {"prompt_tokens": 11, "completion_tokens": 3}})
    r = o.chat("hi", autosave=False)
    assert r["usage"]["prompt_tokens"] == 11 and r["usage"]["completion_tokens"] == 3 and r["usage"]["total_tokens"] == 14
