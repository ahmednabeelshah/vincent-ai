import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pytest
import orchestrator as o
from orchestrator import find_stubs
from fastapi.testclient import TestClient


@pytest.fixture(autouse=True)
def env(monkeypatch):
    monkeypatch.setenv("DATABRICKS_HOST", "dbx.example.com")
    monkeypatch.setenv("DATABRICKS_TOKEN", "tok")
    monkeypatch.setenv("GEMINI_API_KEY", "gk")
    monkeypatch.setenv("OPENROUTER_API_KEY", "ok")
    monkeypatch.delenv("VINCENT_API_KEY", raising=False)


def fake(responder, calls):
    def _post(url, headers, payload, timeout):
        calls.append((url, headers, payload))
        r = responder(url, payload)
        if isinstance(r, Exception):
            raise r
        return {"choices": [{"message": {"content": r}}]}
    return _post


def who(url, payload):  # which registry key does this call target?
    for k, s in o.REGISTRY.items():
        if s["id"] in url or s["id"] == payload.get("model"):
            return k


def test_normalize_content():
    assert o.normalize_content([{"type": "reasoning", "summary": "x"}, {"type": "text", "text": "ok"}]) == "ok"
    assert o.normalize_content(None) == ""


def test_registry_urls_and_params(monkeypatch):
    calls = []
    monkeypatch.setattr(o, "_http_post", fake(lambda u, p: "a", calls))
    o.call_model("qwen35", [], max_tokens=10)
    o.call_model("gpt_20b", [], max_tokens=10)
    o.call_model("gemini_pro", [], max_tokens=100)
    o.call_model("or_r1", [], max_tokens=100)
    assert calls[0][0] == "https://dbx.example.com/serving-endpoints/databricks-qwen35-122b-a10b/invocations"
    assert calls[0][1]["Authorization"] == "Bearer tok" and calls[0][2]["max_tokens"] == 1536
    assert calls[1][2]["max_tokens"] == 256
    assert calls[2][0] == "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
    assert calls[2][2]["model"] == "gemini-2.5-pro" and calls[2][1]["Authorization"] == "Bearer gk"
    assert calls[3][0] == "https://openrouter.ai/api/v1/chat/completions" and calls[3][2]["model"] == "deepseek/deepseek-r1:free"
    assert len(o.REGISTRY) == 12 and sum(s["provider"] == "databricks" for s in o.REGISTRY.values()) == 8


def test_availability(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY"); monkeypatch.delenv("OPENROUTER_API_KEY")
    assert not o.is_available("gemini_pro") and not o.is_available("or_r1") and o.is_available("llama4")
    monkeypatch.delenv("DATABRICKS_TOKEN")
    assert o.available_models() == []


@pytest.mark.parametrize("msg,task", [
    ("hi there", "fast_chat"),
    ("Write a Solidity smart contract for a staking pool", "pro_code"),
    ("Build a crypto trading bot with ccxt and backtesting", "pro_code"),
    ("Design the system architecture for a microservices platform", "pro_code"),
    ("fix this python bug: def f(x): return x +", "coding"),
    ("Prove that sqrt(2) is irrational, step by step", "reasoning"),
    ("Please summarize this article in 3 bullet points", "summarization"),
    ("Tell me about the history of the Roman empire and its major emperors across the centuries, including how they governed provinces and handled succession crises over time.", "general"),
])
def test_local_router(msg, task):
    assert o.classify_intent(msg) == task


def test_router_is_fast_and_makes_no_http(monkeypatch):
    monkeypatch.setattr(o, "_http_post", lambda *a, **k: pytest.fail("network used"))
    t = time.perf_counter()
    for _ in range(200):
        o.classify_intent("Write a full trading bot script with architecture " * 20)
    assert (time.perf_counter() - t) / 200 < 0.001


def test_task_params(monkeypatch):
    calls = []
    monkeypatch.setattr(o, "_http_post", fake(lambda u, p: "ok", calls))
    o.chat("fix this python bug: def f(x): return x +")
    assert calls[0][2]["temperature"] == 0.1 and calls[0][2]["max_tokens"] == 8192
    calls.clear()
    r = o.chat("hello")
    assert r["task"] == "fast_chat" and r["model"] == "gemini_flash"
    assert calls[0][2]["temperature"] == 0.5 and calls[0][2]["max_tokens"] == 1024


def test_empty_string_falls_back(monkeypatch):
    monkeypatch.setattr(o, "_http_post", fake(lambda u, p: "" if who(u, p) == "qwen35" else "final", []))
    r = o.chat("fix this python bug in my function", model="auto")
    assert r["reply"] == "final" and r["model"] == "qwen3" and r["attempts"][0]["model"] == "qwen35"


def test_exclude_manual_and_failure(monkeypatch):
    monkeypatch.setattr(o, "_http_post", fake(lambda u, p: "ok", []))
    assert o.chat("hello", exclude_models=["gemini_flash"])["model"] == "gpt_20b"
    assert o.chat("hi", model="llama_8b")["model"] == "llama_8b"
    with pytest.raises(ValueError):
        o.chat("hi", model="nope")
    monkeypatch.setattr(o, "_http_post", fake(lambda u, p: o.ModelError("HTTP 500"), []))
    with pytest.raises(o.ModelError):
        o.chat("hi")


GOOD = "```python\nimport logging\n\ndef main() -> None:\n    logging.info('ok')\n\nif __name__ == '__main__':\n    main()\n```"


def test_pipeline_pass_returns_draft(monkeypatch):
    calls = []
    def resp(u, p):
        k = who(u, p)
        return {"gemini_pro": '{"classes": []}', "qwen35": GOOD, "llama4": "VERDICT: PASS"}.get(k, "x")
    monkeypatch.setattr(o, "_http_post", fake(resp, calls))
    r = o.chat("Build a crypto trading bot with ccxt")
    assert [s["stage"] for s in r["pipeline"]] == ["architect", "coder", "auditor"]
    assert r["models_used"] == ["gemini_pro", "qwen35", "llama4"]
    assert r["reply"] == GOOD and r["frontier"] and r["degraded"] is False and r["intent"] == "pro_code"
    assert set(r["stage_timings_ms"]) >= {"intent", "architect", "coder", "auditor", "total"}
    for _, _, payload in calls:
        assert "You are Vincent" in payload["messages"][0]["content"]
    arch, coder, audit = [c[2] for c in calls]
    assert arch["max_tokens"] == 1024 and arch.get("reasoning_effort") == "low"
    assert coder["max_tokens"] == 8192 and "NEVER write placeholder" in coder["messages"][-1]["content"]
    assert '{"classes"' in coder["messages"][-1]["content"]
    assert "NEVER write placeholder" in audit["messages"][-1]["content"]


def test_pipeline_fail_rewrites_and_stubs_forced(monkeypatch):
    stub = "```python\ndef run():\n    # TODO: implement\n    pass\n```"
    fixed = "```python\ndef run() -> int:\n    return 1\n\n" + "# padding\n" * 3 + "```"
    calls = []
    def resp(u, p):
        k = who(u, p)
        return {"gemini_pro": "bp", "qwen35": stub, "llama4": "VERDICT: FAIL\n" + fixed}.get(k, "x")
    monkeypatch.setattr(o, "_http_post", fake(resp, calls))
    r = o.chat("Write a solidity smart contract")
    assert r["reply"] == fixed and r["degraded"] is False
    assert "STUBS DETECTED" in calls[2][2]["messages"][-1]["content"]


def test_auditor_pass_despite_stubs_falls_to_next(monkeypatch):
    stub = "```python\ndef run():\n    pass\n```"
    fixed = "```python\ndef run() -> int:\n    return 1  # complete\n```"
    def resp(u, p):
        k = who(u, p)
        return {"gemini_pro": "bp", "qwen35": stub, "llama4": "VERDICT: PASS",
                "gemini_flash": "VERDICT: FAIL\n" + fixed}.get(k, "x")
    monkeypatch.setattr(o, "_http_post", fake(resp, []))
    r = o.chat("Write a solidity smart contract")
    assert r["reply"] == fixed and r["models_used"][-1] == "gemini_flash"
    assert r["degraded"] and any("auditor fallback" in x for x in r["degraded_reasons"])


def test_pipeline_fallbacks_and_degraded(monkeypatch):
    def resp(u, p):
        k = who(u, p)
        if k in ("gemini_pro", "qwen35", "llama4"):
            return o.ModelError("HTTP 429")
        return {"or_r1": "bp", "or_coder": GOOD}.get(k, "VERDICT: PASS")
    monkeypatch.setattr(o, "_http_post", fake(resp, []))
    r = o.chat("hello", frontier_mode=True)
    assert r["models_used"] == ["or_r1", "or_coder", "gemini_flash"]
    assert r["degraded"] and r["reply"] == GOOD
    assert o.chat("hello", model="llama_8b", frontier_mode=True)["frontier"] is False


def test_pipeline_audit_failure_returns_draft_degraded(monkeypatch):
    def resp(u, p):
        return o.ModelError("x") if who(u, p) in ("llama4", "gemini_flash") else GOOD
    monkeypatch.setattr(o, "_http_post", fake(resp, []))
    r = o.chat("smart contract in solidity")
    assert r["reply"] == GOOD and r["degraded"] and "audit skipped" in r["degraded_reasons"]


def test_deepen(monkeypatch):
    calls = []
    monkeypatch.setattr(o, "_http_post", fake(lambda u, p: "VERDICT: PASS" if who(u, p) == "llama4" else GOOD, calls))
    hist = [{"role": "user", "content": "write a bot"}, {"role": "assistant", "content": "def bot():\n    pass"}]
    r = o.chat("make it production grade", history=hist, deepen=True)
    assert r["intent"] == "deepen" and r["models_used"] == ["qwen35", "llama4"]
    body = calls[0][2]["messages"][-1]["content"]
    assert "write a bot" in body and "def bot()" in body and "expand ALL logic" in body
    with pytest.raises(ValueError):
        o.chat("x", history=[], deepen=True)


def test_max_tokens_and_clamp(monkeypatch):
    calls = []
    monkeypatch.setattr(o, "_http_post", fake(lambda u, p: "ok", calls))
    o.chat("fix this python bug in my function")
    assert calls[0][2]["max_tokens"] == 8192
    o.call_model("llama_70b", [], max_tokens=8192)
    assert calls[1][2]["max_tokens"] == 4096
    o.call_model("or_coder", [], max_tokens=8192)
    assert calls[2][2]["max_tokens"] == 8192


def test_find_stubs():
    assert find_stubs("```py\ndef f():\n    pass\n```")
    assert find_stubs("```py\nx = 1  # TODO later\n```")
    assert find_stubs("```py\nraise NotImplementedError\n```")
    assert not find_stubs("Just prose, we `pass` the test.\n```py\ndef f() -> int:\n    return 1\n```")


def test_single_path_degraded_and_trace(monkeypatch):
    monkeypatch.setattr(o, "_http_post", fake(lambda u, p: o.ModelError("HTTP 500") if who(u, p) == "gemini_flash" else "ok", []))
    r = o.chat("hello")
    assert r["model"] == "gpt_20b" and r["degraded"] and r["models_used"] == ["gpt_20b"]
    assert "generate" in r["stage_timings_ms"]


def test_verify_and_scrub(monkeypatch):
    monkeypatch.setattr(o, "_http_post", fake(lambda u, p: "corrected" if who(u, p) == "llama4" else "draft", []))
    r = o.chat("explain why the sky is blue, step by step", verify=True)
    assert r["reply"] == "corrected" and r["verified"]
    assert o.scrub_identity("I am Qwen, made by Alibaba") == "I'm Vincent, an independent AI assistant"
    assert "Qwen" not in o.scrub_identity("I'm Qwen3")
    assert "I am a large language model trained by Google" not in o.scrub_identity("I am a large language model trained by Google.")
    code = "```py\nclient = GPT('x')  # I am Llama\n```"
    assert o.scrub_identity(code) == code
    assert o.scrub_identity("Google built a search engine") == "Google built a search engine"


def test_api(monkeypatch):
    from api.index import app
    c = TestClient(app)
    monkeypatch.setattr(o, "_http_post", fake(lambda u, p: "pong", []))
    assert c.get("/health").json()["status"] == "ok"
    html = c.get("/").text
    assert "Fast" in html and "vincent_api_key" in html and "Make Production-Grade" in html
    r = c.post("/api/chat", json={"message": "hi", "history": [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}]})
    assert r.status_code == 200 and r.json()["reply"] == "pong"
    r = c.post("/api/chat", json={"message": "hi", "frontier_mode": True})
    j = r.json()
    assert j["frontier"] is True and "stage_timings_ms" in j and "degraded" in j and j["models_used"] and j["intent"]
    assert c.post("/api/chat", json={"message": "x", "deepen": True}).status_code == 400
    assert c.post("/api/chat", json={"message": "hi", "model": "bogus"}).status_code == 400
    ids = [m["id"] for m in c.get("/api/models").json()["models"]]
    assert "qwen35" in ids and "gemini_pro" in ids and "or_coder" in ids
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
