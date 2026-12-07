import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pytest
import orchestrator as o
from orchestrator import find_stubs
import memory_store as ms
import json
from fastapi.testclient import TestClient


@pytest.fixture(autouse=True)
def env(monkeypatch, tmp_path):
    monkeypatch.setenv("VINCENT_MEMORY_PATH", str(tmp_path / "mem.jsonl"))
    monkeypatch.delenv("UPSTASH_REDIS_REST_URL", raising=False)
    monkeypatch.delenv("UPSTASH_REDIS_REST_TOKEN", raising=False)
    monkeypatch.setattr(o, "_EMBED_FAIL_UNTIL", 0.0)
    monkeypatch.setattr(o, "_COOLDOWN_UNTIL", {})
    real_call = o.call_model
    def tracking_call(key, *a, **k):          # gemini_pro/gemini_flash share a wire id: remember who is calling
        CUR[0] = key
        return real_call(key, *a, **k)
    monkeypatch.setattr(o, "call_model", tracking_call)
    monkeypatch.setenv("DATABRICKS_HOST", "dbx.example.com")
    monkeypatch.setenv("DATABRICKS_TOKEN", "tok")
    monkeypatch.setenv("GEMINI_API_KEY", "gk")
    monkeypatch.setenv("OPENROUTER_API_KEY", "ok")
    monkeypatch.delenv("VINCENT_API_KEY", raising=False)
    monkeypatch.setenv("VINCENT_ALLOW_ANONYMOUS", "1")  # legacy tests exercise the open (dev) mode


CUR = [None]


def fake(responder, calls):
    def _post(url, headers, payload, timeout):
        if "databricks-bge-large-en" in url:   # embeddings unavailable in these tests -> keyword fallback
            raise o.ModelError("HTTP 503")
        calls.append((url, headers, payload))
        r = responder(url, payload)
        if isinstance(r, Exception):
            raise r
        return {"choices": [{"message": {"content": r}}]}
    return _post


def who(url, payload):  # which registry key does this call target?
    if url.startswith("https://generativelanguage"):
        return CUR[0]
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
    assert calls[2][2]["model"] == "gemini-3.8-flash" and calls[2][1]["Authorization"] == "Bearer gk"
    assert calls[3][0] == "https://openrouter.ai/api/v1/chat/completions" and calls[3][2]["model"] == "openrouter/free"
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
        return {"gpt_120b": '{"classes": []}', "qwen3": GOOD, "llama4": "VERDICT: PASS"}.get(k, "x")
    monkeypatch.setattr(o, "_http_post", fake(resp, calls))
    r = o.chat("Build a crypto trading bot with ccxt")
    assert [s["stage"] for s in r["pipeline"]] == ["architect", "coder", "auditor"]
    assert r["models_used"] == ["gpt_120b", "qwen3", "llama4"]
    assert r["reply"] == GOOD and r["frontier"] and r["degraded"] is False and r["intent"] == "pro_code"
    assert set(r["stage_timings_ms"]) >= {"intent", "architect", "coder", "auditor", "total"}
    for _, _, payload in calls:
        assert "You are Vincent" in payload["messages"][0]["content"]
    arch, coder, audit = [c[2] for c in calls]
    assert arch["max_tokens"] == 1024 and "reasoning_effort" not in arch
    assert coder["max_tokens"] == 8192 and "NEVER write placeholder" in coder["messages"][-1]["content"]
    assert '{"classes"' in coder["messages"][-1]["content"]
    assert "NEVER write placeholder" in audit["messages"][-1]["content"]


def test_pipeline_fail_rewrites_and_stubs_forced(monkeypatch):
    stub = "```python\ndef run():\n    # TODO: implement\n    pass\n```"
    fixed = "```python\ndef run() -> int:\n    return 1\n\n" + "# padding\n" * 3 + "```"
    calls = []
    def resp(u, p):
        k = who(u, p)
        return {"gpt_120b": "bp", "qwen3": stub, "llama4": "VERDICT: FAIL\n" + fixed}.get(k, "x")
    monkeypatch.setattr(o, "_http_post", fake(resp, calls))
    r = o.chat("Write a solidity smart contract")
    assert r["reply"] == fixed and r["degraded"] is False
    assert "STUBS DETECTED" in calls[2][2]["messages"][-1]["content"]


def test_auditor_pass_despite_stubs_falls_to_next(monkeypatch):
    stub = "```python\ndef run():\n    pass\n```"
    fixed = "```python\ndef run() -> int:\n    return 1  # complete\n```"
    def resp(u, p):
        k = who(u, p)
        return {"gpt_120b": "bp", "qwen3": stub, "llama4": "VERDICT: PASS",
                "gemini_flash": "VERDICT: FAIL\n" + fixed}.get(k, "x")
    monkeypatch.setattr(o, "_http_post", fake(resp, []))
    r = o.chat("Write a solidity smart contract")
    assert r["reply"] == fixed and r["models_used"][-1] == "gemini_flash"
    assert r["degraded"] is False and "auditor: gemini_flash" in r["fallbacks"]   # clean fix by a fallback auditor


def test_valid_fallbacks_in_every_stage_are_not_degraded(monkeypatch):
    def resp(u, p):
        k = who(u, p)
        if k in ("gpt_120b", "gemini_pro", "qwen3", "qwen35", "llama4"):
            return o.ModelError("HTTP 429")
        return {"or_r1": "bp", "or_coder": GOOD}.get(k, "VERDICT: PASS")
    monkeypatch.setattr(o, "_http_post", fake(resp, []))
    r = o.chat("hello", frontier_mode=True)
    assert r["models_used"] == ["or_r1", "or_coder", "gemini_flash"] and r["reply"] == GOOD
    assert r["degraded"] is False and r["degraded_reasons"] == []
    assert r["fallbacks"] == ["architect: or_r1", "coder: or_coder", "auditor: gemini_flash"]
    assert o.chat("hello", model="llama_8b", frontier_mode=True)["frontier"] is False


def test_degraded_only_for_skipped_stage_failed_audit_or_stubs(monkeypatch):
    # architect skipped entirely -> degraded
    def no_architect(u, p):
        k = who(u, p)
        return o.ModelError("HTTP 500") if k in o.STAGE_SPEC and k != "gpt_120b" or (
            k == "gpt_120b" and "STAGE: ARCHITECT" in p["messages"][-1]["content"]) else (
            {"qwen3": GOOD, "llama4": "VERDICT: PASS"}.get(k, "x"))
    monkeypatch.setattr(o, "_http_post", fake(no_architect, []))
    r = o.chat("Build a crypto trading bot with ccxt")
    assert r["degraded"] and "architect skipped" in r["degraded_reasons"]
    # auditor fails -> degraded
    monkeypatch.setattr(o, "_http_post", fake(lambda u, p: o.ModelError("x") if who(u, p) in ("llama4", "gemini_flash") else
                                              ("bp" if "ARCHITECT" in p["messages"][-1]["content"] else GOOD), []))
    r = o.chat("Build a crypto trading bot with ccxt")
    assert r["degraded"] and "audit skipped" in r["degraded_reasons"]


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
    assert r["intent"] == "deepen" and r["models_used"] == ["qwen3", "llama4"]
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
    assert r["reply"] == "corrected" and r["verified"] is False
    assert r["verification"]["verdict"] == "fixed"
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


# ------------------------------------------------------------------ memory / embeddings
def vec_for(text):
    t = text.lower()
    if "trading bot" in t:
        return [1.0, 0.1, 0, 0, 0, 0, 0, 0]
    if "arbitrage" in t:
        return [0.95, 0.2, 0, 0, 0, 0, 0, 0]
    return [0, 0, 0, 0, 0, 0, 1.0, 0.3]


def mk_post(responder, embed_calls=None, embed_ok=True):
    """Chat calls go through `responder`; embedding calls return mocked vectors."""
    def _post(url, headers, payload, timeout):
        if "databricks-bge-large-en" in url:
            if embed_calls is not None:
                embed_calls.append((url, headers, payload))
            if not embed_ok:
                raise o.ModelError("HTTP 503")
            return {"data": [{"embedding": vec_for(payload["input"])}]}
        r = responder(url, payload)
        if isinstance(r, Exception):
            raise r
        return {"choices": [{"message": {"content": r}}]}
    return _post


def test_embed_text_contract(monkeypatch):
    calls = []
    monkeypatch.setattr(o, "_http_post", mk_post(lambda u, p: "x", calls))
    v = o.embed_text("a trading bot " + "z" * 5000)
    url, headers, payload = calls[0]
    assert url == "https://dbx.example.com/serving-endpoints/databricks-bge-large-en/invocations"
    assert headers["Authorization"] == "Bearer tok" and list(payload) == ["input"] and len(payload["input"]) == 2000
    assert v == vec_for("trading bot")
    assert o._extract_embedding({"predictions": [[0.1] * 10]}) == [0.1] * 10


def test_embed_failure_graceful_and_breaker(monkeypatch):
    calls = []
    monkeypatch.setattr(o, "_http_post", mk_post(lambda u, p: "x", calls, embed_ok=False))
    assert o.embed_text("hello") is None
    assert o.embed_text("hello") is None and len(calls) == 1   # circuit breaker skips the 2nd call
    monkeypatch.delenv("DATABRICKS_TOKEN")
    monkeypatch.setattr(o, "_EMBED_FAIL_UNTIL", 0.0)
    assert o.embed_text("hello") is None


def test_store_similarity_dedup_and_persistence(tmp_path):
    path = tmp_path / "s.jsonl"
    st = ms.LocalStore(path)
    a = ms.make_record("build a trading bot for binance", "code A" * 30, "pro_code", ["qwen35"], vec_for("trading bot"))
    b = ms.make_record("write a poem about the sea", "code B" * 30, "coding", ["qwen35"], vec_for("poem"))
    assert st.add(a) and st.add(b) and not st.add(a)
    hit = st.search(vec_for("arbitrage"), "arbitrage", k=2)          # cosine ~0.98 vs a, 0 vs b
    assert [h["id"] for h in hit] == [a["id"]] and hit[0]["method"] == "cosine" and hit[0]["score"] >= 0.8
    assert "embedding" not in hit[0]
    assert st.search(vec_for("zzz"), "zzz", k=2)[0]["id"] == b["id"] if ms.cosine(vec_for("zzz"), b["embedding"]) >= 0.8 else True
    st2 = ms.LocalStore(path)                                         # reload from JSONL
    assert st2.count() == 2
    # keyword fallback when no vectors are available
    kw = st2.search(None, "build a trading bot for binance exchange", k=2)
    assert kw and kw[0]["method"] == "keyword" and kw[0]["id"] == a["id"]
    assert st2.search(None, "totally unrelated gardening question", k=2) == []


def test_store_readonly_fs_stays_in_memory(tmp_path):
    blocker = tmp_path / "file"
    blocker.write_text("x")
    st = ms.LocalStore(blocker / "sub" / "x.jsonl")   # parent is a file -> mkdir fails
    assert st.add(ms.make_record("some instruction here", "o" * 120, "pro_code", []))
    assert st.count() == 1


def test_upstash_backend(monkeypatch):
    redis = []
    class Resp:
        def __init__(self, b): self.b = b
        def read(self): return json.dumps(self.b).encode()
        def __enter__(self): return self
        def __exit__(self, *a): return False
    seen = []
    def urlopen(req, timeout=0):
        cmds = json.loads(req.data)
        seen.append((req.full_url, req.headers.get("Authorization"), cmds))
        out = []
        for c in cmds:
            if c[0] == "RPUSH": redis.append(c[2]); out.append({"result": len(redis)})
            elif c[0] == "LRANGE": out.append({"result": list(redis)})
            else: out.append({"result": "OK"})
        return Resp(out)
    monkeypatch.setattr(ms.urllib.request, "urlopen", urlopen)
    monkeypatch.setenv("UPSTASH_REDIS_REST_URL", "https://up.example.io/")
    monkeypatch.setenv("UPSTASH_REDIS_REST_TOKEN", "utok")
    st = ms.get_store()
    assert st.name == "upstash"
    rec = ms.make_record("build a trading bot for binance", "o" * 150, "pro_code", ["qwen35"], vec_for("trading bot"))
    assert st.add(rec) and not st.add(rec)
    assert seen[-1][0] == "https://up.example.io/pipeline" and seen[-1][1] == "Bearer utok"
    assert st.search(vec_for("arbitrage"), "arbitrage")[0]["id"] == rec["id"]


def pipe_resp(auditor="VERDICT: PASS"):
    def resp(u, p):
        k = who(u, p)
        return {"gpt_120b": "bp", "qwen3": GOOD, "llama4": auditor}.get(k, "x")
    return resp


def test_execution_autosave_then_retrieval_injection(monkeypatch):
    from vincent.code_checks import Check

    suite = "a" * 64
    question = "Build a crypto trading bot with ccxt"
    calls, embeddings = [], []
    monkeypatch.setenv("VINCENT_EXECUTION_MEMORY", "1")
    monkeypatch.setattr(o, "load_contract", lambda _: ("bot", [], suite))
    monkeypatch.setattr(o, "check_reply", lambda *args: Check("passed", "fixture", suite))

    def respond(url, payload):
        calls.append((who(url, payload), payload))
        return pipe_resp()(url, payload)

    monkeypatch.setattr(o, "_http_post", mk_post(respond, embeddings))
    first = o.chat(question)
    assert first["memory"]["saved"] and first["memory"]["used"] == 0
    store = ms.get_store()
    assert store.count() == 1 and store.all()[0]["source"] == f"execution:{suite}"
    assert store.all()[0]["embedding"] is None and not embeddings

    calls.clear()
    second = o.chat(question)
    assert second["memory"]["used"] == 1 and second["memory"]["method"] == "keyword"
    by_model = {model: payload["messages"][-1]["content"] for model, payload in calls}
    assert "VINCENT VERIFIED REFERENCE PATTERNS" in by_model["gpt_120b"]
    assert "VINCENT VERIFIED REFERENCE PATTERNS" in by_model["qwen3"]
    assert "llama4" not in by_model


def test_no_save_when_audit_fails_or_stubs(monkeypatch):
    stub = "```python\ndef f():\n    pass\n```"
    fixed = "```python\ndef f() -> int:\n    return 1\n" + "# pad\n" * 30 + "```"
    # FAIL + rewrite -> verified-by-rewrite but not a PASS: not saved
    monkeypatch.setattr(o, "_http_post", mk_post(pipe_resp("VERDICT: FAIL\n" + GOOD)))
    assert o.chat("Build a crypto trading bot with ccxt")["memory"]["saved"] is False
    # PASS but code has stubs -> auditor rejected, nothing saved
    def resp(u, p):
        return {"gpt_120b": "bp", "qwen3": stub, "llama4": "VERDICT: PASS", "gemini_flash": "VERDICT: PASS"}.get(who(u, p), "x")
    monkeypatch.setattr(o, "_http_post", mk_post(resp))
    r = o.chat("Build a crypto trading bot with ccxt")
    assert r["memory"]["saved"] is False and ms.get_store().count() == 0


def test_deepen_saves_original_request_only_with_execution_evidence(monkeypatch):
    from vincent.code_checks import Check

    suite = "a" * 64
    question = "write me a trading bot for binance"
    monkeypatch.setenv("VINCENT_EXECUTION_MEMORY", "1")
    monkeypatch.setattr(o, "load_contract", lambda prompt: ("bot", [], suite) if prompt == question else None)
    monkeypatch.setattr(o, "check_reply", lambda *args: Check("passed", "fixture", suite))
    monkeypatch.setattr(o, "_http_post", mk_post(lambda u, p: GOOD))
    hist = [{"role": "user", "content": question}, {"role": "assistant", "content": "def bot():\n    pass"}]
    result = o.chat("go deeper", history=hist, deepen=True)
    assert result["memory"]["saved"] is True
    record = ms.get_store().all()[0]
    assert record["instruction"] == question and record["source"] == f"execution:{suite}"
    assert record["intent"] == "deepen"


def test_coding_single_path_excludes_legacy_reviewed_memory(monkeypatch):
    ms.get_store().add(ms.make_record("fix this python regex bug in my function", "```py\nre.compile(r'x')\n```" * 8, "pro_code", [], vec_for("zzz")))
    calls = []
    monkeypatch.setattr(o, "_http_post", mk_post(lambda u, p: calls.append(p) or "ok"))
    r = o.chat("fix this python regex bug in my function now")
    assert r["intent"] == "coding" and r["memory"]["used"] == 0 and r["memory"]["saved"] is False
    assert all("VINCENT VERIFIED REFERENCE PATTERNS" not in m["content"] for m in calls[0]["messages"])
    assert ms.get_store().count() == 1


def test_memory_api_and_training_export(monkeypatch):
    from api.index import app
    c = TestClient(app)
    monkeypatch.setattr(o, "_http_post", mk_post(lambda u, p: "pong"))
    out = "```python\n" + "x = 1\n" * 30 + "```"
    r = c.post("/api/memory", json={"instruction": "write a trading bot", "output": out, "intent": "pro_code", "models_used": ["qwen35", "bogus"]})
    assert r.status_code == 200 and r.json()["saved"] and r.json()["embedded"]
    assert c.post("/api/memory", json={"instruction": "write a trading bot", "output": out}).json()["saved"] is False  # duplicate
    assert c.post("/api/memory", json={"instruction": "x", "output": "short"}).status_code == 422
    assert ms.get_store().all()[0]["models_used"] == ["qwen35"] and ms.get_store().all()[0]["source"] == "manual"
    # export is refused until a server key exists
    assert c.get("/api/training-data").status_code == 403
    monkeypatch.setenv("VINCENT_API_KEY", "secret")
    assert c.get("/api/training-data").status_code == 401
    r = c.get("/api/training-data", headers={"X-Vincent-Key": "secret"})
    assert r.headers["x-record-count"] == "0"
    ms.get_store().add(ms.make_record("write a trading bot", out, "pro_code", [], source="execution:" + "a" * 64))
    r = c.get("/api/training-data", headers={"X-Vincent-Key": "secret"})
    row = json.loads(r.text.strip().splitlines()[0])
    assert set(row) == {"instruction", "input", "output", "metadata"} and row["instruction"] == "write a trading bot"
    assert row["metadata"]["intent"] == "pro_code" and r.headers["x-record-count"] == "1"
    assert r.headers["content-type"].startswith("application/x-ndjson")
    r = c.get("/api/training-data?format=sharegpt", headers={"Authorization": "Bearer secret"})
    conv = json.loads(r.text)["conversations"]
    assert [m["from"] for m in conv] == ["system", "human", "gpt"] and "You are Vincent" in conv[0]["value"]
    assert c.get("/api/training-data?format=csv", headers={"X-Vincent-Key": "secret"}).status_code == 400


# ------------------------------------------------------------------ Gemini 400 fix
def test_gemini_payload_is_standard_and_bounded(monkeypatch):
    calls = []
    monkeypatch.setattr(o, "_http_post", fake(lambda u, p: "a", calls))
    o.call_model("gemini_pro", [{"role": "user", "content": "x"}], max_tokens=50)
    o.call_model("gemini_pro", [], max_tokens=99999)
    o.call_model("gemini_flash", [], max_tokens=99999)
    o.call_model("gemini_flash", [], max_tokens=300)
    for _, _, payload in calls:
        assert set(payload) == {"model", "messages", "max_tokens", "temperature"}
    assert [c[2]["max_tokens"] for c in calls] == [1024, 8192, 8192, 300]


def test_http_4xx_body_is_logged_and_surfaced(monkeypatch, caplog):
    import io, urllib.error
    body = b'{"error": {"code": 400, "message": "Unsupported field: foo", "status": "INVALID_ARGUMENT"}}'
    def boom(req, timeout=0):
        raise urllib.error.HTTPError(req.full_url, 400, "Bad Request", {}, io.BytesIO(body))
    monkeypatch.setattr(o.urllib.request, "urlopen", boom)
    with caplog.at_level("WARNING", logger="vincent"):
        with pytest.raises(o.ModelError) as ei:
            o._http_post("https://generativelanguage.googleapis.com/x", {"Authorization": "Bearer SECRET"}, {}, 5)
    assert "HTTP 400" in str(ei.value) and "Unsupported field: foo" in str(ei.value)
    assert "Unsupported field: foo" in caplog.text and "SECRET" not in caplog.text
    def boom5(req, timeout=0):
        raise urllib.error.HTTPError(req.full_url, 503, "x", {}, io.BytesIO(b"upstream detail"))
    monkeypatch.setattr(o.urllib.request, "urlopen", boom5)
    with pytest.raises(o.ModelError) as ei:
        o._http_post("https://x", {}, {}, 5)
    assert str(ei.value) == "HTTP 503"


# ------------------------------------------------------------------ model id + env/config fixes
def test_gemini_ids_and_404_successor(monkeypatch):
    assert o.REGISTRY["gemini_pro"]["id"] == "gemini-3.8-flash"
    assert o.REGISTRY["gemini_pro"]["fallback_ids"] == ["gemini-3.5-flash-lite"]
    assert o.REGISTRY["gemini_flash"]["id"] == "gemini-3.5-flash-lite"
    assert o.REGISTRY["gemini_flash"]["fallback_ids"] == ["gemini-3.8-flash"]
    seen = []
    def post(url, headers, payload, timeout):
        seen.append(payload["model"])
        if payload["model"] == "gemini-3.5-flash-lite":
            raise o.ModelError("HTTP 404: model is no longer available")
        return {"choices": [{"message": {"content": "hi"}}]}
    monkeypatch.setattr(o, "_http_post", post)
    assert o.call_model("gemini_flash", []) == "hi" and seen == ["gemini-3.5-flash-lite", "gemini-3.8-flash"]
    seen.clear()
    def post400(url, headers, payload, timeout):
        seen.append(payload["model"]); raise o.ModelError("HTTP 400: bad")
    monkeypatch.setattr(o, "_http_post", post400)
    with pytest.raises(o.ModelError):
        o.call_model("gemini_flash", [])
    assert seen == ["gemini-3.5-flash-lite"]          # only 404 triggers the successor model


@pytest.mark.parametrize("host", ["", "https://databricks.com", "https://databricks.com/", "HTTP://www.databricks.com"])
def test_bad_databricks_host_is_clear_config_error(monkeypatch, host):
    monkeypatch.setenv("DATABRICKS_HOST", host)
    msg = o.databricks_config_problem()
    assert msg and "https://dbc-xxxx.cloud.databricks.com" in msg
    with pytest.raises(o.ConfigError):
        o._databricks_base()
    with pytest.raises(o.ConfigError):
        o.call_model("qwen35", [])
    assert not o.is_available("qwen35") and o.embed_text("x") is None
    monkeypatch.delenv("GEMINI_API_KEY"); monkeypatch.delenv("OPENROUTER_API_KEY")
    if host:
        with pytest.raises(o.ConfigError, match="DATABRICKS_HOST"):
            o.chat("hello")


def test_bad_host_falls_back_to_other_providers(monkeypatch):
    monkeypatch.setenv("DATABRICKS_HOST", "https://databricks.com")
    monkeypatch.setattr(o, "_http_post", fake(lambda u, p: "from gemini", []))
    r = o.chat("hello")
    assert r["model"] == "gemini_flash" and r["reply"] == "from gemini"


def test_valid_hosts_normalised(monkeypatch):
    for host, want in [("dbx.example.com", "https://dbx.example.com"),
                       ("https://dbc-1234.cloud.databricks.com/", "https://dbc-1234.cloud.databricks.com")]:
        monkeypatch.setenv("DATABRICKS_HOST", host)
        assert o.databricks_config_problem() is None and o._databricks_base() == want


def test_load_env_never_overrides(monkeypatch, tmp_path):
    envf = tmp_path / ".env"
    envf.write_text('# c\nDATABRICKS_HOST=https://databricks.com\nVINCENT_TEST_NEW="from-file"\nexport VINCENT_TEST_EXP=1\n')
    monkeypatch.setenv("DATABRICKS_HOST", "https://dbc-real.cloud.databricks.com")
    monkeypatch.delenv("VINCENT_TEST_NEW", raising=False); monkeypatch.delenv("VINCENT_TEST_EXP", raising=False)
    o.load_env(envf)
    import os
    assert os.environ["DATABRICKS_HOST"] == "https://dbc-real.cloud.databricks.com"   # not overwritten
    assert os.environ["VINCENT_TEST_NEW"] == "from-file" and os.environ["VINCENT_TEST_EXP"] == "1"
    monkeypatch.delenv("VINCENT_TEST_NEW"); monkeypatch.delenv("VINCENT_TEST_EXP")


def test_health_warns_on_bad_host(monkeypatch):
    from api.index import app
    monkeypatch.setenv("DATABRICKS_HOST", "https://databricks.com")
    j = TestClient(app).get("/health").json()
    assert j["status"] == "ok" and "DATABRICKS_HOST" in j["warnings"][0]


# ------------------------------------------------------------------ live-run findings
def test_gemini_timeout_cap_and_503_sibling(monkeypatch):
    seen = []
    def post(url, headers, payload, timeout):
        seen.append((payload["model"], round(timeout)))
        if payload["model"] == "gemini-3.8-flash":
            raise o.ModelError("HTTP 503: overloaded")
        return {"choices": [{"message": {"content": "ok"}}]}
    monkeypatch.setattr(o, "_http_post", post)
    assert o.call_model("gemini_pro", [], timeout=60.0) == "ok"
    assert [m for m, _ in seen] == ["gemini-3.8-flash", "gemini-3.5-flash-lite"]
    assert all(t <= 15 for _, t in seen)                      # never waits longer than 15s on Gemini
    timeouts = []
    monkeypatch.setattr(o, "_http_post", lambda u, h, p, t: timeouts.append(t) or {"choices": [{"message": {"content": "ok"}}]})
    o.call_model("qwen35", [], timeout=40.0)
    assert timeouts[0] > 39                                     # other providers keep their own timeout


def test_architect_primary_is_gpt_120b_and_gemini_outage_is_irrelevant(monkeypatch):
    assert o.STAGE_SPEC == ["gpt_120b", "gemini_pro", "or_r1"]
    def resp(u, p):
        k = who(u, p)
        if k in ("gemini_pro", "gemini_flash"):
            return o.ModelError("HTTP 503")
        return {"gpt_120b": "bp", "qwen3": GOOD, "llama4": "VERDICT: PASS"}.get(k, "x")
    monkeypatch.setattr(o, "_http_post", fake(resp, []))
    r = o.chat("Build a crypto trading bot with ccxt")
    assert r["models_used"] == ["gpt_120b", "qwen3", "llama4"] and r["frontier"] and r["degraded"] is False and r["fallbacks"] == []


def test_frontier_survives_coder_outage_with_extended_chain(monkeypatch):
    def resp(u, p):
        k = who(u, p)
        if k in ("qwen3", "qwen35", "gemini_pro", "gemini_flash"):
            return o.ModelError("HTTP 429: REQUEST_LIMIT_EXCEEDED")
        return {"or_r1": "bp", "or_coder": o.ModelError("HTTP 500"), "gpt_120b": GOOD, "llama4": "VERDICT: PASS"}.get(k, "x")
    monkeypatch.setattr(o, "_http_post", fake(resp, []))
    r = o.chat("write me a simple script to rename files", frontier_mode=True)
    assert r["frontier"] is True and [s["stage"] for s in r["pipeline"]] == ["architect", "coder", "auditor"]
    assert r["models_used"][1] == "gpt_120b" and r["degraded"] is False and "coder: gpt_120b" in r["fallbacks"]


def test_frontier_failure_is_explicit_not_silent(monkeypatch):
    def resp(u, p):
        k = who(u, p)
        return o.ModelError("HTTP 429") if k in o.STAGE_CODE else "plain answer"
    monkeypatch.setattr(o, "_http_post", fake(resp, []))
    r = o.chat("write me a simple script to rename files", frontier_mode=True)
    assert r["frontier"] is False and r["pipeline"] == [] and r["degraded"] is True
    assert "frontier pipeline failed" in " ".join(r["degraded_reasons"]) and "HTTP 429" in r["pipeline_failure"]


def test_engine_frontier_mode_sets_pipeline(monkeypatch):
    monkeypatch.setattr(o, "_http_post", fake(lambda u, p: "VERDICT: PASS" if who(u, p) == "llama4" else GOOD, []))
    r = o.VincentEngine().chat("a short chatty question", frontier_mode=True)
    assert r["frontier"] is True and len(r["pipeline"]) == 3 and r["degraded"] is False
    assert r["verification"]["status"] == "skipped" and r["verification"]["verdict"] == "PASS"


# ------------------------------------------------------------------ gemini ids, coder order, time budgets
def test_gemini_active_ids_and_labels():
    p, f = o.REGISTRY["gemini_pro"], o.REGISTRY["gemini_flash"]
    assert (p["id"], p["fallback_ids"], p["label"]) == ("gemini-3.8-flash", ["gemini-3.5-flash-lite"], "Gemini 3.8 Flash (Frontier)")
    assert (f["id"], f["fallback_ids"], f["label"]) == ("gemini-3.5-flash-lite", ["gemini-3.8-flash"], "Gemini 3.5 Flash Lite")


def test_coder_prefers_fast_models_over_qwen35():
    assert o.STAGE_CODE[:3] == ["qwen3", "gemini_pro", "qwen35"] and o.STAGE_DEEPEN[:3] == ["qwen3", "gemini_pro", "qwen35"]
    assert o.CHAINS["pro_code"][:3] == ["qwen3", "gemini_pro", "qwen35"]


def test_coder_falls_through_to_qwen35_when_fast_models_fail(monkeypatch):
    def resp(u, p):
        k = who(u, p)
        if k in ("qwen3", "gemini_pro", "gemini_flash"):
            return o.ModelError("HTTP 503")
        return {"or_r1": "bp", "qwen35": GOOD, "llama4": "VERDICT: PASS"}.get(k, "x")
    monkeypatch.setattr(o, "_http_post", fake(resp, []))
    assert o.chat("Build a crypto trading bot with ccxt")["models_used"] == ["gpt_120b", "qwen35", "llama4"]


def test_time_budget_scales_stage_timeouts(monkeypatch):
    def run(budget):
        seen = {}
        def post(url, headers, payload, timeout):
            if "databricks-bge" in url:
                raise o.ModelError("HTTP 503")
            text = payload["messages"][-1]["content"]
            stage = next((s for s in ("ARCHITECT", "CODER", "AUDITOR") if f"STAGE: {s}" in text), None)
            if stage:
                seen[stage] = timeout
            out = {"ARCHITECT": "bp", "CODER": GOOD, "AUDITOR": "VERDICT: PASS"}.get(stage, "x")
            return {"choices": [{"message": {"content": out}}]}
        monkeypatch.setattr(o, "_http_post", post)
        kw = {} if budget is None else {"time_budget_s": budget}
        o.chat("Build a crypto trading bot with ccxt", **kw)
        return seen
    web = run(None)                       # default 55s budget (Vercel)
    assert o.WEB_TIME_BUDGET_S == 55.0 and web["CODER"] <= 32.0 and web["ARCHITECT"] <= 8.0
    offline = run(150.0)
    assert 32.0 < offline["CODER"] <= 150 * 32 / 55 + 0.5     # scaled, never beyond the proportional cap
    assert offline["ARCHITECT"] > web["ARCHITECT"] and offline["AUDITOR"] > web["AUDITOR"]


def test_signature_default_budget():
    import inspect
    assert inspect.signature(o.chat).parameters["time_budget_s"].default == 55.0


# ------------------------------------------------------------------ daily-quota provider cooldown
GEMINI_DAILY = (b'{"error": {"code": 429, "message": "You exceeded your current quota", "status": "RESOURCE_EXHAUSTED", '
                b'"details": [{"violations": [{"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier"}]}]}}')


def _http_error(code, body):
    import io, urllib.error
    def boom(req, timeout=0):
        raise urllib.error.HTTPError(req.full_url, code, "x", {}, io.BytesIO(body))
    return boom


def test_daily_quota_429_trips_provider_cooldown(monkeypatch):
    monkeypatch.setattr(o.urllib.request, "urlopen", _http_error(429, GEMINI_DAILY))
    with pytest.raises(o.QuotaExceeded) as ei:
        o._http_post("https://generativelanguage.googleapis.com/x", {}, {}, 5)
    assert ei.value.daily is True
    with pytest.raises(o.ModelError):
        o.call_model("gemini_pro", [])
    assert o.provider_cooling("gemini") and not o.is_available("gemini_pro") and not o.is_available("gemini_flash")
    assert o.is_available("qwen3") and "gemini_pro" not in o.available_models()
    # later calls skip instantly: no HTTP request is made
    monkeypatch.setattr(o, "_http_post", lambda *a, **k: pytest.fail("cooling provider was called"))
    with pytest.raises(o.ModelError, match="cooling down"):
        o.call_model("gemini_flash", [])
    assert "gemini_pro" not in o.build_chain("reasoning")


def test_per_minute_429_does_not_trip_cooldown(monkeypatch):
    monkeypatch.setattr(o.urllib.request, "urlopen",
                        _http_error(429, b'{"error_code": "REQUEST_LIMIT_EXCEEDED", "message": "tokens per minute exceeded"}'))
    with pytest.raises(o.ModelError):
        o.call_model("qwen35", [])
    assert not o.provider_cooling("databricks") and o.is_available("qwen35")
    monkeypatch.setattr(o.urllib.request, "urlopen", _http_error(429, b'{"error": {"status": "RESOURCE_EXHAUSTED", "message": "rate"}}'))
    with pytest.raises(o.ModelError):
        o.call_model("gemini_pro", [])
    assert not o.provider_cooling("gemini")


def test_cooldown_persists_across_chats_in_a_run(monkeypatch):
    gemini_calls = []
    def post(url, headers, payload, timeout):
        if "databricks-bge" in url:
            raise o.ModelError("HTTP 503")
        text = payload["messages"][-1]["content"]
        if url.startswith("https://generativelanguage"):
            gemini_calls.append(1)
            raise o.QuotaExceeded("HTTP 429: RESOURCE_EXHAUSTED GenerateRequestsPerDay", daily=True)
        if "databricks-gpt-oss-120b" in url and "STAGE: ARCHITECT" in text:
            raise o.ModelError("HTTP 500")                 # force the Architect on to gemini_pro
        out = {"STAGE: ARCHITECT": "bp", "STAGE: CODER": GOOD, "STAGE: AUDITOR": "VERDICT: PASS"}
        return {"choices": [{"message": {"content": next((v for k, v in out.items() if k in text), "x")}}]}
    monkeypatch.setattr(o, "_http_post", post)
    r1 = o.chat("Build a crypto trading bot with ccxt")
    assert len(gemini_calls) == 1 and r1["models_used"][0] == "or_r1" and r1["frontier"]   # gemini 429 -> or_r1 took over
    r2 = o.chat("Build a crypto trading bot with ccxt for kraken")
    assert len(gemini_calls) == 1                                                       # skipped instantly the 2nd time
    assert o.provider_cooling("gemini")


def test_all_providers_cooling_gives_clear_error(monkeypatch):
    for k in ("DATABRICKS_TOKEN", "OPENROUTER_API_KEY"):
        monkeypatch.delenv(k)
    o.trip_cooldown("gemini")
    with pytest.raises(o.ModelError, match="Daily quota exhausted for: gemini"):
        o.chat("hello")


# ------------------------------------------------------------------ quant performance directive
def test_quant_directive_content():
    d = o.QUANT_PERFORMANCE_DIRECTIVE
    for needle in ("NumPy", "Numba", "@njit(parallel=True, fastmath=True)", "prange", "Cython",
                   "iterrows", "TODO", "ProcessPoolExecutor", "ThreadPoolExecutor",
                   "max_workers = max(1, (os.cpu_count() or 2) - 1)", "numba.set_num_threads",
                   "torch.cuda.set_per_process_memory_fraction(0.75)", "chunked batches", "fall back automatically"):
        assert needle in d, needle


def _stage_prompts(monkeypatch, message, **kw):
    seen = {}
    def post(url, headers, payload, timeout):
        if "databricks-bge" in url:
            raise o.ModelError("HTTP 503")
        text = payload["messages"][-1]["content"]
        stage = next((s for s in ("ARCHITECT", "CODER", "AUDITOR") if f"STAGE: {s}" in text), "single")
        seen[stage] = text if stage != "single" else payload["messages"][0]["content"]
        out = {"ARCHITECT": "bp", "CODER": GOOD, "AUDITOR": "VERDICT: PASS"}.get(stage, "plain")
        return {"choices": [{"message": {"content": out}}]}
    monkeypatch.setattr(o, "_http_post", post)
    o.chat(message, **kw)
    return seen


def test_quant_directive_injected_for_pro_code_architect_and_coder(monkeypatch):
    seen = _stage_prompts(monkeypatch, "Build a crypto trading bot with ccxt")
    assert "QUANT PERFORMANCE DIRECTIVE" in seen["ARCHITECT"] and "QUANT PERFORMANCE DIRECTIVE" in seen["CODER"]
    assert "NEVER write placeholder" in seen["CODER"]                    # production directive still there
    assert "QUANT PERFORMANCE DIRECTIVE" not in seen["AUDITOR"]


def test_quant_directive_excludes_general_coding_in_frontier_mode(monkeypatch):
    seen = _stage_prompts(monkeypatch, "fix this python bug in my function: def f(x): return x +", frontier_mode=True)
    assert "QUANT PERFORMANCE DIRECTIVE" not in seen["ARCHITECT"] and "QUANT PERFORMANCE DIRECTIVE" not in seen["CODER"]


def test_quant_directive_for_single_model_coding_only(monkeypatch):
    seen = _stage_prompts(monkeypatch, "fix this python bug in my function: def f(x): return x +")
    assert "QUANT PERFORMANCE DIRECTIVE" not in seen["single"] and "You are Vincent" in seen["single"]
    seen = _stage_prompts(monkeypatch, "hello there")                  # fast_chat: untouched
    assert "QUANT PERFORMANCE DIRECTIVE" not in seen["single"]
    seen = _stage_prompts(monkeypatch, "hello there", frontier_mode=True)   # non-code task in frontier mode: untouched
    assert "QUANT PERFORMANCE DIRECTIVE" not in seen["ARCHITECT"] and "QUANT PERFORMANCE DIRECTIVE" not in seen["CODER"]


# ------------------------------------------------------------------ fast audit (PASS / FIXED patch blocks)
def test_parse_and_apply_patch_blocks():
    assert o.parse_fast_audit("VERDICT: PASS") == ("PASS", "")
    v, body = o.parse_fast_audit("verdict: fixed\n<<<<<<< SEARCH\nx = 1\n=======\nx = 2\n>>>>>>> REPLACE")
    assert v == "FIXED"
    assert o.apply_edits("a\nx = 1\nb", body) == "a\nx = 2\nb"
    assert o.apply_edits("x = 1\nx = 1", body) is None                 # ambiguous SEARCH
    assert o.apply_edits("nothing here", body) is None                  # SEARCH not found
    assert o.apply_edits("x = 1", "no blocks") is None
    deleter = "<<<<<<< SEARCH\n# TODO\n=======\n>>>>>>> REPLACE"
    assert o.apply_edits("a\n# TODO\nb", deleter) == "a\n\nb"


def _fast(monkeypatch, auditors, draft=GOOD):
    seen = []
    def resp(u, p):
        k = who(u, p)
        if k in auditors:
            seen.append((k, p))
            return auditors[k]
        return {"gpt_120b": "bp", "qwen3": draft}.get(k, "x")
    monkeypatch.setattr(o, "_http_post", fake(resp, []))
    return seen


def test_fast_audit_pass_uses_llama_70b_with_1024_tokens(monkeypatch):
    seen = _fast(monkeypatch, {"llama_70b": "VERDICT: PASS"})
    r = o.chat("Build a crypto trading bot with ccxt", fast_audit=True)
    assert r["models_used"][-1] == "llama_70b" and r["verification"]["status"] == "skipped" and r["verification"]["verdict"] == "PASS" and r["degraded"] is False
    assert seen[0][1]["max_tokens"] == 1024 and "AUDITOR (FAST)" in seen[0][1]["messages"][-1]["content"]
    assert r["reply"] == GOOD


def test_fast_audit_fixed_applies_patch_and_removes_stubs(monkeypatch):
    stubby = "```python\ndef run() -> int:\n    # TODO: finish\n    pass\n    return 0\n```"
    patch = ("VERDICT: FIXED\n<<<<<<< SEARCH\n    # TODO: finish\n    pass\n=======\n    value = 41 + 1\n"
             "    return value\n>>>>>>> REPLACE")
    seen = _fast(monkeypatch, {"llama_70b": patch}, draft=stubby)
    r = o.chat("Build a crypto trading bot with ccxt", fast_audit=True)
    assert "STUBS DETECTED" in seen[0][1]["messages"][-1]["content"]
    assert r["verification"]["status"] == "skipped" and r["verification"]["verdict"] == "FIXED" and "value = 41 + 1" in r["reply"] and "TODO" not in r["reply"]
    assert r["degraded"] is False and r["pipeline"][-1]["verdict"] == "FIXED"


def test_fast_audit_bad_patch_falls_to_llama4_then_skips(monkeypatch):
    bad = "VERDICT: FIXED\n<<<<<<< SEARCH\nnot in the code\n=======\nx\n>>>>>>> REPLACE"
    seen = _fast(monkeypatch, {"llama_70b": bad, "llama4": "VERDICT: PASS"})
    r = o.chat("Build a crypto trading bot with ccxt", fast_audit=True)
    assert [k for k, _ in seen] == ["llama_70b", "llama4"] and r["models_used"][-1] == "llama4" and not r["degraded"]
    _fast(monkeypatch, {"llama_70b": bad, "llama4": bad})
    r = o.chat("Build a crypto trading bot with ccxt", fast_audit=True)
    assert r["degraded"] and "audit skipped" in r["degraded_reasons"] and r["verification"]["status"] == "skipped"


def test_default_audit_unchanged(monkeypatch):
    seen = _fast(monkeypatch, {"llama4": "VERDICT: PASS"})
    r = o.chat("Build a crypto trading bot with ccxt")
    assert r["models_used"][-1] == "llama4" and "AUDITOR (FAST)" not in seen[0][1]["messages"][-1]["content"]


def test_fast_audit_fallback_is_single_full_audit_on_llama4(monkeypatch):
    rewrite = GOOD + "\n# audited rewrite with a safety fix\n"
    bad_patch = "VERDICT: FIXED\n<<<<<<< SEARCH\nnot in the code\n=======\nx\n>>>>>>> REPLACE"
    for first in (o.ModelError("HTTP 503"), bad_patch, "garbage with no verdict"):
        seen = _fast(monkeypatch, {"llama_70b": first, "llama4": "VERDICT: FAIL\n" + rewrite})
        r = o.chat("Build a crypto trading bot with ccxt", fast_audit=True)
        calls = [(k, p) for k, p in seen if k == "llama4"]
        assert len(calls) == 1                                           # exactly one fallback call
        k, p = calls[0]
        assert p["max_tokens"] == 2048
        assert "AUDITOR (FAST)" not in p["messages"][-1]["content"] and "complete corrected final code" in p["messages"][-1]["content"]
        assert r["models_used"][-1] == "llama4" and r["reply"].strip() == rewrite.strip()
        assert r["verification"]["status"] == "skipped" and r["verification"]["verdict"] == "FAIL"
        assert r["degraded"] is False and "audit skipped" not in r["degraded_reasons"]    # not skipped, not degraded
        assert "auditor: llama4" in r["fallbacks"]


def test_fast_audit_fallback_pass_and_no_extra_calls_when_fast_path_succeeds(monkeypatch):
    seen = _fast(monkeypatch, {"llama_70b": o.ModelError("HTTP 500"), "llama4": "VERDICT: PASS"})
    r = o.chat("Build a crypto trading bot with ccxt", fast_audit=True)
    assert r["verification"]["status"] == "skipped" and r["verification"]["verdict"] == "PASS" and r["degraded"] is False and r["reply"] == GOOD
    seen = _fast(monkeypatch, {"llama_70b": "VERDICT: PASS", "llama4": "VERDICT: PASS"})
    o.chat("Build a crypto trading bot with ccxt", fast_audit=True)
    assert [k for k, _ in seen] == ["llama_70b"]                         # llama4 untouched when the fast path works


def test_fast_audit_fallback_truncated_rewrite_still_degrades(monkeypatch):
    _fast(monkeypatch, {"llama_70b": o.ModelError("HTTP 500"), "llama4": "VERDICT: FAIL\n```py\nx\n```"})
    r = o.chat("Build a crypto trading bot with ccxt", fast_audit=True)
    assert r["degraded"] and "audit skipped" in r["degraded_reasons"]    # unusable rewrite is never accepted


# ------------------------------------------------------------------ openrouter slugs
def test_openrouter_slugs_replaced():
    assert o.REGISTRY["or_r1"]["id"] == "openrouter/free"
    assert o.REGISTRY["or_coder"]["id"] == "qwen/qwen3-coder:free"
    assert o.REGISTRY["or_coder"]["fallback_ids"] == ["openrouter/free"]
    for spec in o.REGISTRY.values():
        assert "deepseek-r1" not in spec["id"] and "qwen-2.5-coder" not in spec["id"]


def test_or_coder_falls_back_to_openrouter_free(monkeypatch):
    for err in ("HTTP 404: No endpoints found for qwen/qwen3-coder:free", "HTTP 400: qwen/qwen3-coder:free is not a valid model ID"):
        seen = []
        def post(url, headers, payload, timeout, err=err):
            seen.append(payload["model"])
            if payload["model"] == "qwen/qwen3-coder:free":
                raise o.ModelError(err)
            return {"choices": [{"message": {"content": "ok"}}]}
        monkeypatch.setattr(o, "_http_post", post)
        assert o.call_model("or_coder", []) == "ok" and seen == ["qwen/qwen3-coder:free", "openrouter/free"]
    seen.clear()
    monkeypatch.setattr(o, "_http_post", lambda u, h, p, t: seen.append(p["model"]) or (_ for _ in ()).throw(o.ModelError("HTTP 400: bad request body")))
    with pytest.raises(o.ModelError):
        o.call_model("or_coder", [])
    assert seen == ["qwen/qwen3-coder:free"]                   # unrelated 400s don't trigger the sibling
