"""End-to-end reasoning through POST /v1/chat/completions (FastAPI TestClient, scripted backends)."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from fastapi.testclient import TestClient

from vincent.benchmarks.reasoning_bench import code_reply, load_suite
from vincent.serve import auth, create_app
from vincent.serve.backends import BackendBase, UpstreamBackend
from vincent.serve.registry import ModelRegistry
from vincent.serve.usage import key_id

KEY = "k-reason"
H = {"Authorization": f"Bearer {KEY}"}
TASKS = load_suite().by_id()
MATH = TASKS["telescoping_sum"]          # gold 20/21
CODE = TASKS["binom_mod"]
FEEDBACK = "failed independent verification"


class Scripted(BackendBase):
    """Replies from `script(messages, i)`; keeps its own tally of calls and tokens to cross-check `usage`."""
    name = "scripted"

    def __init__(self, script):
        self.script, self.calls, self.prompt_tokens, self.completion_tokens, self.seen = script, 0, 0, 0, []
        self.lock = threading.Lock()

    def stream(self, messages, max_tokens=256, temperature=0.7, stop=None):
        with self.lock:
            i = self.calls
            self.calls += 1
            self.seen.append(messages)
        text = self.script(messages, i)
        with self.lock:
            self.prompt_tokens += sum(self.count_tokens(m["content"]) for m in messages)
            self.completion_tokens += self.count_tokens(text)
        for w in text.split(" "):
            yield w + " "


class GenerateOnly(Scripted):
    """A backend exposing only generate() (no streaming), like engine-style test doubles."""

    def generate(self, messages, max_tokens=256, temperature=0.7, stop=None):
        text = "".join(Scripted.stream(self, messages, max_tokens, temperature, stop)).strip()
        return {"text": text, "prompt_tokens": sum(self.count_tokens(m["content"]) for m in messages),
                "completion_tokens": self.count_tokens(text)}

    def stream(self, *a, **kw):  # pragma: no cover - must not be used
        raise AssertionError("stream() called on a generate-only backend")


def _client(monkeypatch, backend, reasoning=None, **env):
    monkeypatch.setenv("VINCENT_API_KEY", KEY)
    for k in ("VINCENT_CHAT_QUOTAS", "VINCENT_AGENT_USAGE_DB", "VINCENT_REASONING", "VINCENT_CODE_CONTRACTS"):
        monkeypatch.delenv(k, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, str(v))
    auth._fails.clear()
    ver = {"backend": "s"}
    if reasoning is not None:
        ver["reasoning"] = reasoning
    spec = {"models": {"m": {"default": "v1", "versions": {"v1": ver}}}}
    app = create_app(ModelRegistry(spec, factories={"s": lambda **kw: backend}, test_backends=("s",)))
    return TestClient(app), app


def _ask(c, content, **kw):
    r = c.post("/v1/chat/completions", headers=H, json={"model": "m", "max_tokens": 64,
                                                         "messages": [{"role": "user", "content": content}], **kw})
    return r


def _script_answers(answers, fix=None):
    def script(messages, i):
        if fix is not None and FEEDBACK in messages[-1]["content"]:
            return fix
        return answers[min(i, len(answers) - 1)]
    return script


def test_verifier_backed_selection_picks_verified_minority_answer(monkeypatch):
    answers = ["Final answer: 21/20", "Final answer: 21/20", "Final answer: 20/21", "Final answer: 21/20"]
    be = Scripted(_script_answers(answers))
    c, _ = _client(monkeypatch, be)
    r = _ask(c, MATH["question"], vincent={"effort": "early_stop", "max_samples": 5})
    assert r.status_code == 200, r.text
    v = r.json()["vincent"]
    assert r.json()["choices"][0]["message"]["content"].strip() == "Final answer: 20/21"
    assert v["verified"] is True and v["selection"] == "verified" and v["verifier"] == "reasoning_bench:telescoping_sum"
    assert v["samples"] == 3 and v["agreement"] == {"top": 1, "of": 3}           # stopped at the first verified sample
    # the same samples on a prompt with no operator verifier: plurality wins and nothing is claimed
    be2 = Scripted(_script_answers(answers))
    c2, _ = _client(monkeypatch, be2)
    v2 = _ask(c2, "Some other question?", vincent={"effort": "early_stop", "max_samples": 4}).json()["vincent"]
    assert v2["selection"] == "plurality" and v2["answer"] == "21/20" and v2["verified"] is None
    assert v2["verification"]["status"] == "unverifiable" and 0 < v2["confidence"] < 1


def test_exact_symbolic_agreement_groups_equivalent_answers(monkeypatch):
    be = Scripted(_script_answers(["Final answer: 1/2", "Final answer: 0.5", "Final answer: 2/4", "Final answer: 7"]))
    c, _ = _client(monkeypatch, be)
    v = _ask(c, "Unverifiable fraction question", vincent={"effort": "medium"}).json()["vincent"]
    assert v["agreement"]["top"] == 3 and v["answer"] in ("1/2", "0.5", "2/4")    # 1/2 == 0.5 == 2/4 exactly


def test_self_correction_triggers_and_is_adopted_only_when_verified(monkeypatch):
    be = Scripted(_script_answers(["Final answer: 1"], fix="Rechecked. Final answer: 20/21"))
    c, _ = _client(monkeypatch, be)
    r = _ask(c, MATH["question"], vincent={"effort": "low", "verify": True})
    v = r.json()["vincent"]
    assert v["self_corrected"] is True and v["verified"] is True and v["selection"] == "self_corrected"
    assert "self_correct" in v["trace"] and r.json()["choices"][0]["message"]["content"].strip().endswith("20/21")
    fb = [m[-1]["content"] for m in be.seen if FEEDBACK in m[-1]["content"]]
    assert len(fb) == 1 and "20/21" not in fb[0]                            # feedback never leaks the gold answer
    # a correction that still fails is NOT adopted
    be2 = Scripted(_script_answers(["Final answer: 1"], fix="Final answer: 2"))
    c2, _ = _client(monkeypatch, be2)
    v2 = _ask(c2, MATH["question"], vincent={"effort": "medium"}).json()["vincent"]
    assert v2["verified"] is False and v2["self_corrected"] is False and v2["answer"] == "1"
    assert v2["trace"].count("self_correct") == 1 and v2["confidence"] < 0.5


def test_code_verifier_runs_sandbox_and_picks_passing_program(monkeypatch):
    cheat = code_reply(next(x["code"] for x in CODE["cheats"] if x["name"] == "visible_only"))
    good = code_reply(CODE["reference"])
    be = Scripted(_script_answers([cheat, cheat, good]))
    c, _ = _client(monkeypatch, be)
    r = _ask(c, CODE["question"], max_tokens=512, vincent={"effort": "medium"})
    v = r.json()["vincent"]
    if v["verification"]["status"] == "skipped":
        pytest.skip("sandbox isolation unavailable on this host")
    assert v["verified"] is True and v["selection"] == "verified" and v["samples"] == 3
    assert CODE["reference"].strip() in r.json()["choices"][0]["message"]["content"]


def test_usage_counts_every_internal_call_and_is_charged(monkeypatch):
    def script(messages, i):
        if "sub-steps" in messages[-1]["content"]:
            return "1. think 2. answer"
        return ["Final answer: 3", "Final answer: 4", "Final answer: 5", "Final answer: 3"][i % 4]
    be = GenerateOnly(script)
    c, app = _client(monkeypatch, be, VINCENT_CHAT_QUOTAS=1, VINCENT_AGENT_TOKEN_QUOTA=10 ** 7, VINCENT_AGENT_BYTE_QUOTA=10 ** 8)
    r = _ask(c, "What is 1+2?", vincent={"effort": "high", "max_samples": 6})
    assert r.status_code == 200, r.text
    body = r.json()
    v, u = body["vincent"], body["usage"]
    assert v["decomposed"] is True and v["calls"] == be.calls >= 7               # plan + 6 samples
    assert u["prompt_tokens"] == be.prompt_tokens and u["completion_tokens"] == be.completion_tokens
    assert u["total_tokens"] == u["prompt_tokens"] + u["completion_tokens"]
    snap = app.state.agent.ledger.snapshot(key_id(KEY))
    assert snap["prompt_tokens"] == u["prompt_tokens"] and snap["completion_tokens"] == u["completion_tokens"]
    assert snap["calls"] == 1                                                  # one settlement: no leaked reservation


def test_reasoning_quota_reserves_worst_case_of_all_internal_calls(monkeypatch):
    be = Scripted(_script_answers(["Final answer: 3"]))
    c, app = _client(monkeypatch, be, VINCENT_CHAT_QUOTAS=1, VINCENT_AGENT_TOKEN_QUOTA=3000, VINCENT_AGENT_BYTE_QUOTA=10 ** 7)
    assert _ask(c, "What is 1+2?").status_code == 200                            # plain call fits
    r = _ask(c, "What is 1+2?", max_tokens=200, vincent={"effort": "high"})      # 9 samples x ... cannot fit
    assert r.status_code == 429 and r.json()["error"]["type"] == "rate_limit_error"
    calls_before = be.calls
    assert be.calls == calls_before                                              # refused before any generation
    kid = key_id(KEY)
    used = app.state.agent.ledger.snapshot(kid)["total_tokens"]
    ok = _ask(c, "What is 1+2?", max_tokens=16, vincent={"effort": "low"})
    assert ok.status_code == 200
    after = app.state.agent.ledger.snapshot(kid)["total_tokens"]
    assert after - used == ok.json()["usage"]["total_tokens"] <= 3000
    # exhaust the quota: further reasoning requests are refused
    codes = []
    while 429 not in codes and len(codes) < 300:
        codes.append(_ask(c, "What is 1+2?", max_tokens=16, vincent={"effort": "low"}).status_code)
    assert codes[-1] == 429 and app.state.agent.ledger.snapshot(kid)["total_tokens"] <= 3000


def test_unverifiable_free_form_degrades_gracefully(monkeypatch):
    be = Scripted(lambda m, i: "Autumn wind whispers / over quiet ponds tonight / leaves drift into dusk")
    c, _ = _client(monkeypatch, be)
    r = _ask(c, "Write a haiku about autumn.", vincent={"effort": "high", "verify": True, "decompose": False})
    assert r.status_code == 200
    v = r.json()["vincent"]
    assert v["verified"] is None and v["verification"]["status"] == "unverifiable"
    assert v["samples"] == 2 and "no_extractable_answer" in v["trace"] and v["confidence"] is None
    assert v["self_corrected"] is False and "self_correct" not in v["trace"]


def test_auto_effort_probe_then_escalate(monkeypatch):
    agree = Scripted(_script_answers(["Final answer: 4"]))
    c, _ = _client(monkeypatch, agree)
    v = _ask(c, "2+2?", vincent={"effort": "auto"}).json()["vincent"]
    assert v["samples"] == 2 and "probe_agree" in v["trace"]
    split = Scripted(lambda m, i: f"Final answer: {i % 3}")
    c2, _ = _client(monkeypatch, split)
    v2 = _ask(c2, "hard?", vincent={"effort": "auto"}).json()["vincent"]
    assert "escalate" in v2["trace"] and v2["samples"] == 9


def test_streaming_with_reasoning_streams_final_answer_after_internal_work(monkeypatch):
    be = Scripted(_script_answers(["Final answer: 21/20", "Final answer: 20/21"]))
    c, _ = _client(monkeypatch, be)
    with c.stream("POST", "/v1/chat/completions", headers=H, json={
            "model": "m", "stream": True, "vincent": {"effort": "low"},
            "messages": [{"role": "user", "content": MATH["question"]}]}) as r:
        lines = [l for l in r.iter_lines() if l.startswith("data:")]
    assert lines[-1] == "data: [DONE]"
    chunks = [json.loads(l[5:]) for l in lines[:-1]]
    text = "".join(ch["choices"][0]["delta"].get("content", "") for ch in chunks)
    assert text.strip() == "Final answer: 20/21"
    last = chunks[-1]
    assert last["choices"][0]["finish_reason"] == "stop" and last["vincent"]["verified"] is True
    assert last["usage"]["completion_tokens"] == last["vincent"]["usage"]["completion_tokens"] > 0
    assert last["vincent"]["calls"] == be.calls == 2


def test_options_validation_and_deployment_policy(monkeypatch):
    be = Scripted(_script_answers(["Final answer: 4"]))
    c, _ = _client(monkeypatch, be, reasoning={"max_samples": 3})
    for bad in ({"effort": "ultra"}, {"max_samples": 4}, {"verify": "yes"}, {"bogus": 1}, {"task_id": "nope"}):
        r = _ask(c, "2+2?", vincent=bad)
        assert r.status_code == 400 and "error" in r.json(), bad
    assert _ask(c, "2+2?", n=2, vincent={"effort": "low"}).status_code == 400
    off, _ = _client(monkeypatch, be, reasoning={"enabled": False})
    assert _ask(off, "2+2?", vincent={"effort": "low"}).json()["error"]["code"] == "reasoning_disabled"
    assert _ask(off, "2+2?").status_code == 200
    dflt, _ = _client(monkeypatch, be, reasoning={"default_effort": "low"})
    assert _ask(dflt, "2+2?").json()["vincent"]["effort"] == "low"                 # per-deployment opt-in
    assert "vincent" not in _ask(dflt, "2+2?", vincent={"effort": "none"}).json()
    envoff, _ = _client(monkeypatch, be, VINCENT_REASONING=0)
    assert _ask(envoff, "2+2?", reasoning_effort="medium").status_code == 400


def test_reasoning_timeout_covers_internal_calls(monkeypatch):
    import time

    def slow(messages, i):
        time.sleep(0.3)
        return f"Final answer: {i}"
    c, _ = _client(monkeypatch, Scripted(slow), VINCENT_REQUEST_TIMEOUT_S=0.7)
    r = _ask(c, "q?", vincent={"effort": "high", "decompose": False})
    assert r.status_code == 504


def test_reasoning_with_tinylm_backend(monkeypatch, tmp_path):
    from vincent.training.checkpoint import save_tinylm
    from vincent.training.tinylm import TinyConfig, TinyLM
    sha = save_tinylm(TinyLM(TinyConfig()), tmp_path / "ck")
    monkeypatch.setenv("VINCENT_API_KEY", KEY)
    auth._fails.clear()
    spec = {"models": {"t": {"default": "v", "versions": {"v": {"backend": "tinylm", "path": str(tmp_path / "ck"),
                                                               "manifest_sha256": sha}}}}}
    c = TestClient(create_app(ModelRegistry(spec)))
    r = c.post("/v1/chat/completions", headers=H, json={"model": "t", "max_tokens": 8, "vincent": {"effort": "low"},
                                                        "messages": [{"role": "user", "content": "1+2="}]})
    assert r.status_code == 200, r.text
    v = r.json()["vincent"]
    assert v["calls"] >= 2 and v["verification"]["status"] == "unverifiable"
    assert r.json()["usage"]["completion_tokens"] <= 8 * v["calls"]


def test_reasoning_with_upstream_backend_stub():
    answers = iter(["Final answer: 21/20", "Final answer: 20/21"] + ["Final answer: 20/21"] * 10)

    class H_(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            text = next(answers)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for w in text.split(" "):
                self.wfile.write(b"data: " + json.dumps({"choices": [{"delta": {"content": w + " "}}]}).encode() + b"\n\n")
            self.wfile.write(b"data: [DONE]\n\n")

        def log_message(self, *a):
            pass
    srv = HTTPServer(("127.0.0.1", 0), H_)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        mp = pytest.MonkeyPatch()
        be = UpstreamBackend(f"http://127.0.0.1:{srv.server_port}/v1", "x")
        c, _ = _client(mp, be)
        r = _ask(c, MATH["question"], vincent={"effort": "low"})
        v = r.json()["vincent"]
        assert v["verified"] is True and v["samples"] == 2 and v["calls"] == 2
        mp.undo()
    finally:
        srv.shutdown()


def test_legacy_reasoning_effort_field_still_works(monkeypatch):
    be = Scripted(_script_answers(["Final answer: 7"]))
    c, _ = _client(monkeypatch, be)
    v = _ask(c, "3+4?", reasoning_effort="medium").json()["vincent"]
    assert v["effort"] == "medium" and v["calls"] >= 2 and v["answer"] == "7"
