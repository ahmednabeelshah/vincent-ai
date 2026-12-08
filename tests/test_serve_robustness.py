"""Adversarial serving tests for the standalone OpenAI-compatible app (vincent/serve/app.py).

Each test targets a defect found in the audit; all of them failed against f592edb.
"""
import json
import logging
import threading
import time

import anyio
import pytest
from fastapi.testclient import TestClient

from vincent.serve import auth, create_app
from vincent.serve.backends import BackendBase
from vincent.serve.registry import ModelRegistry

KEY = "sk-test-secret-key-123"
H = {"Authorization": f"Bearer {KEY}"}


class Slow(BackendBase):
    """Yields `pieces` words with `delay` seconds between them; records how many were produced."""
    name = "slow"

    def __init__(self, pieces=20, delay=0.0, gate=None, reply="word"):
        self.pieces, self.delay, self.gate, self.reply = pieces, delay, gate, reply
        self.produced = 0
        self.closed = threading.Event()

    def stream(self, messages, max_tokens=256, temperature=0.7, stop=None):
        try:
            if self.gate is not None:
                self.gate.wait(10)
            for _ in range(self.pieces):
                if self.delay:
                    time.sleep(self.delay)
                self.produced += 1
                yield self.reply + " "
        finally:
            self.closed.set()


class Boom(BackendBase):
    name = "boom"

    def stream(self, messages, max_tokens=256, temperature=0.7, stop=None):
        raise RuntimeError(f"upstream rejected key {KEY} at https://user:{KEY}@internal")
        yield ""  # pragma: no cover


def _app(monkeypatch, backend, **env):
    monkeypatch.setenv("VINCENT_API_KEY", KEY)
    for k in ("VINCENT_CHAT_QUOTAS", "VINCENT_AGENT_USAGE_DB", "VINCENT_REQUEST_TIMEOUT_S", "VINCENT_MAX_CONCURRENCY",
              "VINCENT_MAX_CONCURRENCY_PER_KEY", "VINCENT_MAX_BODY_BYTES", "VINCENT_MAX_PROMPT_BYTES", "VINCENT_MAX_TOKENS_CAP"):
        monkeypatch.delenv(k, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, str(v))
    auth._fails.clear()
    spec = {"models": {"m": {"default": "v1", "versions": {"v1": {"backend": "t"}}}}}
    return create_app(ModelRegistry(spec, factories={"t": lambda **kw: backend}, test_backends=("t",)))


def _body(**kw):
    return {"model": "m", "messages": [{"role": "user", "content": "hi"}], **kw}


# ------------------------------------------------------------------ OpenAI compatibility
def test_openai_error_shape_and_validation_status(monkeypatch):
    c = TestClient(_app(monkeypatch, Slow(3)))
    r = c.post("/v1/chat/completions", headers=H, json={"model": "m"})            # no messages
    assert r.status_code == 400
    err = r.json()["error"]
    assert err["type"] == "invalid_request_error" and err["message"]
    r = c.post("/v1/chat/completions", headers=H, json=_body(model="nope"))
    assert r.status_code == 404 and r.json()["error"]["code"] == "model_not_found"


@pytest.mark.parametrize("bad", [{"max_tokens": -5}, {"max_tokens": 0}, {"max_tokens": 10 ** 9}, {"temperature": 7},
                                 {"n": 0}, {"n": 1000}, {"stop": ["a", "b", "c", "d", "e"]}, {"n": 2, "stream": True}])
def test_parameter_bounds_rejected(monkeypatch, bad):
    c = TestClient(_app(monkeypatch, Slow(3)))
    r = c.post("/v1/chat/completions", headers=H, json=_body(**bad))
    assert r.status_code == 400, (bad, r.status_code, r.text)
    assert "error" in r.json()


def test_n_choices_and_length_finish_reason(monkeypatch):
    c = TestClient(_app(monkeypatch, Slow(50)))
    r = c.post("/v1/chat/completions", headers=H, json=_body(n=3, max_tokens=4)).json()
    assert [ch["index"] for ch in r["choices"]] == [0, 1, 2]
    assert all(ch["finish_reason"] == "length" for ch in r["choices"])
    assert 3 <= r["usage"]["completion_tokens"] <= 3 * 4
    r1 = c.post("/v1/chat/completions", headers=H, json=_body(max_tokens=500)).json()
    assert r1["choices"][0]["finish_reason"] == "stop"


def test_max_tokens_enforced_even_if_backend_overruns(monkeypatch):
    c = TestClient(_app(monkeypatch, Slow(400)))
    r = c.post("/v1/chat/completions", headers=H, json=_body(max_tokens=5)).json()
    assert r["usage"]["completion_tokens"] <= 5 and r["choices"][0]["finish_reason"] == "length"


# ------------------------------------------------------------------ auth
def test_bad_auth_openai_error_no_key_leak(monkeypatch, caplog):
    c = TestClient(_app(monkeypatch, Slow(3)))
    caplog.set_level(logging.DEBUG)
    for hdr in ({}, {"Authorization": "Bearer wrong"}, {"Authorization": "Basic " + KEY}, {"Authorization": "Bearer " + KEY + "x"}):
        r = c.post("/v1/chat/completions", headers=hdr, json=_body())
        assert r.status_code == 401 and r.json()["error"]["type"] == "authentication_error"
        assert KEY not in r.text
    assert KEY not in caplog.text


def test_backend_error_is_sanitized(monkeypatch, caplog):
    c = TestClient(_app(monkeypatch, Boom()), raise_server_exceptions=False)
    caplog.set_level(logging.DEBUG)
    r = c.post("/v1/chat/completions", headers=H, json=_body())
    assert r.status_code == 502 and r.json()["error"]["type"] == "backend_error"
    assert KEY not in r.text and "internal" not in r.text and KEY not in caplog.text


# ------------------------------------------------------------------ resource limits
def test_oversized_body_and_prompt_rejected(monkeypatch):
    c = TestClient(_app(monkeypatch, Slow(3), VINCENT_MAX_BODY_BYTES=4096, VINCENT_MAX_PROMPT_BYTES=1024))
    big = c.post("/v1/chat/completions", headers=H, json={"model": "m", "messages": [{"role": "user", "content": "x" * 10000}]})
    assert big.status_code == 413 and big.json()["error"]["code"] == "request_too_large"
    prompt = c.post("/v1/chat/completions", headers=H, json={"model": "m", "messages": [{"role": "user", "content": "y" * 2000}]})
    assert prompt.status_code == 413
    many = c.post("/v1/chat/completions", headers=H, content=b"[" * 3000, )
    assert many.status_code in (400, 413)
    assert c.post("/v1/chat/completions", headers=H, json=_body()).status_code == 200


# ------------------------------------------------------------------ timeouts (slowloris-style backend)
def test_slow_backend_times_out_non_streaming(monkeypatch):
    be = Slow(pieces=40, delay=0.1)
    c = TestClient(_app(monkeypatch, be, VINCENT_REQUEST_TIMEOUT_S=0.5))
    t0 = time.monotonic()
    r = c.post("/v1/chat/completions", headers=H, json=_body(max_tokens=1000))
    assert r.status_code == 504 and r.json()["error"]["code"] == "timeout"
    assert time.monotonic() - t0 < 2.0
    assert be.closed.wait(2) and be.produced < 40                       # generation was stopped, not left running


def test_slow_backend_times_out_streaming(monkeypatch):
    be = Slow(pieces=40, delay=0.1)
    c = TestClient(_app(monkeypatch, be, VINCENT_REQUEST_TIMEOUT_S=0.5))
    t0 = time.monotonic()
    with c.stream("POST", "/v1/chat/completions", headers=H, json=_body(stream=True, max_tokens=1000)) as r:
        lines = [l for l in r.iter_lines() if l.startswith("data:")]
    assert time.monotonic() - t0 < 2.0
    assert lines[-1] == "data: [DONE]"
    assert any("error" in json.loads(l[5:]) for l in lines[:-1])
    assert be.closed.wait(2) and be.produced < 40


# ------------------------------------------------------------------ concurrency limits
def test_concurrency_limit_429_with_retry_after(monkeypatch):
    gate = threading.Event()
    be = Slow(pieces=2, gate=gate)
    app = _app(monkeypatch, be, VINCENT_MAX_CONCURRENCY=1)
    c = TestClient(app)
    first = {}
    t = threading.Thread(target=lambda: first.setdefault("r", c.post("/v1/chat/completions", headers=H, json=_body())))
    t.start()
    for _ in range(100):
        if app.state.limiter.active:
            break
        time.sleep(0.02)
    r = c.post("/v1/chat/completions", headers=H, json=_body())
    gate.set()
    t.join(10)
    assert r.status_code == 429 and int(r.headers["Retry-After"]) >= 1 and r.json()["error"]["type"] == "rate_limit_error"
    assert first["r"].status_code == 200
    assert c.post("/v1/chat/completions", headers=H, json=_body()).status_code == 200     # slot released


def test_many_concurrent_requests_never_exceed_limit(monkeypatch):
    be = Slow(pieces=3, delay=0.02)
    app = _app(monkeypatch, be, VINCENT_MAX_CONCURRENCY=3, VINCENT_MAX_CONCURRENCY_PER_KEY=3)
    c = TestClient(app)
    peak, codes, lock = [0], [], threading.Lock()
    orig = be.stream

    def spy(*a, **kw):
        peak[0] = max(peak[0], app.state.limiter.active)
        yield from orig(*a, **kw)
    be.stream = spy

    def hit():
        code = c.post("/v1/chat/completions", headers=H, json=_body()).status_code
        with lock:
            codes.append(code)
    ts = [threading.Thread(target=hit) for _ in range(16)]
    [t.start() for t in ts]
    [t.join(20) for t in ts]
    assert set(codes) <= {200, 429} and 200 in codes and peak[0] <= 3
    assert app.state.limiter.active == 0


# ------------------------------------------------------------------ disconnect mid-stream
def _drive_disconnect(app, body: dict, chunks_before_disconnect: int = 2):
    """Run one streaming request directly over ASGI; the client goes away after a few body chunks."""
    sent, state = [], {"n": 0}
    raw = json.dumps(body).encode()

    async def receive():
        if not state.get("req"):
            state["req"] = True
            return {"type": "http.request", "body": raw, "more_body": False}
        await anyio.sleep(30)
        return {"type": "http.disconnect"}

    async def send(msg):
        if msg["type"] == "http.response.body" and msg.get("body"):
            state["n"] += 1
            if state["n"] > chunks_before_disconnect:
                raise OSError("client went away")
        sent.append(msg)

    scope = {"type": "http", "asgi": {"version": "3.0", "spec_version": "2.4"}, "http_version": "1.1", "method": "POST",
             "scheme": "http", "path": "/v1/chat/completions", "raw_path": b"/v1/chat/completions", "query_string": b"",
             "root_path": "", "client": ("127.0.0.1", 5000), "server": ("testserver", 80),
             "headers": [(b"authorization", f"Bearer {KEY}".encode()), (b"content-type", b"application/json"),
                         (b"content-length", str(len(raw)).encode())]}

    async def main():
        try:
            await app(scope, receive, send)
        except Exception:  # noqa: BLE001 - OSError / starlette ClientDisconnect
            pass
    anyio.run(main)
    return sent


def test_disconnect_mid_stream_stops_generation_and_settles(monkeypatch):
    be = Slow(pieces=200, delay=0.01)
    app = _app(monkeypatch, be, VINCENT_CHAT_QUOTAS=1, VINCENT_AGENT_TOKEN_QUOTA=100000, VINCENT_AGENT_BYTE_QUOTA=10 ** 7)
    TestClient(app)        # run lifespan-free setup
    _drive_disconnect(app, _body(stream=True, max_tokens=4000))
    assert be.closed.wait(3), "backend generator was never closed after the client disconnected"
    time.sleep(0.3)
    produced = be.produced
    time.sleep(0.3)
    assert be.produced == produced < 200
    from vincent.serve.usage import key_id
    snap = app.state.agent.ledger.snapshot(key_id(KEY))
    assert snap["calls"] == 1                                            # settled exactly once
    assert snap["prompt_bytes"] < 4000                                    # the worst-case reservation was released
    assert app.state.limiter.active == 0


# ------------------------------------------------------------------ model loading / version pinning
def test_checkpoint_hash_mismatch_is_clean_503_and_not_cached(monkeypatch, tmp_path):
    import torch  # noqa: F401
    from vincent.training.checkpoint import save_tinylm
    from vincent.training.tinylm import TinyConfig, TinyLM
    sha = save_tinylm(TinyLM(TinyConfig()), tmp_path / "ck")
    monkeypatch.setenv("VINCENT_API_KEY", KEY)
    auth._fails.clear()
    spec = {"models": {"m": {"default": "good", "versions": {
        "good": {"backend": "tinylm", "path": str(tmp_path / "ck"), "manifest_sha256": sha},
        "bad": {"backend": "tinylm", "path": str(tmp_path / "ck"), "manifest_sha256": "0" * 64}}}}}
    c = TestClient(create_app(ModelRegistry(spec)), raise_server_exceptions=False)
    r = c.post("/v1/chat/completions", headers=H, json=_body(model="m@bad", max_tokens=4))
    assert r.status_code == 503 and r.json()["error"]["code"] == "model_unavailable"
    assert str(tmp_path) not in r.text
    ok = c.post("/v1/chat/completions", headers=H, json=_body(model="m@good", max_tokens=4))
    assert ok.status_code == 200 and ok.json()["model"] == "m@good"


class CancelAware(Slow):
    """Like TransformersBackend: takes the cancel flag and touches it itself when finishing."""

    def stream(self, messages, max_tokens=256, temperature=0.7, stop=None, cancel=None):
        self.cancel = cancel
        try:
            for _ in range(self.pieces):
                if cancel.is_set():
                    return
                if self.delay:
                    time.sleep(self.delay)
                self.produced += 1
                yield "word "
        finally:
            cancel.set()
            self.closed.set()


def test_cancel_aware_backend_completes_and_is_cancelled_on_timeout(monkeypatch):
    be = CancelAware(pieces=3)
    c = TestClient(_app(monkeypatch, be, VINCENT_REQUEST_TIMEOUT_S=3))
    t0 = time.monotonic()
    r = c.post("/v1/chat/completions", headers=H, json=_body())
    assert r.status_code == 200 and r.json()["choices"][0]["message"]["content"].strip() == "word word word"
    assert time.monotonic() - t0 < 2
    slow = CancelAware(pieces=100, delay=0.05)
    c2 = TestClient(_app(monkeypatch, slow, VINCENT_REQUEST_TIMEOUT_S=0.4))
    assert c2.post("/v1/chat/completions", headers=H, json=_body(max_tokens=1000)).status_code == 504
    assert slow.closed.wait(2) and slow.produced < 100


def test_oversized_streamed_body_without_content_length(monkeypatch):
    c = TestClient(_app(monkeypatch, Slow(3), VINCENT_MAX_BODY_BYTES=1000), raise_server_exceptions=False)

    def chunks():
        yield b'{"model":"m","messages":[{"role":"user","content":"'
        for _ in range(50):
            yield b"x" * 100
        yield b'"}]}'
    r = c.post("/v1/chat/completions", headers={**H, "content-type": "application/json"}, content=chunks())
    assert r.status_code == 413 and r.json()["error"]["code"] == "request_too_large"
    bad = c.post("/v1/chat/completions", headers={**H, "content-type": "application/json"}, content=b"{not json")
    assert bad.status_code == 400 and "error" in bad.json()
