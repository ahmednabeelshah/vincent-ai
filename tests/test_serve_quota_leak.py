"""Regression tests for serving quota reservation leaks in vincent/serve/app.py."""
import json
import threading
import time

import anyio
import pytest
from fastapi.testclient import TestClient

from vincent.serve import auth, create_app
from vincent.serve.backends import BackendBase
from vincent.serve.registry import ModelRegistry
from vincent.serve.usage import key_id

KEY = "sk-quota-leak-test-key"
H = {"Authorization": f"Bearer {KEY}"}


class ScriptedSlow(BackendBase):
    name = "scripted-slow"

    def __init__(self, pieces=10, delay=0.0, reply="Final answer: 4"):
        self.pieces, self.delay, self.reply = pieces, delay, reply
        self.produced = 0
        self.calls = 0
        self.closed = threading.Event()

    def stream(self, messages, max_tokens=256, temperature=0.7, stop=None):
        self.calls += 1
        try:
            for _ in range(self.pieces):
                if self.delay:
                    time.sleep(self.delay)
                self.produced += 1
                yield self.reply + " "
        finally:
            self.closed.set()


class FlakyTokenizer(BackendBase):
    """Fails inside count_tokens either on prompt counting or on final completion counting."""
    name = "flaky-tok"

    def __init__(self, fail_on_calls=(1,)):
        self.fail_on_calls = set(fail_on_calls)
        self.tok_calls = 0

    def count_tokens(self, text: str) -> int:
        self.tok_calls += 1
        if self.tok_calls in self.fail_on_calls:
            raise RuntimeError("secret tokenizer path /srv/internal/tok.json failed")
        return super().count_tokens(text)

    def stream(self, messages, max_tokens=256, temperature=0.7, stop=None):
        yield "alpha "
        yield "beta "


def _app(monkeypatch, backend, **env):
    monkeypatch.setenv("VINCENT_API_KEY", KEY)
    for k in ("VINCENT_CHAT_QUOTAS", "VINCENT_AGENT_USAGE_DB", "VINCENT_AGENT_TOKEN_QUOTA",
              "VINCENT_AGENT_BYTE_QUOTA", "VINCENT_REQUEST_TIMEOUT_S", "VINCENT_MAX_CONCURRENCY",
              "VINCENT_MAX_CONCURRENCY_PER_KEY", "VINCENT_MAX_QUEUE", "VINCENT_REASONING"):
        monkeypatch.delenv(k, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, str(v))
    auth._fails.clear()
    spec = {"models": {"m": {"default": "v1", "versions": {"v1": {"backend": "t"}}}}}
    return create_app(ModelRegistry(spec, factories={"t": lambda **kw: backend}, test_backends=("t",)))


def _drive_asgi(app, body: dict, *, fail_on_start: bool = False, chunks_before_disconnect: int = 0,
                disconnect_after_s: float | None = None):
    """Run one POST /v1/chat/completions directly over ASGI with controlled disconnect timing and
    single-consumer receive() enforcement."""
    raw = json.dumps(body).encode()
    state = {"req": False, "n": 0, "in_receive": 0, "concurrent_receives": 0}

    async def receive():
        state["in_receive"] += 1
        if state["in_receive"] > 1:
            state["concurrent_receives"] += 1
        try:
            if not state["req"]:
                state["req"] = True
                return {"type": "http.request", "body": raw, "more_body": False}
            if disconnect_after_s is not None:
                await anyio.sleep(disconnect_after_s)
                return {"type": "http.disconnect"}
            await anyio.sleep(30)
            return {"type": "http.disconnect"}
        finally:
            state["in_receive"] -= 1

    async def send(msg):
        if fail_on_start and msg["type"] == "http.response.start":
            raise OSError("client disconnected before response start")
        if msg["type"] == "http.response.body" and msg.get("body"):
            state["n"] += 1
            if disconnect_after_s is None and state["n"] > chunks_before_disconnect:
                raise OSError("client disconnected mid-stream")

    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.4"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/v1/chat/completions",
        "raw_path": b"/v1/chat/completions",
        "query_string": b"",
        "root_path": "",
        "client": ("127.0.0.1", 5000),
        "server": ("testserver", 80),
        "headers": [
            (b"authorization", f"Bearer {KEY}".encode()),
            (b"content-type", b"application/json"),
            (b"content-length", str(len(raw)).encode()),
        ],
    }

    async def main():
        try:
            await app(scope, receive, send)
        except Exception:  # noqa: BLE001 - expected simulated disconnect OSError
            pass

    anyio.run(main)
    assert state["concurrent_receives"] == 0, "competing ASGI receive() consumers detected"


def _assert_clean_resources(app):
    assert app.state.limiter.active == 0
    assert app.state.limiter.queue_depth == 0
    assert all(v["refs"] == 0 for v in app.state.registry.loaded().values())


def test_streaming_reasoning_early_disconnect_does_not_leak_quota(monkeypatch):
    """Disconnecting on the opening role chunk (before run_reasoning enters) must release the reservation."""
    be = ScriptedSlow(pieces=2)
    app = _app(monkeypatch, be, VINCENT_CHAT_QUOTAS=1, VINCENT_AGENT_TOKEN_QUOTA=8000, VINCENT_AGENT_BYTE_QUOTA=10 ** 7)
    c = TestClient(app)
    body = {"model": "m", "stream": True, "max_tokens": 128, "vincent": {"effort": "medium"},
            "messages": [{"role": "user", "content": "What is 2+2?"}]}
    for _ in range(5):
        _drive_asgi(app, body, chunks_before_disconnect=0)
    snap = app.state.agent.ledger.snapshot(key_id(KEY))
    assert snap["calls"] == 5 and snap["total_tokens"] == 0 and snap["total_bytes"] == 0
    assert be.calls == 0
    _assert_clean_resources(app)
    # Quota was not leaked: a real reasoning request still fits and succeeds.
    ok = c.post("/v1/chat/completions", headers=H, json={**body, "stream": False})
    assert ok.status_code == 200, ok.text
    _assert_clean_resources(app)


@pytest.mark.parametrize("extra", [{}, {"vincent": {"effort": "low"}}])
def test_streaming_disconnect_before_body_iteration_does_not_leak_quota(monkeypatch, extra):
    """Disconnecting on http.response.start (before agen starts) must still settle quota and release slot/lease."""
    be = ScriptedSlow(pieces=2)
    # effort="low" reserves 6 * (pt_bound + 256 + 96 + 512) = 5,238 tokens; 6,000 allows 1 request at a time
    # so 5 leaked reservations would exhaust the quota immediately.
    app = _app(monkeypatch, be, VINCENT_CHAT_QUOTAS=1, VINCENT_AGENT_TOKEN_QUOTA=6000, VINCENT_AGENT_BYTE_QUOTA=10 ** 7)
    c = TestClient(app)
    body = {"model": "m", "stream": True, "max_tokens": 256,
            "messages": [{"role": "user", "content": "hello"}], **extra}
    for _ in range(5):
        _drive_asgi(app, body, fail_on_start=True)
    snap = app.state.agent.ledger.snapshot(key_id(KEY))
    assert snap["calls"] == 5 and snap["total_tokens"] == 0 and snap["total_bytes"] == 0
    _assert_clean_resources(app)
    ok = c.post("/v1/chat/completions", headers=H, json={**body, "stream": False})
    assert ok.status_code == 200, ok.text
    _assert_clean_resources(app)


@pytest.mark.parametrize("stream", [False, True])
def test_prompt_token_count_error_does_not_leak_quota_or_slot(monkeypatch, stream):
    """If backend.count_tokens fails on the prompt, return sanitized 502 with zero leaked quota, slot or lease."""
    be = FlakyTokenizer(fail_on_calls=(1,))
    app = _app(monkeypatch, be, VINCENT_CHAT_QUOTAS=1, VINCENT_AGENT_TOKEN_QUOTA=600,
               VINCENT_AGENT_BYTE_QUOTA=10 ** 6, VINCENT_MAX_CONCURRENCY=1)
    c = TestClient(app, raise_server_exceptions=False)
    body = {"model": "m", "stream": stream, "max_tokens": 500,
            "messages": [{"role": "user", "content": "hello"}]}
    r = c.post("/v1/chat/completions", headers=H, json=body)
    assert r.status_code == 502 and r.json()["error"]["code"] == "backend_error"
    assert "/srv/internal" not in r.text
    snap = app.state.agent.ledger.snapshot(key_id(KEY))
    assert snap["total_tokens"] == 0 and snap["total_bytes"] == 0
    _assert_clean_resources(app)
    ok = c.post("/v1/chat/completions", headers=H, json={**body, "stream": False})
    assert ok.status_code == 200, ok.text
    _assert_clean_resources(app)


def test_streaming_finally_count_tokens_error_does_not_leak_quota(monkeypatch):
    """An exception from backend.count_tokens inside streaming cleanup must not prevent quota settlement."""
    class FailAfterPrompt(BackendBase):
        name = "fail-after-prompt"

        def __init__(self):
            self.n = 0

        def count_tokens(self, text: str) -> int:
            self.n += 1
            if self.n >= 2:
                raise RuntimeError("count_tokens broke mid-stream")
            return super().count_tokens(text)

        def stream(self, messages, max_tokens=256, temperature=0.7, stop=None):
            yield "hello "

    be = FailAfterPrompt()
    app = _app(monkeypatch, be, VINCENT_CHAT_QUOTAS=1, VINCENT_AGENT_TOKEN_QUOTA=1000,
               VINCENT_AGENT_BYTE_QUOTA=10 ** 6, VINCENT_MAX_CONCURRENCY=1)
    body = {"model": "m", "stream": True, "max_tokens": 900,
            "messages": [{"role": "user", "content": "hi"}]}
    _drive_asgi(app, body, chunks_before_disconnect=10)
    snap = app.state.agent.ledger.snapshot(key_id(KEY))
    assert snap["calls"] == 1
    assert snap["total_tokens"] < 100 and snap["total_bytes"] < 200
    _assert_clean_resources(app)


def test_streaming_reasoning_disconnect_mid_work_cancels_and_settles(monkeypatch):
    """Client disconnect while reasoning runs in a worker thread cancels generation and settles the reservation."""
    be = ScriptedSlow(pieces=30, delay=0.05)
    app = _app(monkeypatch, be, VINCENT_CHAT_QUOTAS=1, VINCENT_AGENT_TOKEN_QUOTA=10 ** 6,
               VINCENT_AGENT_BYTE_QUOTA=10 ** 8, VINCENT_REQUEST_TIMEOUT_S=15)
    body = {"model": "m", "stream": True, "max_tokens": 256,
            "vincent": {"effort": "high", "decompose": False},
            "messages": [{"role": "user", "content": "What is 2+2?"}]}
    t0 = time.monotonic()
    _drive_asgi(app, body, disconnect_after_s=0.15)
    elapsed = time.monotonic() - t0
    assert elapsed < 5.0
    assert be.produced < 30
    snap = app.state.agent.ledger.snapshot(key_id(KEY))
    assert snap["calls"] == 1
    assert snap["total_tokens"] < 2000
    _assert_clean_resources(app)


def test_sqlite_ledger_no_quota_leak_on_early_disconnects(monkeypatch, tmp_path):
    """Persistent SqliteUsageLedger releases reservations cleanly across early disconnects."""
    db = tmp_path / "usage.db"
    be = ScriptedSlow(pieces=2)
    app = _app(monkeypatch, be, VINCENT_CHAT_QUOTAS=1, VINCENT_AGENT_USAGE_DB=str(db),
               VINCENT_AGENT_TOKEN_QUOTA=6000, VINCENT_AGENT_BYTE_QUOTA=10 ** 7)
    c = TestClient(app)
    body = {"model": "m", "stream": True, "max_tokens": 128, "vincent": {"effort": "low"},
            "messages": [{"role": "user", "content": "What is 1+1?"}]}
    for _ in range(4):
        _drive_asgi(app, body, fail_on_start=True)
        _drive_asgi(app, body, chunks_before_disconnect=0)
    snap_before = app.state.agent.ledger.snapshot(key_id(KEY))
    assert snap_before["calls"] == 8 and snap_before["total_tokens"] == 0 and snap_before["total_bytes"] == 0
    ok = c.post("/v1/chat/completions", headers=H, json={**body, "stream": False})
    assert ok.status_code == 200, ok.text
    snap_after = app.state.agent.ledger.snapshot(key_id(KEY))
    assert snap_after["total_tokens"] == ok.json()["usage"]["total_tokens"]
    _assert_clean_resources(app)
