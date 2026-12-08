"""Killable generation workers: timed-out / cancelled requests must actually stop burning CPU."""
import os
import time

import pytest
from fastapi.testclient import TestClient

from vincent.serve import auth, create_app
from vincent.serve.registry import ModelRegistry
from vincent.serve.workers import ProcessBackend, WorkerFailure

KEY = "sk-test-worker-key-123"
H = {"Authorization": f"Bearer {KEY}"}


def _alive(pid):
    try:
        with open(f"/proc/{pid}/stat") as f:
            return f.read().split(")")[1].split()[0] not in ("Z", "X")
    except FileNotFoundError:
        return False


def _cpu_seconds(pid):
    with open(f"/proc/{pid}/stat") as f:
        fields = f.read().split(")")[1].split()
    return (int(fields[11]) + int(fields[12])) / os.sysconf("SC_CLK_TCK")


def _app(monkeypatch, backend, **env):
    monkeypatch.setenv("VINCENT_API_KEY", KEY)
    for k in ("VINCENT_CHAT_QUOTAS", "VINCENT_REQUEST_TIMEOUT_S", "VINCENT_MAX_QUEUE"):
        monkeypatch.delenv(k, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, str(v))
    auth._fails.clear()
    spec = {"models": {"m": {"default": "v1", "versions": {"v1": {"backend": "p"}}}}}
    return TestClient(create_app(ModelRegistry(spec, factories={"p": lambda **kw: backend}, test_backends=("p",))))


def _ask(c, content, stream=False):
    return c.post("/v1/chat/completions", headers=H,
                  json={"model": "m", "stream": stream, "messages": [{"role": "user", "content": content}]})


def test_timed_out_blocking_generation_is_killed_and_cpu_stops(monkeypatch, tmp_path):
    prog = tmp_path / "progress"
    b = ProcessBackend("_worker_helpers:busy", (str(prog),), workers=1, name="busy", grace_s=0.3)
    try:
        c = _app(monkeypatch, b, VINCENT_REQUEST_TIMEOUT_S=1)
        pid = b.pids()[0]
        t0 = time.monotonic()
        r = _ask(c, "60")                                  # 60 s of CPU in ONE blocking call
        assert r.status_code == 504 and time.monotonic() - t0 < 5
        for _ in range(100):
            if not _alive(pid):
                break
            time.sleep(0.05)
        assert not _alive(pid), "worker still running after the request timed out"
        snap = prog.read_text()
        assert snap.startswith(str(pid))                   # the busy loop really ran in that worker
        time.sleep(0.5)
        assert prog.read_text() == snap                    # ...and made no progress since: compute is freed
        assert b.stats["killed"] == 1
        for _ in range(200):                               # replacement worker restores capacity
            if b.pids() and b.pids()[0] != pid:
                break
            time.sleep(0.05)
        new = b.pids()[0]
        assert new != pid and _alive(new)
        cpu0 = _cpu_seconds(new)
        r = _ask(c, "0")
        assert r.status_code == 200 and r.json()["choices"][0]["message"]["content"] == "done"
        time.sleep(0.3)
        assert _cpu_seconds(new) - cpu0 < 0.3              # idle worker burns nothing
    finally:
        b.close()
    assert not any(_alive(p) for p in b.pids())


def test_in_process_thread_keeps_burning_cpu_for_contrast(monkeypatch, tmp_path):
    """The old path: a thread blocked in one backend call cannot be stopped; progress continues after the 504."""
    import _worker_helpers as W
    prog = tmp_path / "progress"
    c = _app(monkeypatch, W.Busy(str(prog)), VINCENT_REQUEST_TIMEOUT_S=0.5)
    assert _ask(c, "2.5").status_code == 504
    time.sleep(0.3)
    a = prog.read_text()
    time.sleep(0.5)
    assert prog.read_text() != a                           # still computing for nobody
    time.sleep(2.0)


def test_client_disconnect_stops_cooperatively_and_worker_is_reused(monkeypatch):
    b = ProcessBackend("_worker_helpers:ticker", (500, 0.01), workers=1, name="ticker")
    try:
        c = _app(monkeypatch, b)
        pid = b.pids()[0]
        from test_serve_robustness import KEY as RKEY, _drive_disconnect
        monkeypatch.setenv("VINCENT_API_KEY", RKEY)
        _drive_disconnect(c.app, {"model": "m", "stream": True, "max_tokens": 4000,
                                  "messages": [{"role": "user", "content": "go"}]}, 4)
        monkeypatch.setenv("VINCENT_API_KEY", KEY)
        for _ in range(100):
            if b.stats["cooperative_stops"] or b.stats["killed"]:
                break
            time.sleep(0.05)
        assert b.stats["cooperative_stops"] == 1 and b.stats["killed"] == 0
        assert b.pids() == [pid]
        r = c.post("/v1/chat/completions", headers=H, json={"model": "m", "max_tokens": 3,
                                                             "messages": [{"role": "user", "content": "go"}]})
        assert r.status_code == 200 and r.json()["choices"][0]["finish_reason"] == "length"
        assert b.pids() == [pid]                            # max_tokens cut: stopped cooperatively, same worker
    finally:
        b.close()


def test_worker_crash_is_a_sanitized_502_and_worker_is_replaced(monkeypatch):
    b = ProcessBackend("_worker_helpers:crash", (), workers=1, name="crash")
    try:
        c = _app(monkeypatch, b)
        pid = b.pids()[0]
        r = _ask(c, "crash")
        assert r.status_code == 502 and "crash" not in r.json()["error"]["message"]
        assert b.stats["crashed"] == 1
        for _ in range(200):
            if b.pids() and b.pids()[0] != pid:
                break
            time.sleep(0.05)
        assert _ask(c, "hello").json()["choices"][0]["message"]["content"] == "alive"
    finally:
        b.close()


def test_broken_backend_fails_the_load_without_leaking_details():
    with pytest.raises(WorkerFailure) as e:
        ProcessBackend("_worker_helpers:broken", (), workers=1)
    assert "secret" not in str(e.value) and "RuntimeError" in str(e.value)


def test_registry_workers_serve_real_tinylm_and_unload_on_reload(tmp_path, monkeypatch):
    import torch
    from vincent.improve.lineage import LineageLedger
    from vincent.training.checkpoint import save_tinylm
    from vincent.training.tinylm import TinyConfig, TinyLM
    torch.manual_seed(0)
    sha = save_tinylm(TinyLM(TinyConfig(d=16, layers=1, heads=2, ff=32, max_len=32)), tmp_path / "ck")
    tiny = {"backend": "tinylm", "path": str(tmp_path / "ck"), "manifest_sha256": sha, "max_new": 8}
    spec = {"models": {"t": {"default": "v1", "versions": {"v1": dict(tiny, workers=2), "v0": {"backend": "mock"}}}}}
    reg = ModelRegistry(spec, lineage=LineageLedger())
    monkeypatch.setenv("VINCENT_API_KEY", KEY)
    monkeypatch.delenv("VINCENT_CHAT_QUOTAS", raising=False)
    auth._fails.clear()
    c = TestClient(create_app(reg))
    r = c.post("/v1/chat/completions", headers=H, json={"model": "t", "max_tokens": 8, "temperature": 0,
                                                         "messages": [{"role": "user", "content": "1+2="}]}).json()
    text = r["choices"][0]["message"]["content"]
    assert r["usage"]["completion_tokens"] == len(text.encode()) <= 8       # exact byte-level accounting in parent
    backend = reg.get("t")[1]
    assert isinstance(backend, ProcessBackend) and len(backend.pids()) == 2
    pids = backend.pids()
    reg.reload({"models": {"t": {"default": "v0", "versions": {"v0": {"backend": "mock"}}}}})
    for _ in range(100):
        if not any(_alive(p) for p in pids):
            break
        time.sleep(0.05)
    assert not any(_alive(p) for p in pids)                                  # retired + idle -> workers stopped
