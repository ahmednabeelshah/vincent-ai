"""Production readiness: fair scheduling, observability, secure weights, randomized streaming/accounting invariants."""
import json
import logging
import os
import random
import threading
import time

import pytest
from fastapi.testclient import TestClient

from vincent.serve import auth, create_app
from vincent.serve import governor as G
from vincent.serve import obs
from vincent.serve.backends import BackendBase
from vincent.serve.registry import ModelRegistry
from vincent.serve.usage import key_id

KEY = "sk-test-prod-key-123456"
H = {"Authorization": f"Bearer {KEY}"}


class Words(BackendBase):
    name = "words"

    def __init__(self, n=30, delay=0.0, gate=None):
        self.n, self.delay, self.gate = n, delay, gate

    def stream(self, messages, max_tokens=256, temperature=0.7, stop=None):
        if self.gate is not None:
            assert self.gate.wait(10)
        rng = random.Random(messages[-1]["content"])
        for i in range(self.n):
            if self.delay:
                time.sleep(self.delay)
            yield rng.choice(["alpha ", "beta ", "gamma ", "STOP ", "delta, ", "é ", "x"])


def _app(monkeypatch, backend, **env):
    monkeypatch.setenv("VINCENT_API_KEY", KEY)
    for k in ("VINCENT_CHAT_QUOTAS", "VINCENT_AGENT_USAGE_DB", "VINCENT_REQUEST_TIMEOUT_S", "VINCENT_MAX_CONCURRENCY",
              "VINCENT_MAX_CONCURRENCY_PER_KEY", "VINCENT_MAX_QUEUE", "VINCENT_QUEUE_TIMEOUT_S", "VINCENT_KEY_PRIORITIES"):
        monkeypatch.delenv(k, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, str(v))
    auth._fails.clear()
    spec = {"models": {"m": {"default": "v1", "versions": {"v1": {"backend": "t"}}}}}
    return create_app(ModelRegistry(spec, factories={"t": lambda **kw: backend}, test_backends=("t",)))


# ------------------------------------------------------------------ scheduler
def _wait_queued(s, n):
    for _ in range(400):
        if s.queue_depth >= n:
            return
        time.sleep(0.005)
    raise AssertionError("not queued")


def test_scheduler_round_robin_across_keys_and_priority():
    s = G.Scheduler(total=1, per_key=4, max_queue=10, queue_timeout_s=10)
    hold = s.acquire("A")
    order, threads = [], []

    def go(kid, prio=0):
        rel = s.acquire(kid, prio)
        order.append(kid)
        rel()
    for i, kid in enumerate(["A", "A", "A", "B", "B", "C"]):
        t = threading.Thread(target=go, args=(kid,))
        t.start()
        threads.append(t)
        _wait_queued(s, i + 1)
    t = threading.Thread(target=go, args=("P", 5))       # higher priority jumps the whole queue
    t.start()
    threads.append(t)
    _wait_queued(s, 7)
    hold()
    for t in threads:
        t.join(5)
    assert order[0] == "P"
    # A was granted last (it holds the initial slot): B and C go before A's backlog, then keys alternate
    assert order[1:4] == ["B", "C", "A"] and order[4:] == ["B", "A", "A"], order
    assert s.active == 0 and s.queue_depth == 0


def test_scheduler_bounded_queue_and_timeout():
    s = G.Scheduler(total=1, per_key=1, max_queue=1, queue_timeout_s=0.2)
    rel = s.acquire("A")
    t0 = time.monotonic()
    with pytest.raises(G.ApiError) as e:                  # queued, then times out
        s.acquire("B")
    assert e.value.code == "queue_timeout" and e.value.status == 429 and 0.15 < time.monotonic() - t0 < 2
    th = threading.Thread(target=lambda: pytest.raises(G.ApiError, s.acquire, "C"))
    th.start()
    _wait_queued(s, 1)
    with pytest.raises(G.ApiError) as e:                  # queue full -> immediate 429
        s.acquire("D")
    assert e.value.code == "queue_full" and e.value.headers["Retry-After"]
    th.join(5)
    rel()
    assert s.stats["rejected_full"] == 1 and s.stats["rejected_timeout"] == 2 and s.active == 0


def test_priority_header_can_only_lower(monkeypatch):
    monkeypatch.setenv("VINCENT_KEY_PRIORITIES", "kid1:5,kid2:-1")
    assert G.priority_for("kid1", None) == 5 and G.priority_for("kid1", "9") == 5 and G.priority_for("kid1", "1") == 1
    assert G.priority_for("kid2", "100") == -1 and G.priority_for("other", "3") == 0 and G.priority_for("x", "bad") == 0


def test_app_queue_full_answers_429_with_retry_after(monkeypatch):
    gate = threading.Event()
    app = _app(monkeypatch, Words(3, gate=gate), VINCENT_MAX_CONCURRENCY=1, VINCENT_MAX_QUEUE=2,
               VINCENT_QUEUE_TIMEOUT_S=10)
    c = TestClient(app)
    body = {"model": "m", "messages": [{"role": "user", "content": "hi"}]}
    res = []
    ts = [threading.Thread(target=lambda: res.append(c.post("/v1/chat/completions", headers=H, json=body).status_code))
          for _ in range(3)]
    for t in ts:
        t.start()
    for _ in range(400):
        if app.state.limiter.active == 1 and app.state.limiter.queue_depth == 2:
            break
        time.sleep(0.01)
    r = c.post("/v1/chat/completions", headers=H, json=body)
    assert r.status_code == 429 and r.json()["error"]["code"] == "queue_full" and r.headers["retry-after"]
    m = c.get("/metrics", headers=H).text
    assert "vincent_queue_depth 2" in m and "vincent_inflight_requests 1" in m
    gate.set()
    for t in ts:
        t.join(10)
    assert res == [200, 200, 200]


# ------------------------------------------------------------------ observability
def test_metrics_request_id_and_no_secrets(monkeypatch):
    c = TestClient(_app(monkeypatch, Words(5)))
    assert c.get("/metrics").status_code == 401
    r = c.post("/v1/chat/completions", headers={**H, "X-Request-ID": "abc-123"},
               json={"model": "m", "messages": [{"role": "user", "content": "hi"}]})
    assert r.headers["x-request-id"] == "abc-123"
    r = c.post("/v1/chat/completions", headers={**H, "X-Request-ID": "bad id\x01" + "x" * 100},
               json={"model": "nope", "messages": [{"role": "user", "content": "hi"}]})
    assert r.status_code == 404 and len(r.headers["x-request-id"]) == 32           # replaced, not echoed
    m = c.get("/metrics", headers=H).text
    assert 'vincent_http_requests_total{route="/v1/chat/completions",status="200"} 1' in m
    assert 'vincent_http_request_duration_seconds_bucket{route="/v1/chat/completions",le="+Inf"} 2' in m
    assert 'vincent_tokens_total{kind="completion",model="m@v1"}' in m
    assert 'vincent_errors_total{code="model_not_found",status="404"} 1' in m
    assert "# TYPE vincent_http_request_duration_seconds histogram" in m
    assert KEY not in m and key_id(KEY) not in m


def test_json_logs_carry_request_id_and_redact_secrets():
    rec = logging.LogRecord("vincent.serve", logging.INFO, __file__, 1, "upstream said Bearer %s and sk-abcdefghijk",
                            (KEY,), None)
    token = obs.request_id.set("rid-7")
    try:
        d = json.loads(obs.JsonFormatter().format(rec))
    finally:
        obs.request_id.reset(token)
    assert d["request_id"] == "rid-7" and d["level"] == "info"
    assert KEY not in d["msg"] and "sk-abcdefghijk" not in d["msg"] and "[REDACTED]" in d["msg"]


def test_access_log_is_structured(monkeypatch, caplog):
    c = TestClient(_app(monkeypatch, Words(5)))
    caplog.set_level(logging.INFO, logger="vincent.access")
    c.post("/v1/chat/completions", headers={**H, "X-Request-ID": "req-42"},
           json={"model": "m", "messages": [{"role": "user", "content": "secret prompt"}]})
    recs = [r for r in caplog.records if r.name == "vincent.access"]
    assert recs and recs[-1].request_id == "req-42" and recs[-1].status == 200 and recs[-1].latency_ms >= 0
    line = obs.JsonFormatter().format(recs[-1])
    assert "secret prompt" not in line and KEY not in line and json.loads(line)["route"] == "/v1/chat/completions"


# ------------------------------------------------------------------ secure weights
def _tiny_ckpt(tmp_path):
    import torch
    from vincent.training.checkpoint import save_tinylm
    from vincent.training.tinylm import TinyConfig, TinyLM
    torch.manual_seed(0)
    return save_tinylm(TinyLM(TinyConfig(d=16, layers=1, heads=2, ff=32, max_len=16)), tmp_path / "ck")


def test_weights_policy(tmp_path, monkeypatch):
    from vincent.serve.weights import WeightsPolicyError, check_weights_dir
    from vincent.training.checkpoint import load_tinylm, write_manifest
    sha = _tiny_ckpt(tmp_path)
    d = tmp_path / "ck"
    assert not list(d.glob("*.pt")) and list(d.glob("*.safetensors"))
    check_weights_dir(d, sha, "vincent-tinylm")
    with pytest.raises(WeightsPolicyError, match="pinned"):
        check_weights_dir(d, None)
    monkeypatch.setenv("VINCENT_WEIGHTS_ROOTS", str(tmp_path / "elsewhere"))
    with pytest.raises(WeightsPolicyError, match="outside"):
        check_weights_dir(d, sha)
    monkeypatch.setenv("VINCENT_WEIGHTS_ROOTS", str(tmp_path))
    check_weights_dir(d, sha)
    monkeypatch.setenv("VINCENT_WEIGHTS_READONLY", "1")
    with pytest.raises(WeightsPolicyError, match="writable"):
        check_weights_dir(d, sha)
    for p in [*d.iterdir(), d]:
        os.chmod(p, 0o555 if p.is_dir() else 0o444)
    try:
        check_weights_dir(d, sha)
    finally:
        for p in [d, *d.iterdir()]:
            os.chmod(p, 0o755 if p.is_dir() else 0o644)
    monkeypatch.delenv("VINCENT_WEIGHTS_READONLY")
    # a pickle checkpoint, even correctly hashed in the manifest, is refused by the policy and by load_tinylm
    import torch
    from vincent.training.tinylm import TinyConfig, TinyLM
    p = tmp_path / "pk"
    p.mkdir()
    torch.save({"model": TinyLM(TinyConfig(d=16, layers=1, heads=2, ff=32, max_len=16)).state_dict()}, p / "weights.pt")
    psha = write_manifest(p, "vincent-tinylm", {"d": 16, "layers": 1, "heads": 2, "ff": 32, "max_len": 16})
    with pytest.raises(WeightsPolicyError, match="pickle"):
        check_weights_dir(p, psha)
    from vincent.training.checkpoint import CheckpointError
    with pytest.raises(CheckpointError, match="pickle"):
        load_tinylm(p, psha)
    reg = ModelRegistry({"models": {"t": {"default": "v", "versions": {"v": {"backend": "tinylm", "path": str(p),
                                                                              "manifest_sha256": psha}}}}})
    with pytest.raises(WeightsPolicyError):
        reg.get("t")
    os.symlink("/etc/hostname", d / "leak.txt")
    with pytest.raises(WeightsPolicyError, match="symlink"):
        check_weights_dir(d, sha)


def test_transformers_registry_refuses_unpinned_and_pickle(tmp_path):
    pytest.importorskip("transformers")
    from vincent.serve.weights import WeightsPolicyError
    reg = ModelRegistry({"models": {"h": {"default": "v", "versions": {"v": {"backend": "transformers",
                                                                               "path": str(tmp_path)}}}}})
    with pytest.raises(WeightsPolicyError, match="pinned"):
        reg.get("h")
    from vincent.training.checkpoint import write_manifest
    (tmp_path / "pytorch_model.bin").write_bytes(b"\x80\x04K\x01.")
    sha = write_manifest(tmp_path, "hf")
    reg.spec["models"]["h"]["versions"]["v"]["manifest_sha256"] = sha
    with pytest.raises(WeightsPolicyError, match="pickle"):
        reg.get("h")


# ------------------------------------------------------------------ randomized streaming / cancellation / accounting
def _parse_stream(text):
    content, usage, finish, err = "", None, None, None
    for block in text.split("\n\n"):
        if not block.startswith("data: ") or block == "data: [DONE]":
            continue
        d = json.loads(block[6:])
        if "error" in d:
            err = d["error"]
            continue
        ch = d["choices"][0]
        content += ch["delta"].get("content", "")
        finish = ch["finish_reason"] or finish
        usage = d.get("usage") or usage
    return content, usage, finish, err


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_randomized_streaming_and_accounting_invariants_under_load(monkeypatch, seed):
    """Property-style (hypothesis is not installed): random max_tokens / stop / stream / n mixes from 6 concurrent
    clients. Invariants per response: completion_tokens == count_tokens(content) <= max_tokens*n, no stop string in
    the content, finish_reason consistent; globally: the quota ledger equals the sum of reported usage exactly (every
    reservation settled), no slot or lease leaks."""
    be = Words(40)
    app = _app(monkeypatch, be, VINCENT_CHAT_QUOTAS=1, VINCENT_AGENT_TOKEN_QUOTA=10 ** 9,
               VINCENT_AGENT_BYTE_QUOTA=10 ** 10, VINCENT_MAX_CONCURRENCY=4, VINCENT_MAX_QUEUE=64)
    c = TestClient(app)
    totals, problems, lock = {"pt": 0, "ct": 0}, [], threading.Lock()

    def client(i):
        rng = random.Random(seed * 100 + i)
        for _ in range(25):
            mt = rng.choice([1, 2, 3, 5, 8, 50, 400])
            stop = rng.choice([None, "STOP", ["STOP", ","], "a"])
            stream = rng.random() < 0.5
            n = 1 if stream else rng.choice([1, 1, 2, 3])
            prompt = "".join(rng.choice("abcdefgh é") for _ in range(rng.randint(1, 30))).strip() or "x"
            body = {"model": "m", "max_tokens": mt, "stop": stop, "stream": stream, "n": n,
                    "messages": [{"role": "user", "content": prompt}]}
            r = c.post("/v1/chat/completions", headers=H, json=body)
            if r.status_code != 200:
                problems.append(("status", r.status_code, r.text[:200]))
                continue
            stops = [stop] if isinstance(stop, str) else (stop or [])
            if stream:
                content, usage, finish, err = _parse_stream(r.text)
                contents, fins = [content], [finish]
                if err:
                    problems.append(("stream error", err))
                    continue
            else:
                d = r.json()
                usage, contents = d["usage"], [ch["message"]["content"] for ch in d["choices"]]
                fins = [ch["finish_reason"] for ch in d["choices"]]
            ct = sum(be.count_tokens(x) if x else 0 for x in contents)
            if usage["completion_tokens"] != ct or any((be.count_tokens(x) if x else 0) > mt for x in contents):
                problems.append(("tokens", mt, usage, contents))
            if any(s in x for x in contents for s in stops):
                problems.append(("stop leaked", stops, contents))
            for x, f in zip(contents, fins):
                k = be.count_tokens(x) if x else 0
                if f not in ("stop", "length") or (f == "length" and x and k != mt) or k > mt:
                    problems.append(("finish", f, mt, x))
            if usage["total_tokens"] != usage["prompt_tokens"] + usage["completion_tokens"]:
                problems.append(("total", usage))
            with lock:
                totals["pt"] += usage["prompt_tokens"]
                totals["ct"] += usage["completion_tokens"]
    ts = [threading.Thread(target=client, args=(i,)) for i in range(6)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(120)
    assert problems == []
    snap = app.state.agent.ledger.snapshot(key_id(KEY))
    assert snap["prompt_tokens"] == totals["pt"] and snap["completion_tokens"] == totals["ct"]
    assert snap["calls"] == 150
    assert app.state.limiter.active == 0 and app.state.limiter.queue_depth == 0
    assert all(v["refs"] == 0 for v in app.state.registry.loaded().values())
    m = c.get("/metrics", headers=H).text
    tok = [line for line in m.splitlines() if line.startswith('vincent_tokens_total{kind="completion"')]
    assert tok and float(tok[0].split()[-1]) == totals["ct"]


def test_random_disconnects_release_everything(monkeypatch):
    from test_serve_robustness import KEY as RKEY, _drive_disconnect
    be = Words(400, delay=0.002)
    app = _app(monkeypatch, be, VINCENT_CHAT_QUOTAS=1, VINCENT_AGENT_TOKEN_QUOTA=10 ** 9,
               VINCENT_AGENT_BYTE_QUOTA=10 ** 10)
    monkeypatch.setenv("VINCENT_API_KEY", RKEY)
    TestClient(app)
    rng = random.Random(7)
    for i in range(12):
        _drive_disconnect(app, {"model": "m", "stream": True, "max_tokens": 4000,
                                "messages": [{"role": "user", "content": f"p{i}"}]}, rng.randint(1, 6))
    for _ in range(100):
        if app.state.limiter.active == 0:
            break
        time.sleep(0.02)
    snap = app.state.agent.ledger.snapshot(key_id(RKEY))
    assert snap["calls"] == 12 and snap["prompt_bytes"] < 12 * 100       # every worst-case reservation released
    assert app.state.limiter.active == 0
    assert all(v["refs"] == 0 for v in app.state.registry.loaded().values())


def test_batching_tinylm_matches_unbatched_and_actually_batches():
    import torch
    from vincent.serve.backends import MicroBatchingTinyLMBackend, TinyLMBackend
    from vincent.training.tinylm import TinyConfig, TinyLM
    torch.manual_seed(0)
    m = TinyLM(TinyConfig(d=32, layers=1, heads=2, ff=64, max_len=48)).eval()
    plain, batched = TinyLMBackend(m, 12), MicroBatchingTinyLMBackend(m, 12, max_batch=8, window_s=0.02)
    prompts = [f"{i}+{i * 3}=" * (1 + i % 3) for i in range(12)]
    want = ["".join(plain.stream([{"role": "user", "content": p}], 12, 0.0)) for p in prompts]
    got = [None] * len(prompts)

    def one(i):
        got[i] = "".join(batched.stream([{"role": "user", "content": prompts[i]}], 12 - i % 4, 0.0))
    ts = [threading.Thread(target=one, args=(i,)) for i in range(len(prompts))]
    for t in ts:
        t.start()
    for t in ts:
        t.join(30)
    assert got == [w[:12 - i % 4] for i, w in enumerate(want)]
    assert max(batched.batches) > 1 and max(batched.batches) <= 8 and sum(batched.batches) == 12
