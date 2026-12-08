"""Safe registry hot reload: validation, lineage/hash gates, warm load, leases, refcount unload, rollback, admin API."""
import random
import threading
import time

import pytest
import yaml
from fastapi.testclient import TestClient

from vincent.serve import auth, create_app
from vincent.serve.backends import BackendBase
from vincent.serve.registry import ModelRegistry, ReloadError

KEY = "sk-test-reload-key-123"
ADMIN = "admin-key-abcdefghijklmnop"
H = {"Authorization": f"Bearer {KEY}"}
AH = {"X-Vincent-Admin-Key": ADMIN}


class Echo(BackendBase):
    """Replies with its version; records violations (use after close) and a gate to hold requests in flight."""
    name = "echo"
    built = []
    violations = []

    def __init__(self, tag="v1", delay=0.0, gate=None, fail=False):
        if fail:
            raise RuntimeError("load failed (e.g. missing weights)")
        self.tag, self.delay, self.gate = tag, delay, gate
        self.closed = threading.Event()
        self.entered = threading.Event()
        self.active = 0
        Echo.built.append(self)

    def close(self):
        if self.active:
            Echo.violations.append(f"{self.tag} closed with {self.active} active")
        self.closed.set()

    def stream(self, messages, max_tokens=256, temperature=0.7, stop=None):
        self.active += 1
        try:
            if self.closed.is_set():
                Echo.violations.append(f"{self.tag} used after close")
            self.entered.set()
            if self.gate is not None and messages[-1]["content"] != "ping":
                assert self.gate.wait(10)
            for w in (self.tag, "says", "hi"):
                if self.delay:
                    time.sleep(self.delay)
                yield w + " "
            if self.closed.is_set():
                Echo.violations.append(f"{self.tag} closed during generation")
        finally:
            self.active -= 1


GATES = {}


def _factory(tag="v1", delay=0.0, gate=None, fail=False, **_):
    return Echo(tag, delay, GATES.get(gate), fail)


def _spec(stable, versions=None):
    versions = versions or {v: {"backend": "echo", "tag": v} for v in ("v1", "v2", "v3")}
    return {"models": {"m": {"default": "stable", "aliases": {"stable": stable, "latest": stable}, "versions": versions}}}


def _reg(spec=None, **kw):
    Echo.built.clear()
    Echo.violations.clear()
    return ModelRegistry(spec or _spec("v1"), factories={"echo": _factory}, test_backends=("echo",), **kw)


def _client(monkeypatch, reg, models_file=None, **env):
    monkeypatch.setenv("VINCENT_API_KEY", KEY)
    monkeypatch.setenv("VINCENT_ADMIN_KEY", ADMIN)
    for k in ("VINCENT_CHAT_QUOTAS", "VINCENT_REQUEST_TIMEOUT_S", "VINCENT_MAX_CONCURRENCY",
              "VINCENT_MAX_CONCURRENCY_PER_KEY", "VINCENT_MAX_QUEUE"):
        monkeypatch.delenv(k, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, str(v))
    auth._fails.clear()
    return TestClient(create_app(reg, models_file=models_file))


def _ask(c, model="m", content="hi"):
    return c.post("/v1/chat/completions", headers=H, json={"model": model, "messages": [{"role": "user", "content": content}]})


# ------------------------------------------------------------------ core semantics
def test_inflight_request_finishes_on_old_version_then_old_unloads(monkeypatch):
    GATES["g"] = threading.Event()
    reg = _reg(_spec("v1", {"v1": {"backend": "echo", "tag": "v1", "gate": "g"}, "v2": {"backend": "echo", "tag": "v2"}}))
    c = _client(monkeypatch, reg)
    out = {}
    t = threading.Thread(target=lambda: out.setdefault("r", _ask(c)))
    t.start()
    old = None
    for _ in range(200):
        old = next((b for b in Echo.built if b.tag == "v1" and b.entered.is_set()), None)
        if old:
            break
        time.sleep(0.02)
    assert old is not None
    reg.reload(_spec("v2", {"v1": {"backend": "echo", "tag": "v1-new"}, "v2": {"backend": "echo", "tag": "v2"}}))
    assert _ask(c).json()["choices"][0]["message"]["content"].startswith("v2")      # new traffic: new version
    assert not old.closed.is_set() and reg.loaded().get("m@v1") is None            # retired, still held
    GATES["g"].set()
    t.join(10)
    r = out["r"].json()
    assert r["model"] == "m@v1" and r["choices"][0]["message"]["content"].startswith("v1")
    assert old.closed.wait(5)                                                      # refcount 0 -> unloaded
    assert Echo.violations == []


def test_failed_load_rolls_back_and_discards_new_backends(monkeypatch):
    reg = _reg()
    c = _client(monkeypatch, reg)
    assert _ask(c).json()["model"] == "m@v1"
    bad = _spec("v2", {"v1": {"backend": "echo", "tag": "v1"}, "v2": {"backend": "echo", "tag": "v2"},
                       "v3": {"backend": "echo", "tag": "v3", "fail": True}})
    bad["models"]["m"]["aliases"]["canary"] = "v3"
    gen = reg.generation
    with pytest.raises(ReloadError, match="RuntimeError"):
        reg.reload(bad)
    assert reg.generation == gen and reg.resolve("m") == ("m", "v1")
    v2 = [b for b in Echo.built if b.tag == "v2"]
    assert all(b.closed.is_set() for b in v2)                              # warm-loaded v2 discarded
    assert _ask(c).json()["choices"][0]["message"]["content"].startswith("v1")


@pytest.mark.parametrize("bad", [
    {"models": {}},
    {"models": {"m": {"versions": {"v1": {"backend": "nope"}}, "aliases": {"stable": "v1"}}}},
    {"models": {"m": {"versions": {"v1": {"backend": "echo"}}, "aliases": {"stable": "v9"}}}},
    {"models": {"m": {"default": "v7", "versions": {"v1": {"backend": "echo"}}}}},
    {"models": {"m": {"versions": {"v1": {"backend": "tinylm", "path": "/x"}}, "aliases": {"stable": "v1"}}}},
    {"models": {"m": {"versions": {"v1": {"backend": "echo", "workers": -1}}, "aliases": {"stable": "v1"}}}},
    {"models": {"m@x": {"versions": {"v1": {"backend": "echo"}}, "aliases": {"stable": "v1"}}}},
    {"lineage_db": "/tmp/other.db", "models": {"m": {"versions": {"v1": {"backend": "echo"}}, "aliases": {"stable": "v1"}}}},
    "not a mapping",
])
def test_invalid_specs_refused_without_side_effects(bad):
    reg = _reg()
    reg.get("m")
    with pytest.raises(ReloadError):
        reg.reload(bad)
    assert reg.generation == 0 and reg.resolve("m") == ("m", "v1") and "m@v1" in reg.loaded()


def test_rollback_reload_restores_previous_spec():
    reg = _reg()
    reg.reload(_spec("v2"))
    assert reg.resolve("m") == ("m", "v2")
    reg.rollback_reload("op")
    assert reg.resolve("m") == ("m", "v1") and reg.get("m")[1].tag == "v1"


def test_concurrent_traffic_during_many_swaps(monkeypatch):
    """8 clients hammer the API while the spec is swapped 30 times: no errors, every reply is internally consistent
    (served model id matches the replying backend), no backend is used or closed while in use, all leases drain."""
    reg = _reg(_spec("v1", {v: {"backend": "echo", "tag": v, "delay": 0.002} for v in ("v1", "v2", "v3")}))
    c = _client(monkeypatch, reg, VINCENT_MAX_CONCURRENCY=64, VINCENT_MAX_CONCURRENCY_PER_KEY=64)
    stop, results, errors = threading.Event(), [], []

    def client(i):
        rng = random.Random(i)
        while not stop.is_set():
            stream = rng.random() < 0.4
            body = {"model": "m", "stream": stream, "messages": [{"role": "user", "content": "hi"}]}
            try:
                r = c.post("/v1/chat/completions", headers=H, json=body)
                if r.status_code != 200:
                    errors.append(r.status_code)
                    continue
                if stream:
                    assert "data: [DONE]" in r.text and '"error"' not in r.text, r.text
                    model = r.text.split('"model": "')[1].split('"')[0]
                    content = "".join(x.split('"content": "')[1].split('"')[0] for x in r.text.split("\n\n")
                                      if '"content": "' in x)
                else:
                    model, content = r.json()["model"], r.json()["choices"][0]["message"]["content"]
                results.append((model, content))
            except Exception as e:  # noqa: BLE001
                errors.append(repr(e))
    threads = [threading.Thread(target=client, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    rng = random.Random(0)
    try:
        for i in range(30):
            stable = rng.choice(["v1", "v2", "v3"])
            versions = {v: {"backend": "echo", "tag": v, "delay": 0.002, "rev": i if v == stable else 0}
                        for v in ("v1", "v2", "v3")}
            reg.reload(_spec(stable, versions))      # new rev -> new fingerprint -> fresh warm-loaded backend
            time.sleep(0.03)
    finally:
        stop.set()
    for t in threads:
        t.join(30)
    assert errors == [] and len(results) > 50
    for model, content in results:
        assert content.startswith(model.split("@")[1]), (model, content)
    assert Echo.violations == []
    assert all(v["refs"] == 0 for v in reg.loaded().values())
    live = {id(e.backend) for e in reg._entries.values()}
    assert all(b.closed.is_set() for b in Echo.built if id(b) not in live and b.tag != "ping")


# ------------------------------------------------------------------ lineage + checkpoint gates (real TinyLM weights)
def _ckpt(tmp_path, name="ck", seed=0):
    import torch
    from vincent.training.checkpoint import save_tinylm
    from vincent.training.tinylm import TinyConfig, TinyLM
    torch.manual_seed(seed)
    return save_tinylm(TinyLM(TinyConfig(d=16, layers=1, heads=2, ff=32, max_len=16)), tmp_path / name)


def _lineage_with(ledger, version, sha, promote=True):
    d = "a" * 64
    ledger.append("candidate", "m", version, manifest_sha256=sha, data_sha256=d, config_sha256=d, evidence_sha256=d)
    if promote:
        ledger.append("promote", "m", version, manifest_sha256=sha, data_sha256=d, config_sha256=d, evidence_sha256=d)


def test_non_test_version_requires_lineage_promotion_and_matching_hash(tmp_path):
    from vincent.improve.lineage import LineageLedger
    sha = _ckpt(tmp_path)
    ledger = LineageLedger()
    reg = _reg(lineage=ledger)
    tiny = {"backend": "tinylm", "path": str(tmp_path / "ck"), "manifest_sha256": sha}
    spec = _spec("t1", {"v1": {"backend": "echo"}, "t1": tiny})
    with pytest.raises(ReloadError, match="no lineage promotion record"):
        reg.reload(spec)
    _lineage_with(ledger, "t1", sha, promote=False)                     # candidate only: still refused
    with pytest.raises(ReloadError, match="no lineage promotion record"):
        reg.reload(spec)
    _lineage_with(ledger, "t1", "b" * 64)                               # promoted, but a different manifest
    with pytest.raises(ReloadError, match="manifest pin differs"):
        reg.reload(spec)
    reg2 = _reg(lineage=LineageLedger())
    _lineage_with(reg2.lineage, "t1", sha)
    assert reg2.reload(spec)["ok"] and reg2.get("m")[1].name == "tinylm"
    with pytest.raises(ReloadError, match="lineage ledger"):            # no ledger at all: fail closed
        _reg().reload(spec)


def test_unpromoted_version_cannot_be_added_even_unaliased(tmp_path):
    """A reload must not make an unpromoted non-test version reachable as name@version either."""
    from vincent.improve.lineage import LineageLedger
    sha = _ckpt(tmp_path)
    reg = _reg(lineage=LineageLedger())
    tiny = {"backend": "tinylm", "path": str(tmp_path / "ck"), "manifest_sha256": sha}
    with pytest.raises(ReloadError, match="no lineage promotion record"):
        reg.reload(_spec("v1", {"v1": {"backend": "echo"}, "t1": tiny}))
    assert "m@t1" not in reg.ids()


def test_tampered_checkpoint_with_valid_lineage_is_refused_and_old_spec_kept(tmp_path):
    from vincent.improve.lineage import LineageLedger
    sha = _ckpt(tmp_path)
    reg = _reg(lineage=LineageLedger())
    _lineage_with(reg.lineage, "t1", sha)
    w = tmp_path / "ck" / "weights.safetensors"
    raw = bytearray(w.read_bytes())
    raw[-3] ^= 0xFF
    w.write_bytes(bytes(raw))
    with pytest.raises(ReloadError, match="WeightsPolicyError"):
        reg.reload(_spec("t1", {"v1": {"backend": "echo"}, "t1": {"backend": "tinylm", "path": str(tmp_path / "ck"),
                                                                 "manifest_sha256": sha}}))
    assert reg.resolve("m") == ("m", "v1")


# ------------------------------------------------------------------ admin endpoint
def test_admin_endpoint_auth_and_reload_from_file(monkeypatch, tmp_path):
    f = tmp_path / "models.yaml"
    f.write_text(yaml.safe_dump(_spec("v1")))
    reg = _reg(_spec("v1"))
    c = _client(monkeypatch, reg, models_file=str(f))
    assert c.post("/admin/registry/reload").status_code == 401
    assert c.post("/admin/registry/reload", headers={"X-Vincent-Admin-Key": KEY}).status_code == 401   # API key != admin
    assert c.post("/admin/registry/reload", headers=H).status_code == 401
    f.write_text(yaml.safe_dump(_spec("v2")))
    r = c.post("/admin/registry/reload", headers=AH)
    assert r.status_code == 200 and r.json()["generation"] == 1
    assert _ask(c).json()["model"] == "m@v2"
    f.write_text("models: {m: {versions: {v1: {backend: echo}}, aliases: {stable: nope}}}")
    r = c.post("/admin/registry/reload", headers=AH)
    assert r.status_code == 409 and r.json()["error"]["code"] == "reload_refused"
    f.write_text(": : not yaml : [")
    assert c.post("/admin/registry/reload", headers=AH).status_code == 409
    assert _ask(c).json()["model"] == "m@v2"
    assert c.post("/admin/registry/rollback", headers=AH).status_code == 200
    assert _ask(c).json()["model"] == "m@v1"
    st = c.get("/admin/registry", headers=AH).json()
    assert st["generation"] == 2 and "m@v1" in st["loaded"] and ADMIN not in str(st)
    m = c.get("/metrics", headers=H).text
    assert 'vincent_registry_reloads_total{outcome="ok"} 2' in m and 'outcome="refused"} 2' in m


@pytest.mark.parametrize("admin", ["", "short", KEY])
def test_admin_disabled_without_distinct_strong_key(monkeypatch, admin):
    c = _client(monkeypatch, _reg())
    monkeypatch.setenv("VINCENT_ADMIN_KEY", admin)
    assert c.post("/admin/registry/reload", headers={"X-Vincent-Admin-Key": admin}).status_code == 404
