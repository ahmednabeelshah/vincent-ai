import hashlib
import json
import os
import subprocess
import time

import pytest
from fastapi.testclient import TestClient

from vincent.agents.provider import ProviderTimeout, call_with_deadline, registry_provider
from vincent.agents.repository import edit_repository, repository_contract_request
from vincent.code_checks import check_source, load_contract
from vincent.serve.app import create_app
from vincent.serve.backends import BackendBase
from vincent.serve.registry import ModelRegistry
from vincent.serve.usage import QuotaExceeded, UsageLedger

TASK = "Fix the magnitude function for negative integers"
BASE = "def magnitude(x):\n    return x\n"
FIXED = "def magnitude(x):\n    return abs(x)\n"
KEY = "agent-test-key"
H = {"Authorization": f"Bearer {KEY}"}


class Scripted(BackendBase):
    """Deterministic local backend: always proposes the fix (optionally after a delay)."""
    name = "scripted"

    def __init__(self, reply=FIXED, delay=0.0):
        self.reply, self.delay, self.seen = reply, delay, []

    def stream(self, messages, max_tokens=256, temperature=0.0, stop=None):
        self.seen.append(messages)
        time.sleep(self.delay)
        yield "```python\n" + self.reply + "```"


def git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args], stderr=subprocess.PIPE)


def registry():
    spec = {"models": {
        "vincent-1": {"default": "v1", "versions": {"v1": {"backend": "scripted"}}},
        "slow": {"default": "v1", "versions": {"v1": {"backend": "scripted", "delay": 5.0}}},
        "chat": {"default": "v1", "versions": {"v1": {"backend": "mock"}}},
    }}
    return ModelRegistry(spec, factories={"scripted": lambda **kw: Scripted(**kw)})


@pytest.fixture
def env(tmp_path, monkeypatch):
    ws = tmp_path / "ws"
    ws.mkdir()
    git(ws, "init", "-q")
    (ws / "magnitude.py").write_text(BASE)
    git(ws, "add", "magnitude.py")
    git(ws, "-c", "user.name=T", "-c", "user.email=t@example.invalid", "commit", "-qm", "fixture")
    digest = hashlib.sha256(repository_contract_request(TASK, "magnitude.py", BASE).encode()).hexdigest()
    contracts = tmp_path / "contracts.json"
    contracts.write_text(json.dumps({digest: {"entry_point": "magnitude",
                                              "cases": [{"args": [-2], "expected": 2}, {"args": [9], "expected": 9}]}}))
    telemetry = tmp_path / "telemetry.jsonl"
    for k, v in {"VINCENT_CODE_CONTRACTS": str(contracts), "VINCENT_API_KEY": KEY, "VINCENT_AGENT_WORKSPACE": str(ws),
                 "VINCENT_AGENT_ENABLED": "1", "VINCENT_AGENT_MODELS": "vincent-1,slow",
                 "VINCENT_AGENT_TELEMETRY": str(telemetry), "VINCENT_AGENT_RESULTSDB": str(tmp_path / "r.sqlite")}.items():
        monkeypatch.setenv(k, v)
    monkeypatch.delenv("VINCENT_ALLOW_ANONYMOUS", raising=False)
    monkeypatch.delenv("VINCENT_REPO_CONTEXT", raising=False)
    from vincent.http_auth import _fails
    _fails.clear()
    return {"ws": ws, "telemetry": telemetry, "tmp": tmp_path}


def sandbox_or_skip():
    contract = load_contract(repository_contract_request(TASK, "magnitude.py", BASE))
    pre = check_source(FIXED, contract, 5)
    if pre.status == "skipped" and os.environ.get("VINCENT_REQUIRE_NAMESPACE_TEST") != "1":
        pytest.skip(pre.detail)
    assert pre.status == "passed", pre.detail


def client():
    return TestClient(create_app(registry()))


def test_disabled_by_default(env, monkeypatch):
    monkeypatch.delenv("VINCENT_AGENT_ENABLED")
    c = client()
    assert c.post("/v1/agent/runs", json={"task": TASK, "path": "magnitude.py"}, headers=H).status_code == 404
    assert c.get("/v1/agent/usage", headers=H).status_code == 404


def test_auth_required(env):
    c = client()
    assert c.post("/v1/agent/runs", json={"task": TASK, "path": "magnitude.py"}).status_code == 401
    assert c.post("/v1/agent/runs", json={"task": TASK, "path": "magnitude.py"},
                  headers={"Authorization": "Bearer wrong"}).status_code == 401


def test_end_to_end_patch_check_and_telemetry(env):
    sandbox_or_skip()
    c = client()
    r = c.post("/v1/agent/runs", json={"task": TASK, "path": "magnitude.py", "wait": True}, headers=H)
    assert r.status_code == 200, r.text
    run = r.json()
    assert run["status"] == "passed" and run["check"]["status"] == "passed" and run["check"]["suite"]
    assert "+    return abs(x)" in run["patch"] and run["model_calls"] == 1
    assert run["usage"]["total_tokens"] > 0
    # the server never mutates the workspace
    assert (env["ws"] / "magnitude.py").read_text() == BASE and git(env["ws"], "diff", "--cached") == b""
    assert c.get(f"/v1/agent/runs/{run['id']}", headers=H).json()["status"] == "passed"
    usage = c.get("/v1/agent/usage", headers=H).json()
    assert usage["usage"]["runs"] == 1 and usage["usage"]["total_tokens"] == run["usage"]["total_tokens"]
    rows = [json.loads(line) for line in env["telemetry"].read_text().splitlines()]
    assert rows[-1]["event"] == "agent_run" and rows[-1]["status"] == "passed" and KEY not in env["telemetry"].read_text()
    from vincent.improve.resultsdb import ResultsDB
    with ResultsDB(env["tmp"] / "r.sqlite") as db:
        assert db.query(workstream="agent_serving")


def test_async_status_and_other_keys_cannot_read(env, monkeypatch):
    c = client()
    run = c.post("/v1/agent/runs", json={"task": TASK, "path": "magnitude.py"}, headers=H).json()
    for _ in range(100):
        if c.get(f"/v1/agent/runs/{run['id']}", headers=H).json()["status"] != "running":
            break
        time.sleep(0.05)
    monkeypatch.setenv("VINCENT_API_KEY", "other")
    assert c.get(f"/v1/agent/runs/{run['id']}", headers={"Authorization": "Bearer other"}).status_code == 404


@pytest.mark.parametrize("path", ["../magnitude.py", "/etc/passwd.py", ".git/x.py", "missing.py", "magnitude.txt"])
def test_workspace_confinement(env, path):
    r = client().post("/v1/agent/runs", json={"task": TASK, "path": path, "wait": True}, headers=H)
    assert r.status_code == 400


def test_client_cannot_supply_workspace(env):
    r = client().post("/v1/agent/runs", json={"task": TASK, "path": "magnitude.py", "repo": "/"}, headers=H)
    assert r.status_code == 422


def test_quota_exhaustion_429(env, monkeypatch):
    monkeypatch.setenv("VINCENT_AGENT_RUN_QUOTA", "1")
    c = client()
    assert c.post("/v1/agent/runs", json={"task": TASK, "path": "magnitude.py", "wait": True}, headers=H).status_code == 200
    r = c.post("/v1/agent/runs", json={"task": TASK, "path": "magnitude.py"}, headers=H)
    assert r.status_code == 429 and "run quota" in r.json()["detail"]
    assert "quota_exhausted" in env["telemetry"].read_text()


def test_token_quota_exhaustion_429(env, monkeypatch):
    monkeypatch.setenv("VINCENT_AGENT_TOKEN_QUOTA", "1")
    c = client()
    first = c.post("/v1/agent/runs", json={"task": TASK, "path": "magnitude.py", "wait": True}, headers=H).json()
    # The worst-case reservation is refused before the model is called: nothing is overspent.
    assert first["status"] != "passed" and first["model_calls"] == 0
    usage = c.get("/v1/agent/usage", headers=H).json()["usage"]
    assert usage["prompt_tokens"] + usage["completion_tokens"] <= 1 and usage["calls"] == 0


def test_step_deadline_enforced(env, monkeypatch):
    monkeypatch.setenv("VINCENT_AGENT_STEP_SECONDS", "0.3")
    t0 = time.monotonic()
    r = client().post("/v1/agent/runs", json={"task": TASK, "path": "magnitude.py", "model": "slow", "wait": True},
                      headers=H)
    assert time.monotonic() - t0 < 4
    assert r.json()["status"] == "timeout"
    assert "timeout" in env["telemetry"].read_text()


def test_model_must_be_allow_listed(env):
    r = client().post("/v1/agent/runs", json={"task": TASK, "path": "magnitude.py", "model": "chat"}, headers=H)
    assert r.status_code == 400


def test_chat_completions_unaffected(env):
    r = client().post("/v1/chat/completions", json={"model": "chat", "messages": [{"role": "user", "content": "hi"}]},
                      headers=H)
    assert r.status_code == 200 and r.json()["choices"][0]["message"]["content"].startswith("Mock reply")


def test_registry_provider_drives_editor_with_prefix_stable_prompts(env):
    sandbox_or_skip()
    reg = registry()
    ledger = UsageLedger(token_quota=10 ** 6, run_quota=5, byte_quota=10 ** 8)
    provider = registry_provider(reg, "vincent-1", ledger=ledger, key="k")
    result = edit_repository(env["ws"], "magnitude.py", TASK, provider)
    assert result.status == "passed" and ledger.snapshot("k")["calls"] == 1
    sent = reg.get("vincent-1")[1].seen[0]
    user = sent[-1]["content"]
    assert sent[0]["role"] == "system" and list(json.loads(user)) == [
        "task", "target", "repository_context", "candidate", "feedback"]


def test_provider_quota_and_deadline_units():
    ledger = UsageLedger(token_quota=5, run_quota=1, byte_quota=100)
    ledger.start_run("a")
    with pytest.raises(QuotaExceeded):
        ledger.start_run("a")
    ledger.charge("b", prompt_tokens=5)
    with pytest.raises(QuotaExceeded):
        ledger.check("b")
    with pytest.raises(ProviderTimeout):
        call_with_deadline(lambda: time.sleep(1) or {}, 0.05)
    with pytest.raises(ProviderTimeout):
        call_with_deadline(lambda: {}, 0)


def test_concurrent_calls_cannot_overspend_token_quota():
    import threading
    from vincent.serve.usage import QuotaExceeded, UsageLedger
    ledger = UsageLedger(token_quota=1000, run_quota=100, byte_quota=10 ** 9)
    ok, barrier = [], threading.Barrier(16)

    def call():
        barrier.wait()
        try:
            ledger.reserve("k", 300, 10)
        except QuotaExceeded:
            return
        ok.append(1)
        ledger.settle("k", 300, 10, prompt_tokens=250, completion_tokens=50)
    threads = [threading.Thread(target=call) for _ in range(16)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    snap = ledger.snapshot("k")
    assert len(ok) == 3 and snap["prompt_tokens"] + snap["completion_tokens"] <= 1000
