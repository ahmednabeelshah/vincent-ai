"""Workspace mode of /v1/agent/runs: operator-fixed multi-file spec + hidden tests, scripted local backend, real sandbox."""
import json
import os
import time

import pytest
from fastapi.testclient import TestClient

from tests.test_workspace_agent import BASE, EXPECTED, HIDDEN, MONEY_FIX, PRICING_FIX, SPEC, TAX_NEW, TASK, git, reply
from vincent.agents.package_checks import load_test_suite, run_hidden_tests
from vincent.serve.app import create_app
from vincent.serve.backends import BackendBase
from vincent.serve.registry import ModelRegistry

KEY = "ws-agent-key"
H = {"Authorization": f"Bearer {KEY}"}
REPLIES = [reply({"src/shop/util/money.py": MONEY_FIX}),
           reply({"src/shop/core/pricing.py": PRICING_FIX, "src/shop/util/tax.py": TAX_NEW})]


class ScriptedJSON(BackendBase):
    name = "scripted-json"

    def __init__(self, replies=None):
        self.replies, self.seen = list(replies if replies is not None else REPLIES), []

    def stream(self, messages, max_tokens=256, temperature=0.0, stop=None):
        self.seen.append(messages)
        yield self.replies.pop(0) if self.replies else "{}"


def make_app(backend):
    spec = {"models": {"vincent-1": {"default": "v1", "versions": {"v1": {"backend": "scripted"}}}}}
    return create_app(ModelRegistry(spec, factories={"scripted": lambda **kw: backend}))


@pytest.fixture
def env(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    for path, source in BASE.items():
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_text(source, encoding="utf-8")
    git(root, "init", "-q")
    git(root, "add", ".")
    git(root, "-c", "user.name=T", "-c", "user.email=t@example.invalid", "commit", "-qm", "fixture")
    hidden = tmp_path / "hidden"
    hidden.mkdir()
    (hidden / "test_shop.py").write_text(HIDDEN, encoding="utf-8")
    (hidden / "expected.json").write_text(json.dumps(EXPECTED), encoding="utf-8")
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps(SPEC))
    for k, v in {"VINCENT_API_KEY": KEY, "VINCENT_AGENT_WORKSPACE": str(root), "VINCENT_AGENT_ENABLED": "1",
                 "VINCENT_AGENT_MODELS": "vincent-1", "VINCENT_AGENT_WORKSPACE_SPEC": str(spec),
                 "VINCENT_AGENT_HIDDEN_TESTS": str(hidden), "VINCENT_AGENT_TELEMETRY": str(tmp_path / "t.jsonl"),
                 "VINCENT_AGENT_USAGE_DB": str(tmp_path / "usage.db"),
                 "VINCENT_AGENT_SESSION_DIR": str(tmp_path)}.items():
        monkeypatch.setenv(k, v)
    for k in ("VINCENT_ALLOW_ANONYMOUS", "VINCENT_REPO_CONTEXT", "VINCENT_AGENT_RESULTSDB"):
        monkeypatch.delenv(k, raising=False)
    from vincent.http_auth import _fails
    _fails.clear()
    return {"root": root, "hidden": hidden, "tmp": tmp_path}


def require_sandbox(env):
    tree = {p: s for p, s in BASE.items() if p.startswith("src/")}
    check = run_hidden_tests(tree, ["src"], load_test_suite(env["hidden"], env["root"]), 10)
    if check.status == "skipped" and os.environ.get("VINCENT_REQUIRE_NAMESPACE_TEST") != "1":
        pytest.skip(check.detail)
    assert check.status == "failed", check.detail


def test_workspace_run_end_to_end_patch_check_telemetry_never_applied(env):
    require_sandbox(env)
    backend = ScriptedJSON()
    c = TestClient(make_app(backend))
    r = c.post("/v1/agent/runs", json={"mode": "workspace", "task": TASK, "wait": True, "seconds": 60}, headers=H)
    assert r.status_code == 200, r.text
    run = r.json()
    assert run["status"] == "passed", run["check"]
    assert run["mode"] == "workspace" and run["path"] is None and run["model_calls"] == 2
    assert run["approved"]["edit"] == sorted(SPEC["edit"]) and run["approved"]["create"] == SPEC["create"]
    assert run["patch"].count("diff --git") == 3 and "+RATE = 0.1" in run["patch"]
    assert [t["call"] for t in run["telemetry"]] == [1, 2] and run["usage"]["completion_bytes"] > 0
    for messages in backend.seen:                      # hidden tests never reach the model
        assert "test_shop" not in messages[-1]["content"] and "11.06" not in messages[-1]["content"]
    # never applied or staged
    assert git(env["root"], "status", "--porcelain") == b"" and not (env["root"] / "src/shop/util/tax.py").exists()
    assert c.get("/v1/agent/usage", headers=H).json()["usage"]["calls"] == 2
    # run record and usage survive a "restart" (new app, same VINCENT_AGENT_USAGE_DB)
    c2 = TestClient(make_app(ScriptedJSON([])))
    again = c2.get(f"/v1/agent/runs/{run['id']}", headers=H)
    assert again.status_code == 200 and again.json()["status"] == "passed" and again.json()["patch"] == run["patch"]
    assert c2.get("/v1/agent/usage", headers=H).json()["usage"]["runs"] == 1
    rows = [json.loads(x) for x in (env["tmp"] / "t.jsonl").read_text().splitlines()]
    assert rows[-1]["mode"] == "workspace" and KEY not in (env["tmp"] / "t.jsonl").read_text()


@pytest.mark.parametrize("body", [
    {"mode": "workspace", "task": TASK, "path": "src/shop/cli.py"},                       # path in workspace mode
    {"mode": "workspace", "task": TASK, "spec": {"edit": ["src/shop/cli.py"]}},
    {"mode": "workspace", "task": TASK, "edit": ["src/shop/cli.py"]},
    {"mode": "workspace", "task": TASK, "create": ["src/evil.py"]},
    {"mode": "workspace", "task": TASK, "roots": [""]},
    {"mode": "workspace", "task": TASK, "hidden_tests": "/tmp"},
    {"mode": "workspace", "task": TASK, "tests_dir": "/tmp"},
    {"mode": "workspace", "task": TASK, "workspace": "/"},
    {"mode": "workspace", "task": TASK, "session_dir": "/tmp"},
    {"mode": "repo", "task": TASK},
    {"task": TASK},                                                                        # file mode needs path
])
def test_client_cannot_widen_or_point_at_paths(env, body):
    backend = ScriptedJSON()
    r = TestClient(make_app(backend)).post("/v1/agent/runs", json={**body, "wait": True}, headers=H)
    assert r.status_code in (400, 422), r.text
    assert backend.seen == []


def test_model_cannot_touch_unapproved_paths(env):
    require_sandbox(env)
    evil = [reply({"src/shop/cli.py": "x = 1\n"}), reply(delete=["src/shop/util/money.py"]),
            reply({"../outside.py": "x = 1\n"})]
    c = TestClient(make_app(ScriptedJSON(evil)))
    run = c.post("/v1/agent/runs", json={"mode": "workspace", "task": TASK, "wait": True}, headers=H).json()
    assert run["status"] == "failed" and run["patch"] == "" and run["model_calls"] >= 2
    assert git(env["root"], "status", "--porcelain") == b""


def test_workspace_mode_unavailable_without_operator_config(env, monkeypatch):
    monkeypatch.delenv("VINCENT_AGENT_HIDDEN_TESTS")
    r = TestClient(make_app(ScriptedJSON())).post("/v1/agent/runs", json={"mode": "workspace", "task": TASK}, headers=H)
    assert r.status_code == 503
    assert TestClient(make_app(ScriptedJSON())).get("/v1/agent/usage", headers=H).json()["usage"]["runs"] == 0


def test_hidden_tests_inside_repo_refused(env, monkeypatch):
    inside = env["root"] / "ht"
    inside.mkdir()
    (inside / "test_x.py").write_text("def test_x():\n    assert True\n")
    monkeypatch.setenv("VINCENT_AGENT_HIDDEN_TESTS", str(inside))
    r = TestClient(make_app(ScriptedJSON())).post("/v1/agent/runs", json={"mode": "workspace", "task": TASK}, headers=H)
    assert r.status_code == 503


def test_persistent_run_quota_enforced_across_apps(env, monkeypatch):
    monkeypatch.setenv("VINCENT_AGENT_RUN_QUOTA", "1")
    c = TestClient(make_app(ScriptedJSON([])))
    run = c.post("/v1/agent/runs", json={"mode": "workspace", "task": TASK}, headers=H).json()
    for _ in range(200):
        if c.get(f"/v1/agent/runs/{run['id']}", headers=H).json()["status"] != "running":
            break
        time.sleep(0.05)
    c2 = TestClient(make_app(ScriptedJSON([])))                       # another worker / after restart
    r = c2.post("/v1/agent/runs", json={"mode": "workspace", "task": TASK}, headers=H)
    assert r.status_code == 429 and "run quota" in r.json()["detail"]


class SlowJSON(ScriptedJSON):
    def stream(self, messages, max_tokens=256, temperature=0.0, stop=None):
        time.sleep(5)
        yield "{}"


def test_workspace_timeout_reported_as_timeout(env, monkeypatch):
    monkeypatch.setenv("VINCENT_AGENT_STEP_SECONDS", "1")
    run = TestClient(make_app(SlowJSON())).post(
        "/v1/agent/runs", json={"mode": "workspace", "task": TASK, "wait": True}, headers=H).json()
    assert run["status"] == "timeout" and run["check"]["status"] == "timeout"


def test_workspace_quota_reported_as_quota_exhausted(env, monkeypatch):
    monkeypatch.setenv("VINCENT_AGENT_TOKEN_QUOTA", "10")          # below one call's worst case
    run = TestClient(make_app(ScriptedJSON())).post(
        "/v1/agent/runs", json={"mode": "workspace", "task": TASK, "wait": True}, headers=H).json()
    assert run["status"] == "quota_exhausted" and run["model_calls"] == 0


def test_run_left_running_by_dead_worker_is_reaped(env, monkeypatch):
    from vincent.serve.usage import SqliteUsageLedger
    ledger = SqliteUsageLedger(str(env["tmp"] / "usage.db"))
    stale = {"id": "run-dead", "object": "agent.run", "status": "running", "model": "vincent-1", "mode": "workspace",
             "path": None, "commit": "0" * 40, "created": int(time.time()) - 3600, "deadline_seconds": 90,
             "patch": "", "check": None, "model_calls": 0, "usage": {}, "_key": None}
    from vincent.serve.usage import key_id
    stale["_key"] = key_id(KEY)
    ledger.save_run(stale)
    fresh = {**stale, "id": "run-live", "created": int(time.time())}
    ledger.save_run(fresh)
    c = TestClient(make_app(ScriptedJSON()))
    dead = c.get("/v1/agent/runs/run-dead", headers=H).json()
    assert dead["status"] == "abandoned" and dead["check"]["status"] == "abandoned"
    assert ledger.load_run("run-dead")["status"] == "abandoned"          # persisted
    assert c.get("/v1/agent/runs/run-live", headers=H).json()["status"] == "running"
