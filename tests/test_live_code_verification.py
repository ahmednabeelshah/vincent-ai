import hashlib
import json
import os
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

import orchestrator
from vincent import code_checks, http_auth

QUESTION = "Write a production-ready Python function abs_value(x) that returns abs(x)."
WRONG = "```python\ndef abs_value(x):\n    return x\n```"
RIGHT = "```python\ndef abs_value(x):\n    return abs(x)\n```"


@pytest.fixture
def contract(tmp_path, monkeypatch):
    path = tmp_path / "contracts.json"
    path.write_text(json.dumps({hashlib.sha256(QUESTION.encode()).hexdigest(): {
        "entry_point": "abs_value",
        "cases": [{"args": [3], "expected": 3}, {"args": [-4], "expected": 4}],
    }}))
    monkeypatch.setenv("VINCENT_CODE_CONTRACTS", str(path))
    return code_checks.load_contract(QUESTION)


@pytest.fixture
def provider(monkeypatch):
    monkeypatch.setattr(orchestrator, "available_models", lambda: ["qwen3"])
    monkeypatch.setattr(orchestrator, "is_available", lambda _: True)
    monkeypatch.delenv("VINCENT_CODE_CONTRACTS", raising=False)


@pytest.mark.parametrize("mode", ["pro", "xl", "manual"])
def test_wrong_code_with_model_approval_stays_unverified(provider, monkeypatch, mode):
    def generate(key, messages, **kwargs):
        prompt = messages[-1]["content"]
        if prompt.startswith("STAGE: AUDITOR"):
            return "VERDICT: PASS"
        if prompt.startswith("Review the draft"):
            return "APPROVED"
        return WRONG

    monkeypatch.setattr(orchestrator, "call_model", generate)
    result = orchestrator.chat(QUESTION, model="qwen3" if mode == "manual" else "auto",
                               verify=True, fast_audit=mode == "pro", frontier_mode=mode == "xl")
    assert result["reply"] == WRONG
    assert result["verification"]["status"] == "skipped"
    assert result["verification"]["verdict"] in ("PASS", "approved")
    assert result["verified"] is False
    assert result["memory"]["saved"] is False


@pytest.mark.parametrize("repair_works", [False, True])
def test_correction_must_pass_retest(provider, contract, monkeypatch, repair_works):
    checked = []

    def evaluate(reply, suite, seconds):
        assert suite == contract
        checked.append(reply)
        status = "passed" if reply == RIGHT else "failed"
        return code_checks.Check(status, "Independent check result", suite[2])

    def generate(key, messages, **kwargs):
        prompt = messages[-1]["content"]
        if prompt.startswith("Repair the Python"):
            assert '"expected"' not in prompt
            return RIGHT if repair_works else WRONG
        return WRONG

    monkeypatch.setattr(orchestrator, "check_reply", evaluate)
    monkeypatch.setattr(orchestrator, "call_model", generate)
    result = orchestrator.chat(QUESTION, model="qwen3")
    assert len(checked) == 2
    assert result["verified"] is repair_works
    assert result["reply"] == (RIGHT if repair_works else WRONG)


def test_real_isolation_rejects_wrong_code_and_early_exit(contract):
    outcome = code_checks.check_reply(RIGHT, contract, 5)
    if outcome.status == "skipped" and os.environ.get("VINCENT_REQUIRE_NAMESPACE_TEST") != "1":
        pytest.skip(outcome.detail)
    assert outcome.status == "passed"
    assert code_checks.check_reply(WRONG, contract, 5).status == "failed"
    assert code_checks.check_reply("import os\nos._exit(0)", contract, 5).status == "failed"


def test_missing_isolation_fails_closed(contract, monkeypatch):
    def unavailable(*args, **kwargs):
        raise FileNotFoundError("bwrap")

    monkeypatch.setattr(code_checks.subprocess, "run", unavailable)
    monkeypatch.setattr(code_checks.subprocess, "Popen", unavailable)   # stdin-delivered probes use Popen
    assert code_checks.check_reply(RIGHT, contract, 5).status == "skipped"


def test_auth_state_stays_bounded_and_expires(monkeypatch):
    monkeypatch.setenv("VINCENT_API_KEY", "valid-key")
    monkeypatch.setattr(http_auth, "MAX_CLIENTS", 2)
    monkeypatch.setattr(http_auth, "_fails", http_auth.OrderedDict())
    now = [100.0]
    monkeypatch.setattr(http_auth.time, "monotonic", lambda: now[0])

    def request(host, key, status=None):
        req = SimpleNamespace(client=SimpleNamespace(host=host))
        if status is None:
            http_auth.require_key(req, key, None)
        else:
            with pytest.raises(HTTPException) as exc:
                http_auth.require_key(req, key, None)
            assert exc.value.status_code == status

    request("first", "wrong", 401)
    request("second", "wrong", 401)
    request("third", "wrong", 429)
    request("third", "valid-key")
    assert len(http_auth._fails) == 2
    now[0] += http_auth.FAIL_WINDOW
    request("third", "wrong", 401)
    assert list(http_auth._fails) == ["third"]


def test_hosted_chat_exposes_unverified_result(provider, monkeypatch):
    from api.index import app
    from fastapi.testclient import TestClient

    monkeypatch.setenv("VINCENT_API_KEY", "test-key")
    monkeypatch.setattr(orchestrator, "call_model", lambda *a, **kw: WRONG)
    response = TestClient(app).post("/api/chat", headers={"X-Vincent-Key": "test-key"},
                                    json={"message": QUESTION, "model": "qwen3"})
    assert response.status_code == 200
    assert response.json()["verification"]["status"] == "skipped"
    assert response.json()["verified"] is False
    response = TestClient(app).post("/v1/chat/completions", headers={"X-Vincent-Key": "test-key"},
                                    json={"messages": [{"role": "user", "content": QUESTION}],
                                          "model": "vincent-qwen3"})
    assert response.status_code == 200
    assert response.json()["vincent"]["verified"] is False


def test_execution_memory_filters_legacy_reviews(tmp_path):
    import memory_store

    store = memory_store.LocalStore(tmp_path / "memory.jsonl")
    suite = "a" * 64
    legacy = memory_store.make_record(QUESTION, RIGHT, "code", [], source="auto")
    executed = memory_store.make_record(QUESTION, RIGHT, "code", [], source=f"execution:{suite}")
    assert store.add(legacy) and store.add(executed)
    assert not memory_store.has_execution_proof(legacy)
    assert memory_store.has_execution_proof(executed)
    recovered = memory_store.LocalStore(store.path).search(None, QUESTION, execution_suite=suite)
    assert [record["id"] for record in recovered] == [executed["id"]]


def test_repo_context_indexes_pinned_blob(tmp_path, monkeypatch):
    import subprocess
    from vincent.repo_context import build_index, repository_context

    def git(*args):
        subprocess.run(["git", "-C", str(tmp_path), *args], check=True, capture_output=True)

    git("init")
    tracked = tmp_path / "radial.py"
    tracked.write_text("def radial_distance(x, y): return (x*x + y*y)**0.5\n")
    git("add", "radial.py")
    git("-c", "user.name=Test", "-c", "user.email=test@example.invalid", "commit", "-m", "Fixture")
    tracked.write_text("modified working tree\n")
    path = tmp_path / "index.json"
    path.write_text(json.dumps(build_index(tmp_path, "HEAD", ["radial.py"])))
    monkeypatch.setenv("VINCENT_REPO_CONTEXT", str(path))
    context = repository_context("Modify radial_distance")
    assert "def radial_distance" in context
    assert "modified working tree" not in context
    assert repository_context("unrelated") == ""
    with pytest.raises(ValueError):
        build_index(tmp_path, "HEAD", ["../radial.py"])


def test_adaptive_reasoning_does_not_run_python_tools():
    from vincent.engine.reasoning import run_tool_calls, safe_calc

    assert run_tool_calls("<tool:python>print(42)</tool>") is None
    with pytest.raises(ValueError):
        safe_calc("((2**64)**64)**64")


def test_history_retains_relevant_older_turn_within_budget():
    old = {"role": "user", "content": "The LRU expiry comparison must use an exclusive deadline."}
    distraction = {"role": "assistant", "content": "unrelated context"}
    history = [old] + [distraction] * 60
    selected = orchestrator._sanitize_history(history, limit=5, query="LRU expiry", budget=200)
    assert selected == [old] + [distraction] * 4
    assert sum(len(turn["content"]) for turn in selected) <= 200


def test_real_isolation_cannot_read_host_or_connect_to_host_loopback(tmp_path, monkeypatch):
    import socket

    monkeypatch.setenv("VINCENT_TEST_HOST_SECRET", "host-only")
    host_file = tmp_path / "host-only"
    host_file.write_text("not visible")
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        port = listener.getsockname()[1]
        expected = [False, False, False]
        contract = ("probe", [{"args": [str(host_file), port], "expected": expected}], "isolation")
        source = """
import os
import socket

def probe(path, port):
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.2):
            connected = True
    except OSError:
        connected = False
    return [os.path.exists(path), "VINCENT_TEST_HOST_SECRET" in os.environ, connected]
"""
        outcome = code_checks.check_source(source, contract, 5)
        if outcome.status == "skipped" and os.environ.get("VINCENT_REQUIRE_NAMESPACE_TEST") != "1":
            pytest.skip(outcome.detail)
        assert outcome.status == "passed", outcome.detail
