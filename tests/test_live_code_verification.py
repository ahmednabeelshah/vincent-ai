import hashlib
import json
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
    if outcome.status == "skipped":
        pytest.skip(outcome.detail)
    assert outcome.status == "passed"
    assert code_checks.check_reply(WRONG, contract, 5).status == "failed"
    assert code_checks.check_reply("import os\nos._exit(0)", contract, 5).status == "failed"


def test_missing_isolation_fails_closed(contract, monkeypatch):
    def unavailable(*args, **kwargs):
        raise FileNotFoundError("bwrap")

    monkeypatch.setattr(code_checks.subprocess, "run", unavailable)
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
