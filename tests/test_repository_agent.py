import hashlib
import json
import os
import subprocess

import pytest

from vincent.agents.repository import edit_repository, repository_contract_request
from vincent.code_checks import check_source, load_contract

TASK = "Fix the magnitude function for negative integers"
BASE = "def magnitude(x):\n    return x\n"
WRONG = "def magnitude(x):\n    return 0\n"
FIXED = "def magnitude(x):\n    return abs(x)\n"


def git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args], stderr=subprocess.PIPE)


@pytest.fixture
def repo(tmp_path, monkeypatch):
    git(tmp_path, "init")
    (tmp_path / "magnitude.py").write_text(BASE)
    git(tmp_path, "add", "magnitude.py")
    git(tmp_path, "-c", "user.name=Test", "-c", "user.email=test@example.invalid", "commit", "-m", "fixture")
    request = repository_contract_request(TASK, "magnitude.py", BASE)
    digest = hashlib.sha256(request.encode()).hexdigest()
    contracts = tmp_path / "contracts.json"
    contracts.write_text(json.dumps({digest: {
        "entry_point": "magnitude",
        "cases": [{"args": [-2], "expected": 2}, {"args": [9], "expected": 9}],
    }}))
    monkeypatch.setenv("VINCENT_CODE_CONTRACTS", str(contracts))
    return tmp_path


def test_repository_agent_runs_independent_cases_before_applying(repo):
    contract = load_contract(repository_contract_request(TASK, "magnitude.py", BASE))
    preflight = check_source(FIXED, contract, 5)
    if preflight.status == "skipped" and os.environ.get("VINCENT_REQUIRE_NAMESPACE_TEST") != "1":
        pytest.skip(preflight.detail)
    assert preflight.status == "passed", preflight.detail

    answers = iter([WRONG, FIXED])
    prompts = []

    def provider(messages, max_tokens, timeout):
        prompts.append(json.loads(messages[-1]["content"]))
        assert timeout > 0 and max_tokens == 4096
        return next(answers)

    result = edit_repository(repo, "magnitude.py", TASK, provider, apply=True)
    assert result.status == "passed" and result.model_calls == 2
    assert prompts[1]["feedback"] == "Result differs from the independent expected value"
    assert "expected" not in prompts[1]["repository_context"]
    assert (repo / "magnitude.py").read_text() == FIXED
    assert b"return abs(x)" in git(repo, "diff", "--cached")


def test_repository_agent_refuses_unregistered_task_and_unsafe_path(repo):
    def unexpected(*args):
        pytest.fail("Provider must not be called")

    result = edit_repository(repo, "magnitude.py", "unregistered task", unexpected, apply=True)
    assert result.status == "skipped"
    assert (repo / "magnitude.py").read_text() == BASE
    with pytest.raises(ValueError, match="repository-relative"):
        edit_repository(repo, "../magnitude.py", TASK, unexpected, apply=True)


def test_single_file_apply_refuses_existing_staged_changes(repo):
    (repo / "other.py").write_text("X = 1\n")
    git(repo, "add", "other.py")
    staged = git(repo, "diff", "--cached")

    def unexpected(*args):
        pytest.fail("Dirty index should be rejected before model invocation")

    result = edit_repository(repo, "magnitude.py", TASK, unexpected, apply=True)
    assert result.status == "failed"
    assert "staged changes" in result.detail
    assert git(repo, "diff", "--cached") == staged
    assert (repo / "magnitude.py").read_text() == BASE


def test_single_file_rechecks_index_after_verification(repo, monkeypatch):
    from vincent.agents import repository as agent
    from vincent.code_checks import Check

    def check(source, contract, seconds):
        (repo / "other.py").write_text("X = 2\n")
        git(repo, "add", "other.py")
        return Check("passed", "Fixture passed", contract[2])

    monkeypatch.setattr(agent, "check_source", check)
    result = edit_repository(repo, "magnitude.py", TASK, lambda *args: FIXED, apply=True)
    assert result.status == "failed" and result.model_calls == 1
    assert git(repo, "diff", "--cached", "--name-only") == b"other.py\n"
    assert (repo / "magnitude.py").read_text() == BASE
