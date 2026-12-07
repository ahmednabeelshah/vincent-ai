import hashlib
import json
import os
import subprocess

import pytest

from vincent.agents import repository_batch as batch
from vincent.code_checks import Check, check_source, load_contract

TASK = "Return one plus the absolute value for both positive and negative inputs"
ENTRY = "score_module.py"
HELPER = "calc_helper.py"
BASE = {
    ENTRY: "from calc_helper import magnitude\n\ndef score(x):\n    return magnitude(x)\n",
    HELPER: "def magnitude(x):\n    return x\n",
}
FIXED = {
    ENTRY: "from calc_helper import magnitude\n\ndef score(x):\n    return magnitude(x) + 1\n",
    HELPER: "def magnitude(x):\n    return abs(x)\n",
}


def git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args], stderr=subprocess.PIPE)


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    root.mkdir()
    git(root, "init")
    for name, source in BASE.items():
        (root / name).write_text(source, encoding="utf-8")
    git(root, "add", *BASE)
    git(root, "-c", "user.name=Test", "-c", "user.email=test@example.invalid", "commit", "-m", "fixture")
    key = hashlib.sha256(batch.batch_contract_request(TASK, ENTRY, BASE).encode()).hexdigest()
    contracts = tmp_path / "contracts.json"
    contracts.write_text(json.dumps({key: {
        "entry_point": "score",
        "cases": [{"args": [-3], "expected": 4}, {"args": [7], "expected": 8}],
    }}))
    monkeypatch.setenv("VINCENT_CODE_CONTRACTS", str(contracts))
    return root, tmp_path / "session"


def edit(workspace, provider, **kwargs):
    root, session = workspace
    return batch.edit_repository_batch(root, list(BASE), ENTRY, TASK, provider,
                                       session_dir=session, **kwargs)


def test_real_joint_verification_and_staging(workspace):
    root, _ = workspace
    contract = load_contract(batch.batch_contract_request(TASK, ENTRY, BASE))
    preflight = check_source(FIXED[ENTRY], contract, 5, modules={HELPER: FIXED[HELPER]})
    if preflight.status == "skipped" and os.environ.get("VINCENT_REQUIRE_NAMESPACE_TEST") != "1":
        pytest.skip(preflight.detail)
    assert preflight.status == "passed", preflight.detail
    partial = {**BASE, ENTRY: FIXED[ENTRY]}
    answers = iter([partial, FIXED])
    prompts = []

    def provider(messages, max_tokens, timeout):
        prompts.append(json.loads(messages[-1]["content"]))
        assert max_tokens == 4096 and timeout > 0
        return json.dumps(next(answers))

    outcome = edit(workspace, provider, apply=True)
    assert outcome.status == "passed" and outcome.model_calls == 2
    assert prompts[1]["feedback"] == "Result differs from the independent expected value"
    assert set(prompts[0]) == {"task", "entry", "files", "feedback"}
    assert set(prompts[1]) == {"task", "entry", "files", "feedback", "debug"}
    assert all("cases" not in prompt for prompt in prompts)
    assert set(git(root, "diff", "--cached", "--name-only").decode().splitlines()) == set(BASE)
    for name, source in FIXED.items():
        assert (root / name).read_text() == source


def test_budget_survives_interruption_and_resume(workspace, monkeypatch):
    root, session = workspace

    def interrupt(*args):
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        edit(workspace, interrupt, completion_budget=8192)
    state = json.loads((session / "state.json").read_text())
    assert state["calls"] == 1 and state["remaining"] == 4096
    assert not state["pending"]
    checked = []

    def check(source, contract, seconds, *, modules):
        checked.append((source, modules))
        return Check("passed", "Independent fixture passed", contract[2])

    monkeypatch.setattr(batch, "check_source", check)

    def provider(messages, max_tokens, timeout):
        assert max_tokens == 4096
        return json.dumps(FIXED)

    result = edit(workspace, provider, completion_budget=8192)
    assert result.status == "passed" and result.model_calls == 2
    assert git(root, "diff", "--cached") == b""

    def unexpected(*args):
        pytest.fail("Resuming a pending candidate must not call the model")

    result = edit(workspace, unexpected, completion_budget=8192, apply=True)
    assert result.status == "passed" and result.model_calls == 2
    assert len(checked) == 2
    assert all((root / name).read_text() == source for name, source in FIXED.items())


def test_skipped_sandbox_checkpoint_rechecks_and_refuses_dirty_target(workspace, monkeypatch):
    root, _ = workspace
    monkeypatch.setattr(batch, "check_source",
                        lambda *a, **kw: Check("skipped", "Isolation unavailable", a[1][2]))
    first = edit(workspace, lambda *args: json.dumps(FIXED), apply=True)
    assert first.status == "skipped"
    assert git(root, "diff", "--cached") == b""

    monkeypatch.setattr(batch, "check_source",
                        lambda *a, **kw: Check("passed", "Fixture passed", a[1][2]))
    dirty = BASE[HELPER] + "\n# operator change\n"
    (root / HELPER).write_text(dirty)

    def unexpected(*args):
        pytest.fail("Must recheck saved candidate without a provider call")

    resumed = edit(workspace, unexpected, apply=True)
    assert resumed.status == "failed"
    assert (root / HELPER).read_text() == dirty
    assert git(root, "diff", "--cached") == b""


def test_scope_and_session_identity_are_fixed(workspace):
    root, session = workspace

    def unexpected(*args):
        pytest.fail("Out-of-scope request must not call the provider")

    with pytest.raises(ValueError):
        batch.edit_repository_batch(root, [ENTRY, "../outside.py"], ENTRY, TASK,
                                    unexpected, session_dir=session)
    unknown = batch.edit_repository_batch(root, list(BASE), ENTRY, "another task",
                                          unexpected, session_dir=session)
    assert unknown.status == "skipped"
    first = edit(workspace, unexpected, seconds=0, completion_budget=8192)
    assert first.status == "skipped"
    with pytest.raises(ValueError, match="identity or budget"):
        edit(workspace, unexpected, completion_budget=4096)
    with pytest.raises(ValueError, match="outside"):
        batch.edit_repository_batch(root, list(BASE), ENTRY, TASK, unexpected,
                                    session_dir=root / "session")


@pytest.mark.parametrize("name", ["../evil.py", "json.py", "sub/evil.py", "/absolute.py"])
def test_untrusted_module_mount_names_are_rejected(name):
    contract = ("score", [{"args": [0], "expected": 1}], "fixture")
    result = check_source(FIXED[ENTRY], contract, 1, modules={name: FIXED[HELPER]})
    assert result.status == "failed" and result.detail == "Invalid isolated module set"
