import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from vincent.agents import workspace as ws
from vincent.agents.package_checks import load_test_suite, run_hidden_tests

TASK = "Fix total() so prices are rounded to cents after applying tax across the shop packages"
BASE = {
    "src/shop/__init__.py": "",
    "src/shop/core/__init__.py": "from .pricing import total\n",
    "src/shop/core/pricing.py": ("from ..util.money import round_cents\n\n\n"
                                 "def total(prices):\n    return round_cents(sum(prices))\n"),
    "src/shop/util/__init__.py": "",
    "src/shop/util/money.py": "def round_cents(x):\n    return int(x)\n",
    "src/shop/cli.py": "from shop.core import total\n\n\ndef main(argv):\n    return total(map(float, argv))\n",
    "tests/test_local.py": "def test_nothing():\n    assert True\n",
}
HIDDEN = """\
from shop.core import total
from shop.util.money import round_cents


def test_round():
    return round_cents(1.234)


def test_tax():
    return total([10.0, 0.05])
"""
EXPECTED = {"test_shop.py::test_round": 1.23, "test_shop.py::test_tax": 11.06}
MONEY_FIX = "def round_cents(x):\n    return round(x + 1e-9, 2)\n"
PRICING_FIX = ("from ..util.money import round_cents\nfrom ..util.tax import RATE\n\n\n"
               "def total(prices):\n    return round_cents(sum(prices) * (1 + RATE))\n")
TAX_NEW = "RATE = 0.1\n"
SPEC = {"edit": ["src/shop/core/pricing.py", "src/shop/util/money.py"],
        "create": ["src/shop/util/tax.py"], "roots": ["src"]}


def git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args], stderr=subprocess.PIPE)


@pytest.fixture
def repo(tmp_path):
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
    return root, hidden, tmp_path / "session"


def reply(files=None, delete=()):
    return json.dumps({"files": files or {}, "delete": list(delete)})


class Recorder:
    def __init__(self, replies):
        self.replies, self.prompts = list(replies), []

    def __call__(self, messages, max_tokens, timeout):
        self.prompts.append(messages[-1]["content"])
        item = self.replies.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item


def run(repo, provider, spec=SPEC, **kwargs):
    root, hidden, session = repo
    return ws.edit_workspace(root, ws.WorkspaceSpec.from_dict(spec), TASK, provider,
                             tests_dir=hidden, session_dir=session, **kwargs)


def require_sandbox(repo):
    _, hidden, _ = repo
    tree = {p: s for p, s in BASE.items() if p.startswith("src/")}
    check = run_hidden_tests(tree, ["src"], load_test_suite(hidden, repo[0]), 10)
    if check.status == "skipped" and os.environ.get("VINCENT_REQUIRE_NAMESPACE_TEST") != "1":
        pytest.skip(check.detail)
    assert check.status == "failed", check.detail
    assert "2 of 2 hidden tests failed" in check.detail


def test_graph_resolves_relative_imports_and_selects_neighbours():
    tree = {p: s for p, s in BASE.items() if p.startswith("src/")}
    graph = ws.import_graph(tree, ("src",))
    assert graph["src/shop/core/pricing.py"] == {"src/shop/util/money.py"}
    assert graph["src/shop/cli.py"] == {"src/shop/core/__init__.py"}
    assert graph["src/shop/core/__init__.py"] == {"src/shop/core/pricing.py"}
    context = ws.select_context(TASK, tree, ["src/shop/core/pricing.py"], graph)
    assert "src/shop/core/__init__.py" in context and "src/shop/util/money.py" in context
    assert "src/shop/core/pricing.py" not in context


def test_repairs_two_subpackages_on_round_two_and_stages(repo):
    require_sandbox(repo)
    root, hidden, _ = repo
    provider = Recorder([
        reply({"src/shop/util/money.py": MONEY_FIX}),
        reply({"src/shop/core/pricing.py": PRICING_FIX, "src/shop/util/tax.py": TAX_NEW}),
    ])
    result = run(repo, provider, apply=True)
    assert result.status == "passed", result.detail
    assert result.model_calls == 2
    second = json.loads(provider.prompts[1])
    assert second["feedback"] == "1 of 2 hidden tests failed (WrongResult)"
    assert second["editable"]["src/shop/util/money.py"] == MONEY_FIX
    assert "src/shop/cli.py" in second["read_only_context"]
    assert second["creatable"] == ["src/shop/util/tax.py"]
    for prompt in provider.prompts:
        assert "test_shop" not in prompt and "11.06" not in prompt and "test_local" not in prompt
    staged = git(root, "diff", "--cached").decode()
    assert staged.count("diff --git") == 3
    assert "new file mode 100644" in staged and "+RATE = 0.1" in staged
    assert "+    return round(x + 1e-9, 2)" in staged and "from ..util.tax import RATE" in staged
    assert set(git(root, "diff", "--cached", "--name-only").decode().split()) == {
        "src/shop/core/pricing.py", "src/shop/util/money.py", "src/shop/util/tax.py"}
    assert [t["call"] for t in result.telemetry] == [1, 2]
    assert all(t["prompt_bytes"] > 0 and t["completion_tokens_est"] > 0 for t in result.telemetry)


@pytest.mark.parametrize("bad", [
    {"edit": ["tests/test_local.py"]},
    {"edit": ["src/../setup.py"]},
    {"edit": [".git/hooks/pre-commit.py"]},
    {"edit": ["/etc/passwd.py"]},
    {"edit": ["src/shop/util/money.py"], "roots": ["lib"]},
    {"edit": ["src/shop/data.txt"], "roots": ["src"]},
    {"edit": ["src/shop/missing.py"], "roots": ["src"]},
    {"create": ["src/shop/cli.py"], "edit": [], "roots": ["src"]},
])
def test_rejects_unsafe_specs(repo, bad):
    with pytest.raises(ValueError):
        run(repo, Recorder([]), spec=bad)


def test_rejects_symlinked_component_and_in_repo_tests(repo, tmp_path):
    root, hidden, session = repo
    (root / "src/link").symlink_to(root / "src/shop")
    with pytest.raises(ValueError, match="Symlink"):
        run(repo, Recorder([]), spec={"edit": ["src/link/cli.py"], "roots": ["src"]})
    with pytest.raises(ValueError, match="outside the candidate repository"):
        ws.edit_workspace(root, ws.WorkspaceSpec.from_dict(SPEC), TASK, Recorder([]),
                          tests_dir=root / "tests", session_dir=session)


def test_rejects_unapproved_out_of_tree_and_test_edits_in_replies(repo):
    provider = Recorder([
        reply({"src/shop/cli.py": "x = 1\n"}),
        reply({"tests/test_local.py": "def test_nothing():\n    pass\n"}),
        reply({"../outside.py": "x = 1\n"}),
    ])
    result = run(repo, provider)
    assert result.status == "failed" and result.model_calls == 3
    assert result.detail.startswith("Rejected: Reply touches a path outside the approved set")
    for prompt in provider.prompts[1:]:
        assert json.loads(prompt)["feedback"].startswith("Rejected:")
    with pytest.raises(ValueError):
        ws.parse_reply(reply(delete=["src/shop/util/money.py"]), {"src/shop/util/money.py": "x\n"},
                       {"src/shop/util/money.py": "x\n"}, ws.WorkspaceSpec(edit=("src/shop/util/money.py",)))


def test_approved_deletion(repo):
    require_sandbox(repo)
    root, _, _ = repo
    spec = {"edit": ["src/shop/core/pricing.py", "src/shop/util/money.py"], "delete": ["src/shop/cli.py"],
            "create": ["src/shop/util/tax.py"], "roots": ["src"]}
    result = run(repo, Recorder([reply({"src/shop/util/money.py": MONEY_FIX, "src/shop/core/pricing.py": PRICING_FIX,
                                        "src/shop/util/tax.py": TAX_NEW}, delete=["src/shop/cli.py"])]),
                 spec=spec, apply=True)
    assert result.status == "passed", result.detail
    assert "deleted file mode 100644" in git(root, "diff", "--cached").decode()
    assert not (root / "src/shop/cli.py").exists()


def test_resume_after_interruption_preserves_budget_and_pending(repo, monkeypatch):
    require_sandbox(repo)
    root, _, session = repo
    with pytest.raises(KeyboardInterrupt):
        run(repo, Recorder([KeyboardInterrupt()]))
    state = json.loads((session / "state.json").read_text())
    assert state["calls"] == 1 and state["remaining"] == 12288 - 4096 and not state["pending"]
    good = reply({"src/shop/util/money.py": MONEY_FIX, "src/shop/core/pricing.py": PRICING_FIX,
                  "src/shop/util/tax.py": TAX_NEW})
    real = ws.run_hidden_tests
    monkeypatch.setattr(ws, "run_hidden_tests", lambda *a, **k: (_ for _ in ()).throw(KeyboardInterrupt()))
    with pytest.raises(KeyboardInterrupt):
        run(repo, Recorder([good]))
    state = json.loads((session / "state.json").read_text())
    assert state["calls"] == 2 and state["pending"]
    other = dict(SPEC, edit=["src/shop/util/money.py"])
    with pytest.raises(ValueError, match="identity"):
        run(repo, Recorder([]), spec=other)
    monkeypatch.setattr(ws, "run_hidden_tests", real)
    result = run(repo, Recorder([]), apply=True)  # no further model call needed
    assert result.status == "passed" and result.model_calls == 2
    assert len(result.telemetry) == 2
    assert "src/shop/util/tax.py" in git(root, "diff", "--cached", "--name-only").decode()


def test_context_window_trims_read_only_context(repo):
    provider = Recorder([reply({"src/shop/util/money.py": "x = (\n"})])
    run(repo, provider, completion_budget=4096, context_window=4096 + 256 + 2600)
    prompt = json.loads(provider.prompts[0])
    assert len(prompt["read_only_context"]) < 3


def test_cli_requires_flag_and_replays(repo, tmp_path):
    require_sandbox(repo)
    root, hidden, session = repo
    (tmp_path / "spec.json").write_text(json.dumps(SPEC))
    (tmp_path / "task.txt").write_text(TASK)
    (tmp_path / "replay.json").write_text(json.dumps([
        reply({"src/shop/util/money.py": MONEY_FIX, "src/shop/core/pricing.py": PRICING_FIX,
               "src/shop/util/tax.py": TAX_NEW})]))
    base = [sys.executable, "-m", "vincent.agents.workspace", "--repo", str(root), "--spec",
            str(tmp_path / "spec.json"), "--tests", str(hidden), "--task-file", str(tmp_path / "task.txt"),
            "--session-dir", str(session)]
    cwd = Path(__file__).resolve().parents[1]
    denied = subprocess.run(base + ["--model", "m"], capture_output=True, text=True, cwd=cwd)
    assert denied.returncode == 2 and "--allow-provider-calls" in denied.stderr
    done = subprocess.run(base + ["--replay", str(tmp_path / "replay.json")], capture_output=True,
                          text=True, cwd=cwd)
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout)["status"] == "passed"
