"""Realistic repository task suite (data/repo_tasks/v1), symbol index and retrieval accuracy.

Candidates are scripted replay fixtures (no language model); sandbox execution is real.
"""
import json
import os
import subprocess
from pathlib import Path

import pytest

from vincent.agents import symbols
from vincent.agents.independent_verify import verify_workspace
from vincent.agents.package_checks import load_test_suite, run_hidden_tests
from vincent.agents.workspace import WorkspaceSpec, edit_workspace, load_workspace
from vincent.agents.workspace import select_context as ws_select
from vincent.benchmarks import repo_tasks as rt

TASKS = {t["id"]: t for t in rt.load_tasks()}


def require_sandbox(tmp_path):
    task = TASKS["cache_ttl_expiry"]
    suite = load_test_suite(Path(task["hidden_dir"]), tmp_path)
    check = run_hidden_tests(rt.package_tree(task), ["src"], suite, 10)
    if check.status == "skipped" and os.environ.get("VINCENT_REQUIRE_NAMESPACE_TEST") != "1":
        pytest.skip(check.detail)
    assert check.status == "failed", check.detail


def test_suite_shape_and_fixture_consistency(tmp_path):
    assert len(TASKS) >= 6
    assert {t["kind"] for t in TASKS.values()} == rt.KINDS
    assert len({t["package"] for t in TASKS.values()}) == 4
    for task in TASKS.values():
        repo = rt.materialize(task, tmp_path / task["id"])
        commit = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"]).decode().strip()
        spec = WorkspaceSpec.from_dict(task["spec"])
        load_workspace(repo, commit, spec)  # spec is valid against the committed package
        approved = {*spec.edit, *spec.create, *spec.delete}
        assert set(task["gold_files"]) <= approved, task["id"]
        assert len(task["gold_files"]) >= 2 or task["spec"].get("create"), task["id"]  # multi-file
        suite = load_test_suite(Path(task["hidden_dir"]), repo)
        assert len(suite.expected) >= 2
        assert len(task["bad"]) >= 2
        # expected values live only host-side, never in the probe sources
        probes = "".join(suite.files.values())
        assert "expected" not in probes


def test_symbol_index_defs_refs_reexports_and_call_graph():
    tree = rt.package_tree(TASKS["cache_ttl_expiry"])
    index = symbols.SymbolIndex(tree, ("src",))
    assert "src/cachelib/lru.py:LRUCache.get_item" in index.definitions("get_item")
    refs = index.references("src/cachelib/lru.py:LRUCache")
    assert set(refs) == {"src/cachelib/ttl.py", "src/cachelib/__init__.py"}
    assert index.references("src/cachelib/clock.py:monotonic") == {"src/cachelib/ttl.py": 2}
    graph = index.call_graph()
    assert graph["src/cachelib/ttl.py"]["src/cachelib/lru.py"] > graph["src/cachelib/__init__.py"]["src/cachelib/lru.py"]
    assert "src/cachelib/serialize.py" not in graph["src/cachelib/ttl.py"]
    # `import pkg.mod as m; m.f()` and re-exports through __init__
    extra = {"src/p/__init__.py": "from .impl import run\n", "src/p/impl.py": "def run():\n    return 1\n",
             "src/p/use.py": "import p.impl as m\nfrom p import run\n\n\ndef go():\n    return m.run() + run()\n"}
    index = symbols.SymbolIndex(extra, ("src",))
    assert index.references("src/p/impl.py:run") == {"src/p/__init__.py": 1, "src/p/use.py": 3}
    sites = symbols.call_sites(index, ["src/p/impl.py"])
    assert sites == {"src/p/impl.py:run": ["src/p/__init__.py", "src/p/use.py"]}


def test_traceback_frames_seed_retrieval_and_exceptions_do_not():
    task = TASKS["tabular_traceback_missing_values"]
    tree = rt.package_tree(task)
    index = symbols.SymbolIndex(tree, ("src",))
    seeds = symbols.task_seeds(task["request"], index)
    assert seeds.get("src/tabular/summary.py") == 1.0
    minicli = symbols.SymbolIndex(rt.package_tree(TASKS["minicli_inline_values_and_precision"]), ("src",))
    assert "UsageError" in minicli.files["src/minicli/errors.py"].exceptions
    assert "src/minicli/errors.py" not in symbols.task_seeds("fails with UsageError: bad", minicli)
    ranked = [p for p, _ in symbols.retrieve(task["request"], tree, ("src",))]
    assert set(ranked[:2]) == {"src/tabular/summary.py", "src/tabular/types.py"}


def test_retrieval_accuracy_on_realistic_tasks():
    report = rt.retrieval_report(k=3)
    mono = report["mean"]["monorepo"]
    assert report["monorepo_files"] >= 24
    # the combined selector finds the files that must change at least as well as the old one
    assert mono["context_combined"] >= mono["context_import_graph"] + 0.05
    assert mono["locate_combined"] >= 0.9 and mono["locate_combined"] >= mono["locate_bm25"]
    tight = rt.retrieval_report(k=2)["mean"]["monorepo"]
    assert tight["context_combined"] > tight["context_import_graph"]
    assert tight["locate_combined"] > max(tight["locate_bm25"], tight["locate_graph"])


def test_editor_context_includes_files_that_must_change(tmp_path):
    """The prompt the editor builds (scripted provider records it) contains the gold files."""
    task = TASKS["cache_rename_get"]
    repo = rt.materialize(task, tmp_path)
    prompts = []

    def provider(messages, max_tokens, timeout):
        prompts.append(json.loads(messages[-1]["content"]))
        return "not json"
    spec = WorkspaceSpec.from_dict({"edit": ["src/cachelib/lru.py"], "roots": ["src"]})
    edit_workspace(repo, spec, task["request"], provider, tests_dir=Path(task["hidden_dir"]),
                   session_dir=tmp_path / "s", completion_budget=4096)
    context = prompts[0]["read_only_context"]
    assert {"src/cachelib/ttl.py", "src/cachelib/memo.py"} <= set(context)
    ranked = ws_select(task["request"], rt.package_tree(task), ["src/cachelib/lru.py"], roots=("src",))
    assert {"src/cachelib/ttl.py", "src/cachelib/memo.py"} <= set(list(ranked)[:3])
    assert prompts[0]["call_sites"]["src/cachelib/lru.py:LRUCache"] == ["src/cachelib/__init__.py",
                                                                       "src/cachelib/ttl.py"]


@pytest.mark.parametrize("task_id", sorted(TASKS))
def test_reference_passes_and_known_bad_patches_fail_in_real_sandbox(task_id, tmp_path):
    require_sandbox(tmp_path)
    task = TASKS[task_id]
    tree = rt.package_tree(task)
    oracle = rt.oracle_for(task)
    repo, result = rt.run_candidate(task, task["reference"], tmp_path / "ref", apply=True, independent=True)
    assert result.status == "passed", result.detail
    assert "independently generated probes passed" in result.detail
    staged = subprocess.check_output(["git", "-C", str(repo), "diff", "--cached", "--no-renames", "--name-only"]).decode().split()
    assert sorted(staged) == task["gold_files"]
    reference = dict(task["reference"]["files"], **{p: None for p in task["reference"]["delete"]})
    assert verify_workspace(tree, reference, ["src"], oracle).status == "passed"
    for bad in task["bad"]:
        repo, result = rt.run_candidate(task, bad, tmp_path / bad["name"], apply=True)
        assert result.status == "failed", (bad["name"], result.detail)
        assert "hidden tests failed" in result.detail
        assert not subprocess.check_output(["git", "-C", str(repo), "diff", "--cached", "--name-only"])


def test_generated_probes_catch_a_candidate_that_passes_hidden_tests_then_debug_loop_repairs(tmp_path):
    """Execution-based correction: a special-cased escape passes the hidden probes but fails the
    independently generated ones; that feedback drives a second (scripted) revision."""
    require_sandbox(tmp_path)
    task = TASKS["router_literal_and_trailing_slash"]
    ref = task["reference"]["files"]
    pattern = ref["src/router/pattern.py"].replace(
        "re.escape(template[pos:match.start()])", "template[pos:match.start()].replace('.', '\\\\.').replace('+', '\\\\+')"
    ).replace("re.escape(template[pos:])", "template[pos:].replace('.', '\\\\.').replace('+', '\\\\+')")
    cheat = {"files": {"src/router/pattern.py": pattern, "src/router/app.py": ref["src/router/app.py"]}}
    # hidden tests alone accept it
    _, alone = rt.run_candidate(task, cheat, tmp_path / "alone")
    assert alone.status == "passed", alone.detail
    repo = rt.materialize(task, tmp_path / "loop")
    prompts = []
    replies = [rt.reply_for(cheat), rt.reply_for(task["reference"])]

    def provider(messages, max_tokens, timeout):
        prompts.append(json.loads(messages[-1]["content"]))
        return replies.pop(0)
    result = edit_workspace(repo, WorkspaceSpec.from_dict(task["spec"]), task["request"], provider,
                            tests_dir=Path(task["hidden_dir"]), session_dir=tmp_path / "s", apply=True,
                            independent=rt.oracle_for(task))
    assert result.status == "passed" and result.model_calls == 2, result.detail
    feedback = prompts[1]["feedback"]
    assert feedback.startswith("Independent generated probes:") and "hidden tests failed" in feedback
    assert prompts[1]["debug"]  # structured debug view of the failed revision
    for prompt in prompts:  # generated inputs / driver / values never reach the model
        assert "drive(" not in json.dumps(prompt) and "test_g" not in json.dumps(prompt)


def test_independent_verify_supports_workspace_oracles_but_not_oracle_less_tasks(tmp_path):
    require_sandbox(tmp_path)
    task = TASKS["tabular_quoted_fields"]
    tree = rt.package_tree(task)
    verdict = verify_workspace(tree, task["bad"][0]["files"], ["src"], rt.oracle_for(task))
    assert verdict.status == "failed" and verdict.generated >= 10
    suite = rt.oracle_for(task).suite(tree, ["src"])
    assert all(value is not None and not isinstance(value, bool) for value in suite.expected.values())
    assert suite.digest == rt.oracle_for(task).suite(tree, ["src"]).digest  # deterministic
