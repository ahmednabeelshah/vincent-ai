"""Long-horizon executor: planning, permission gating, recovery, resume-after-kill, experience + memory reuse.

Model replies are SCRIPTED replay fixtures (labelled); git, sandboxed hidden-test verification, rollback and
the subprocess kill/resume are real."""
import json
import os
import tempfile
from pathlib import Path

import pytest

from vincent.agents import long_horizon as LH
from vincent.benchmarks import long_horizon as B
from vincent.code_checks import check_source
from vincent.memory.hierarchy import HierarchicalMemory

STRESS = os.environ.get("VINCENT_STRESS") == "1"


@pytest.fixture(autouse=True)
def sandbox():
    probe = check_source("def f(x):\n    return x\n", ("f", [{"args": [1], "expected": 1},
                                                          {"args": [2], "expected": 2}], "s"), 5)
    if probe.status == "skipped":
        if os.environ.get("VINCENT_REQUIRE_NAMESPACE_TEST") == "1":
            pytest.fail(probe.detail)
        pytest.skip(probe.detail)


def test_plan_is_hierarchical_validated_and_adaptive(tmp_path):
    spec = B.spec(tmp_path)
    plan = LH.plan_goal(spec)
    assert [s.id for s in plan.subtasks] == ["tax", "pricing", "invoice"]          # dependency order
    assert {s.id: s.effort for s in plan.subtasks} == {"tax": "low", "pricing": "medium", "invoice": "medium"}
    assert LH.choose_effort(plan.subtask("tax"), 0, failures=2) == "high"
    assert LH.choose_effort(plan.subtask("pricing"), 1, experience_hit=True) == "low"
    bad = json.loads(json.dumps(spec))
    bad["subtasks"][1]["depends_on"] = ["invoice"]                                  # cycle
    with pytest.raises(LH.PlanError, match="cycle"):
        LH.plan_goal(bad)
    bad["subtasks"][1]["depends_on"] = ["nope"]
    with pytest.raises(LH.PlanError, match="unknown"):
        LH.plan_goal(bad)


def test_tool_permissions_and_write_scope(tmp_path):
    repo, _ = B.materialize(tmp_path)
    tools = LH.ToolBox(repo, ("src",))
    assert any("subtotal" in hit for hit in tools.call("search", {"pattern": "def subtotal"}, LH.MODEL_GRANTS, "model"))
    for name, args in (("git_commit", {"message": "x"}), ("git_reset", {"commit": "HEAD"}),
                       ("write", {"files": {}, "approved": []}), ("sandbox_run", {"hidden_dir": "/", "seconds": 1})):
        with pytest.raises(LH.PermissionDenied):
            tools.call(name, args, LH.MODEL_GRANTS, "model")
    for path in ("tests/test_x.py", "src/shop/test_x.py", "src/../evil.py", ".git/hooks/pre-commit", "setup.py"):
        with pytest.raises(LH.ScopeViolation):
            tools.call("write", {"files": {path: "x = 1\n"}, "approved": [path]}, LH.EXECUTOR_GRANTS)
    with pytest.raises(LH.ScopeViolation):                                          # not approved for the step
        tools.call("write", {"files": {"src/shop/invoice.py": ""}, "approved": ["src/shop/tax.py"]},
                   LH.EXECUTOR_GRANTS)


def test_fixture_replies_behave_in_real_sandbox(tmp_path):
    """Every GOOD reply verifies (cumulatively, in plan order); every WRONG / looping reply fails."""
    repo, hidden = B.materialize(tmp_path)
    tools = LH.ToolBox(repo, ("src",))
    for step in B.STEP_ORDER:
        for bad in (B.WRONG[step], B.LOOP[step]):
            tools.call("write", {"files": json.loads(bad)["files"], "approved": list(json.loads(bad)["files"])},
                       LH.EXECUTOR_GRANTS)
            assert tools.call("sandbox_run", {"hidden_dir": str(hidden / step), "seconds": 5},
                              LH.EXECUTOR_GRANTS).status == "failed", step
            tools.call("git_reset", {"commit": "HEAD"}, LH.EXECUTOR_GRANTS)
        files = json.loads(B.GOOD[step])["files"]
        tools.call("write", {"files": files, "approved": list(files)}, LH.EXECUTOR_GRANTS)
        assert tools.call("sandbox_run", {"hidden_dir": str(hidden / step), "seconds": 5},
                          LH.EXECUTOR_GRANTS).status == "passed", step
        tools.call("git_commit", {"message": step}, LH.EXECUTOR_GRANTS)


EXPECT_CLASS = {"tool_error_injected": {"tool_error"}, "flaky_verification_injected": {"flaky_verification"},
                "sandbox_timeout_real": {"timeout"},
                "misleading_replies": {"test_failure", "scope_violation", "permission_denied"},
                "replan_to_alternative": {"test_failure"}, "unrecoverable_rolls_back": {"test_failure"}}
CASES = [(name, seed) for name in B.SCENARIOS
         for seed in range((8 if name == "interrupted_session_resume" else 3) if STRESS else
                           (2 if name in ("interrupted_session_resume", "experience_reuse") else 1))]


@pytest.mark.parametrize("name,seed", CASES)
def test_scenario(name, seed, tmp_path):
    out = B.SCENARIOS[name](tmp_path, seed)
    assert out["as_expected"], out
    assert EXPECT_CLASS.get(name, set()) <= set(out["failures"]), out
    if name == "clean_multi_file_feature":
        assert out["model_calls"] == 4 and not out["failures"]
    if name == "replan_to_alternative":
        assert out["replans"] >= 1 and out["variant"] == 1
    if name == "interrupted_session_resume":
        assert out["killed"] and out["resumed"] == 1 and out["final_verified"]
    if name != "unrecoverable_rolls_back":
        assert out["final_verified"]


def test_resume_refuses_other_plan_and_discards_unrecorded_work(tmp_path):
    repo, hidden = B.materialize(tmp_path)
    spec = B.spec(hidden)
    ex = LH.LongHorizonExecutor(repo, spec, LH.scripted_provider(B.script()), tmp_path / "s")
    assert ex.run().status == "completed"
    other = dict(spec, goal="something else")
    with pytest.raises(LH.PlanError, match="different plan"):
        LH.LongHorizonExecutor(repo, other, LH.scripted_provider({}), tmp_path / "s").run()
    # unverified edits made behind the journal's back are rolled back on resume
    (repo / "src/shop/tax.py").write_text("TAX_RATES = {}\n")
    r = LH.LongHorizonExecutor(repo, spec, LH.scripted_provider({}), tmp_path / "s").run()
    assert r.status == "completed" and r.resumed == 1
    assert any(e["event"] == "resume_rollback" for e in r.events)
    assert "0.19" in (repo / "src/shop/tax.py").read_text()


def test_memory_knowledge_reaches_prompts(tmp_path):
    repo, hidden = B.materialize(tmp_path)
    memory, prompts = HierarchicalMemory(), []
    inner = LH.scripted_provider(B.script())

    def spy(messages, max_tokens, timeout):
        prompts.append(json.loads(messages[-1]["content"]))
        return inner(messages, max_tokens, timeout)
    r = LH.LongHorizonExecutor(repo, B.spec(hidden), spy, tmp_path / "s", memory=memory).run()
    assert r.status == "completed"
    assert memory.facts.get("tax_rate", "defined_in").object == "src/shop/tax.py"
    later = [p for p in prompts if p["step"] == "invoice_lines"][0]
    assert "tax_rate" in later["knowledge"] and later["reasoning_effort"] == "medium"


@pytest.mark.skipif(not STRESS, reason="report regeneration (VINCENT_STRESS=1)")
def test_scenario_report_all_expected():
    rep = B.run_scenarios(2, resume_seeds=4)
    assert all(s["expected_outcome_rate"] == 1.0 for s in rep["scenarios"].values()), \
        {k: v["expected_outcome_rate"] for k, v in rep["scenarios"].items()}
