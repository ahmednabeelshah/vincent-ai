"""Reasoning benchmark (exact math checking, sandboxed hidden coding cases) and the adaptive-compute harness."""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from vincent.benchmarks import reasoning_adaptive as ra
from vincent.benchmarks import reasoning_bench as rb
from vincent.code_checks import check_source

ROOT = Path(__file__).resolve().parents[1]
SUITE = rb.load_suite()
TASKS = SUITE.by_id()


def sandbox_or_skip():
    probe = check_source("def f(x):\n    return x\n", ("f", [{"args": [1], "expected": 1},
                                                          {"args": [2], "expected": 2}], "s"), 5)
    if probe.status == "skipped":
        if os.environ.get("VINCENT_REQUIRE_NAMESPACE_TEST") == "1":
            pytest.fail(probe.detail)
        pytest.skip(probe.detail)


# ------------------------------------------------------------------ suite integrity
def test_suite_versioned_with_manifest_and_detects_tampering(tmp_path):
    assert SUITE.version == 1 and len(SUITE.tasks) == 32
    assert {t["domain"] for t in SUITE.tasks} == {"math", "code"}
    assert {t["difficulty"] for t in SUITE.tasks} == {1, 2, 3}
    copy = tmp_path / "v1"
    shutil.copytree(rb.DEFAULT_DIR, copy)
    target = copy / "math" / "telescoping_sum.json"
    data = json.loads(target.read_text())
    data["answer"] = "1"
    target.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="manifest hash"):
        rb.load_suite(copy)


def test_committed_suite_matches_independent_builder():
    # Rebuild recomputes every gold answer independently (sympy / brute force) and asserts the scorer agrees.
    run = subprocess.run([sys.executable, str(ROOT / "scripts" / "build_reasoning_bench.py"), "--check"],
                         capture_output=True, text=True, cwd=ROOT, timeout=300)
    assert run.returncode == 0, run.stdout + run.stderr
    assert json.loads(run.stdout.strip().splitlines()[-1]) == {"stale": []}


# ------------------------------------------------------------------ math checker
@pytest.mark.parametrize("reply,ok", [
    ("\\boxed{20/21}", True),
    ("Final answer: 40/42", True),                       # equivalent exact form
    ("\\boxed{\\frac{20}{21}}", True),
    ("Final answer: \\boxed{20/21}", True),
    ("\\boxed{0.952}", False),                           # decimal approximation is not exact
    ("\\boxed{0.95238095238095238095}", False),
    ("The answer is 20/21", False),                      # 'answer is' without 'final': no marker
    ("I computed 20/21.", False),                        # no last-number fallback
    ("\\boxed{20/21} or maybe \\boxed{1}", False),       # hedging
    ("\\boxed{20/21, 1}", False),                        # several values for a single-valued question
    ("\\boxed{20/21}\nFinal answer: 1", False),          # conflicting markers
    ("\\boxed{\\text{20/21}}", False),
    ("Final answer: __import__('os')", False),
    ("\\boxed{2^2^2^2^2^2}", False),                     # power tower rejected before evaluation
    ("", False),
])
def test_math_checker_is_exact_and_rejects_format_traps(reply, ok):
    assert rb.check_math_answer(reply, TASKS["telescoping_sum"]).ok is ok


def test_math_checker_symbolic_and_set_answers():
    assert rb.check_math_answer("\\boxed{sqrt(2+sqrt(3))/2}", TASKS["cos_pi_12"]).ok
    assert not rb.check_math_answer("\\boxed{0.9659258262890683}", TASKS["cos_pi_12"]).ok
    assert rb.check_math_answer("\\boxed{x^2(3\\ln x + 1)}", TASKS["derivative_xlnx"]).ok
    assert not rb.check_math_answer("\\boxed{3x^2 ln(x)}", TASKS["derivative_xlnx"]).ok
    assert rb.check_math_answer("\\boxed{e-2}", TASKS["integral_x2ex"]).ok
    assert rb.check_math_answer("\\boxed{\\{2/3\\}}", TASKS["abs_equation"]).ok
    assert not rb.check_math_answer("\\boxed{\\{2/3, -4\\}}", TASKS["abs_equation"]).ok     # extraneous root
    assert not rb.check_math_answer("\\boxed{2/3, 2/3, -4}", TASKS["abs_equation"]).ok
    assert rb.check_math_answer("Final answer: x = 2/3", TASKS["abs_equation"]).ok


def test_every_math_gold_passes_and_every_known_wrong_answer_and_trap_fails():
    for task in SUITE.tasks:
        if task["domain"] != "math":
            continue
        assert rb.check_math_answer(f"\\boxed{{{task['answer']}}}", task).ok, task["id"]
        for wrong in task["wrong_answers"]:
            assert not rb.check_math_answer(f"\\boxed{{{wrong}}}", task).ok, (task["id"], wrong)
        for trap in task["traps"]:
            assert not rb.check_math_answer(trap["text"], task).ok, (task["id"], trap["name"])


# ------------------------------------------------------------------ coding (real sandbox)
def test_code_references_pass_and_cheats_and_traps_fail_in_real_sandbox():
    sandbox_or_skip()
    report = rb.validate_suite(SUITE)
    assert report["discriminates"] and report["skipped"] == 0
    code_rows = [r for r in report["tasks"] if r["domain"] == "code"]
    assert len(code_rows) == 8
    for row in code_rows:
        assert row["must_pass"] == {"reference": "passed"}
        assert len(row["must_fail"]) >= 6 and set(row["must_fail"].values()) == {"failed"}, row


def test_cheats_that_pass_the_visible_example_are_caught_only_by_hidden_cases():
    sandbox_or_skip()
    task = TASKS["min_coins"]
    greedy = next(c for c in task["cheats"] if c["name"] == "greedy")
    assert rb.check_code_answer(rb.code_reply(greedy["code"]), task, visible_only=True).ok
    assert not rb.check_code_answer(rb.code_reply(greedy["code"]), task).ok


def test_score_responses_reports_wilson_intervals_and_missing_as_wrong():
    sandbox_or_skip()
    responses = {t["id"]: f"\\boxed{{{t['answer']}}}" for t in SUITE.tasks if t["domain"] == "math"}
    responses["min_coins"] = rb.code_reply(TASKS["min_coins"]["reference"])
    report = rb.score_responses(SUITE, responses)
    s = report["summary"]
    assert s["by_domain"]["math"]["accuracy"] == 1.0
    assert s["by_domain"]["code"]["correct"] == 1 and s["by_domain"]["code"]["n"] == 8
    lo, hi = s["overall"]["wilson95"]
    assert lo < s["overall"]["accuracy"] < hi and s["complete"]


def test_cli_list_and_score(tmp_path):
    out = tmp_path / "r.json"
    responses = tmp_path / "resp.json"
    responses.write_text(json.dumps({"telescoping_sum": "\\boxed{20/21}"}))
    assert rb.main(["list"]) == 0
    assert rb.main(["score", "--responses", str(responses), "--out", str(out)]) == 0
    assert json.loads(out.read_text())["summary"]["overall"]["correct"] == 1


# ------------------------------------------------------------------ adaptive harness
def test_compression_keeps_question_and_cuts_prompt_tokens():
    for task in SUITE.tasks:
        full, small = ra.build_prompt(task, False), ra.build_prompt(task, True)
        assert small.has_question and task["question"] in small.text
        assert small.tokens < full.tokens / 3


def test_simulated_solver_is_deterministic_and_respects_noise_levels():
    task = TASKS["telescoping_sum"]
    prompt = ra.build_prompt(task, True)
    a = [ra.SimulatedSolver("sim_strong", 3).sample(task, prompt, i) for i in range(5)]
    b = [ra.SimulatedSolver("sim_strong", 3).sample(task, prompt, i) for i in range(5)]
    assert a == b
    strong, weak = ra.SimulatedSolver("sim_strong", 0), ra.SimulatedSolver("sim_weak", 0)
    assert strong.p_correct(task) > weak.p_correct(task)
    hits = sum(rb.check_math_answer(strong.sample(task, prompt, i)[0], task).ok for i in range(400))
    assert abs(hits / 400 - strong.p_correct(task) * (1 - ra.PROFILES["sim_strong"]["unmarked"])) < 0.08
    lost = ra.Prompt("filler only", 3, False)
    assert not any(rb.check_math_answer(strong.sample(task, lost, i)[0], task).ok for i in range(50))


def test_policies_trade_tokens_for_accuracy_on_math_subset():
    math_only = rb.Suite(SUITE.name, SUITE.version, SUITE.disclaimer,
                         tuple(t for t in SUITE.tasks if t["domain"] == "math"), SUITE.digest)

    class FixedRouter:
        def route(self, text):
            return "medium", 1.0

    report = ra.evaluate(math_only, profiles=("sim_strong",), seeds=(0, 1), router=FixedRouter())
    pol = report["profiles"]["sim_strong"]["policies"]
    assert pol["single"]["samples_per_task"] == 1.0 and pol["bon9"]["samples_per_task"] == 9.0
    assert pol["bon9"]["tokens_per_task"] > pol["bon5"]["tokens_per_task"] > pol["single"]["tokens_per_task"]
    assert pol["early_stop9"]["samples_per_task"] < 9.0
    assert pol["early_stop9"]["tokens_per_task"] < pol["bon9"]["tokens_per_task"]
    assert pol["adaptive"]["tokens_per_task"] < pol["adaptive_full_ctx"]["tokens_per_task"]
    for p in pol.values():
        assert p["unverified"] == 0 and 0 <= p["wilson95_pooled"][0] <= p["accuracy"] <= p["wilson95_pooled"][1]
    cmp_ = report["profiles"]["sim_strong"]["paired_vs_baselines"]["adaptive_vs_bon9"]
    assert cmp_["accuracy"]["lo"] <= cmp_["accuracy"]["delta"] <= cmp_["accuracy"]["hi"]
    assert cmp_["token_ratio"] < 1


def test_difficulty_router_reuses_routing_dataset():
    router, n = ra.train_difficulty_router()
    assert n > 20
    label, conf = router.route(TASKS["min_coins"]["question"])
    assert label in ("easy", "medium", "hard") and 0 < conf <= 1


def test_published_results_are_labelled_simulated():
    data = json.loads((ROOT / "docs" / "results" / "reasoning_adaptive.json").read_text())
    assert "SIMULATED" in data["label"] and data["suite_sha256"] == SUITE.digest
    assert data["suite_validation"]["discriminates"] and len(data["seeds"]) >= 5
    for profile in data["profiles"].values():
        for policy in profile["policies"].values():
            assert {"accuracy", "tokens_per_task", "acc_per_1k_tokens"} <= set(policy)
