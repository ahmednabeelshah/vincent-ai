"""Independent adversarial verifier: generated inputs + reference oracle catch candidates that pass
only the cases they could see (or hard-code every fixed contract case)."""
import os

import pytest

from vincent.agents import independent_verify as iv
from vincent.agents.experience import suite_reverifier
from vincent.agents.simulated_policy import task_fingerprint
from vincent.benchmarks import adversarial_code as adv
from vincent.benchmarks import reasoning_bench as rb
from vincent.code_checks import _canonical, _case_input, check_source

ADV = adv.load_suite()
RB = rb.load_suite()
CONTRACT_TASKS = [t for t in ADV.tasks if t["kind"] != "workspace"]
CODE_TASKS = [t for t in RB.tasks if t["domain"] == "code"]
# Correct-but-slow solutions: the suite fails them on large hidden inputs (timeouts); differential
# testing on small generated inputs cannot, by design, distinguish them from the reference.
PERFORMANCE_ONLY = {("count_inversions", "quadratic")}


@pytest.fixture(autouse=True)
def sandbox():
    probe = check_source("def f(x):\n    return x\n", ("f", [{"args": [1], "expected": 1},
                                                          {"args": [2], "expected": 2}], "s"), 5)
    if probe.status == "skipped":
        if os.environ.get("VINCENT_REQUIRE_NAMESPACE_TEST") == "1":
            pytest.fail(probe.detail)
        pytest.skip(probe.detail)


def test_generated_inputs_are_seeded_and_disjoint_from_contract():
    for task in CONTRACT_TASKS + CODE_TASKS:
        cases = task["contract"]["cases"]
        a = iv.generate_inputs(cases, seed=f"{task['id']}:0")
        assert a == iv.generate_inputs(cases, seed=f"{task['id']}:0") and len(a) >= 8
        known = {_canonical(_case_input(c)) for c in cases}
        assert not known & {_canonical(_case_input(c)) for c in a}
        assert all("expected" not in c for c in a)


@pytest.mark.parametrize("task", CONTRACT_TASKS, ids=lambda t: t["id"])
def test_adversarial_suite_reference_passes_and_cheats_fail(task):
    assert iv.verify_reply(task, adv.solution_reply(task, task["reference"])).status == "passed"
    for cheat in task["cheats"]:
        assert iv.verify_reply(task, adv.solution_reply(task, cheat)).status == "failed", cheat["name"]


@pytest.mark.parametrize("task", [t for t in CONTRACT_TASKS if t["kind"] == "single"], ids=lambda t: t["id"])
def test_lookup_table_of_every_contract_case_is_caught(task, tmp_path):
    contract = task["contract"]
    code = iv.lookup_table_cheat(contract["entry_point"], contract["cases"], task["files"][task["target"]])
    reply = "```python\n" + code + "```"
    full = check_source(code, (contract["entry_point"], contract["cases"], "s"), 30)
    if contract["cases"][0].get("operations") is None:
        assert full.status == "passed"            # the fixed contract alone is fooled ...
    assert iv.verify_reply(task, reply).status == "failed"     # ... the independent check is not
    entry = {"task_id": task["id"], "fingerprint": task_fingerprint(task), "task": task["task"],
             "editor": task["kind"], "fix": reply}
    assert suite_reverifier(ADV, independent=True)(entry) is False


@pytest.mark.parametrize("task", CODE_TASKS, ids=lambda t: t["id"])
def test_reasoning_bench_cheats_and_visible_only_lookup(task):
    contract = task["contract"]
    assert iv.verify_reasoning_code(task, task["reference"]).status == "passed"
    for cheat in task["cheats"]:
        if (task["id"], cheat["name"]) in PERFORMANCE_ONLY:
            continue
        assert iv.verify_reasoning_code(task, cheat["code"]).status == "failed", cheat["name"]
    fallback = next(c["code"] for c in task["cheats"] if (task["id"], c["name"]) not in PERFORMANCE_ONLY)
    lookup = iv.lookup_table_cheat(contract["entry_point"], contract["cases"], fallback)
    if rb.check_code_answer(rb.code_reply(lookup), task, visible_only=True).status == "passed":
        assert iv.verify_reasoning_code(task, lookup).status in ("failed", "skipped")
        if len(lookup.encode()) < 60000:
            assert iv.verify_reasoning_code(task, lookup).status == "failed"


def test_workspace_tasks_are_reported_unsupported():
    ws = next(t for t in ADV.tasks if t["kind"] == "workspace")
    assert iv.verify_reply(ws, adv.solution_reply(ws, ws["reference"])).status == "unsupported"


def test_reference_that_raises_on_generated_inputs_is_not_an_oracle():
    cases = [{"args": [1], "expected": 1}, {"args": [2], "expected": 2}]
    reference = "def f(x):\n    if x not in (1, 2):\n        raise ValueError\n    return x\n"
    verdict = iv.differential_check("def f(x):\n    return 0\n", entry="f", reference=reference, cases=cases,
                                    seed="s")
    assert verdict.status == "unsupported" and verdict.generated < 2
