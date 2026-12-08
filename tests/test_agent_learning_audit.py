"""Adversarial regression tests for the audited planner / experience / regression WIP.

Each test reproduces a defect found in the audit (it failed before the fix).
"""
import json
import os

import pytest

from vincent.agents.experience import ExperienceStore, PoisonError, entry_hash, hidden_literals
from vincent.agents.planner import MeteredProvider, Planner
from vincent.agents.simulated_policy import task_fingerprint
from vincent.benchmarks import adversarial_code as adv
from vincent.code_checks import check_source
from vincent.improve.regression import accept_improvement, freeze_regression_set, run_regression

SUITE = adv.load_suite()
TASKS = SUITE.by_id() if hasattr(SUITE, "by_id") else {t["id"]: t for t in SUITE.tasks}
SINGLE = TASKS["strict_port_parse"]


@pytest.fixture(autouse=True)
def sandbox():
    probe = check_source("def f(x):\n    return x\n", ("f", [{"args": [1], "expected": 1},
                                                          {"args": [2], "expected": 2}], "s"), 5)
    if probe.status == "skipped":
        if os.environ.get("VINCENT_REQUIRE_NAMESPACE_TEST") == "1":
            pytest.fail(probe.detail)
        pytest.skip(probe.detail)


def ref(task):
    return adv.solution_reply(task, task["reference"])


def cheat(task, i=0):
    return adv.solution_reply(task, task["cheats"][i])


def _passed(tmp_path, task, reply=None):
    return Planner().run(task, adv.materialize(task, tmp_path), adv.replay([reply or ref(task)]))


# ------------------------------------------------------------------ experience store

def test_load_rejects_forged_entry_with_recomputed_hash(tmp_path):
    """The content hash is not a MAC: an attacker can write a cheat with a valid sha256."""
    entry = {"kind": "trajectory", "fingerprint": task_fingerprint(SINGLE), "task_id": SINGLE["id"],
             "task": SINGLE["task"], "editor": "single", "fix": cheat(SINGLE, 1), "patch": "forged",
             "failure": {}, "check_suite": "x", "provenance": {}}
    entry["sha256"] = entry_hash(entry)
    path = tmp_path / "store.jsonl"
    path.write_text(json.dumps(entry) + "\n")
    store = ExperienceStore.for_suite(SUITE)
    assert store.load(path) == 1 and not store.entries
    assert ExperienceStore().load(path) == 1          # no re-verifier configured: fail closed


def test_fingerprint_is_computed_not_caller_supplied(tmp_path):
    store, r = ExperienceStore.for_suite(SUITE), _passed(tmp_path, SINGLE)
    other = task_fingerprint(TASKS["exact_floor_sqrt"])
    with pytest.raises(PoisonError):
        store.add_verified(kind="trajectory", task=SINGLE, fingerprint=other, editor_result=r.editor_result,
                           fix=r.passing_reply)
    assert not store.entries


def test_mislabelled_task_text_is_refused(tmp_path):
    """A passing fix for task A filed under task B's text would be retrieved for B."""
    store, r = ExperienceStore.for_suite(SUITE), _passed(tmp_path, SINGLE)
    forged_task = dict(SINGLE, task=TASKS["exact_floor_sqrt"]["task"])
    with pytest.raises(PoisonError):
        store.add_verified(kind="trajectory", task=forged_task, editor_result=r.editor_result,
                           fix=r.passing_reply)


def test_lookup_table_of_hidden_cases_is_not_stored(tmp_path):
    """A correct fix that also embeds hidden-case inputs/expected values would leak them into prompts."""
    store = ExperienceStore.for_suite(SUITE)
    leaky = ref(SINGLE).replace("```python\n", "```python\n_SEEN = {'8_0': None, '0080': 80, '+80': None}\n")
    r = _passed(tmp_path, SINGLE, leaky)
    assert r.status == "passed"
    with pytest.raises(PoisonError):
        store.add_verified(kind="trajectory", task=SINGLE, editor_result=r.editor_result, fix=r.passing_reply)
    assert hidden_literals(SINGLE) and "abc" not in hidden_literals(SINGLE)   # visible example is not hidden


def test_hidden_expected_value_of_workspace_probe_is_not_stored():
    ws = TASKS["order_validation_workspace"]
    store = ExperienceStore.for_suite(SUITE)
    forged = type("R", (), {"status": "passed", "patch": "p", "suite": "s"})()
    leak = json.loads(adv.solution_reply(ws, ws["reference"]))
    first = next(iter(leak["files"]))
    leak["files"][first] += "\n# rejected:2.5 rejected:'3' rejected:None\n"
    with pytest.raises(PoisonError) as err:
        store.add_verified(kind="trajectory", task=ws, editor_result=forged, fix=json.dumps(leak))
    assert "hidden" in str(err.value)


def test_reference_fixes_are_still_admitted(tmp_path):
    store = ExperienceStore.for_suite(SUITE)
    for i, task in enumerate(SUITE.tasks):
        r = _passed(tmp_path / str(i), task)
        store.add_verified(kind="trajectory", task=task, editor_result=r.editor_result, fix=r.passing_reply)
    assert len(store.entries) == len(SUITE.tasks)


def test_export_is_decontaminated_against_benchmarks(tmp_path):
    """Rows copied from the adversarial suite must never be train-eligible, even with no eval list."""
    store, r = ExperienceStore.for_suite(SUITE), _passed(tmp_path / "w", SINGLE)
    store.add_verified(kind="trajectory", task=SINGLE, editor_result=r.editor_result, fix=r.passing_reply)
    counts = store.export_training_rows(tmp_path / "rows.jsonl")
    assert counts["train_eligible"] == 0 and counts["benchmark_contaminated"] == 1
    row = json.loads((tmp_path / "rows.jsonl").read_text())
    assert row["train_eligible"] is False and row["decontamination"]["matches"]


# ------------------------------------------------------------------ regression gate

def test_forged_regression_report_cannot_pass_gate():
    regset = freeze_regression_set(SUITE)
    base = {s: 0.5 for s in range(6)}
    cand = {s: 0.8 + 0.01 * s for s in range(6)}
    forged = {"pass": True, "skipped": 0, "regressions": 0, "regression_set_sha256": regset["sha256"],
              "items": len(regset["items"]), "rows": []}
    assert not accept_improvement(base, cand, forged, regset=regset)["accepted"]
    with pytest.raises(TypeError):
        accept_improvement(base, cand, forged)              # the frozen set is mandatory


def test_regression_set_with_dropped_cheats_and_recomputed_hash_is_refused():
    regset = freeze_regression_set(SUITE)
    items = [i for i in regset["items"] if not i["source"].startswith("cheat:")]
    from vincent.improve.regression import _digest
    weakened = dict(regset, items=items, sha256=_digest(items))
    with pytest.raises(ValueError):
        run_regression(weakened, SUITE, lambda task, reply: "passed")


def test_gate_refuses_candidate_trained_on_eval_tasks():
    regset = freeze_regression_set(SUITE)
    report = run_regression(regset, SUITE, lambda task, reply: "passed" if reply == ref(task) else "failed")
    assert report["pass"]
    base = {s: 0.5 for s in range(6)}
    cand = {s: 0.9 for s in range(6)}
    cand[0] = 0.91
    fps = [task_fingerprint(t) for t in SUITE.tasks]
    out = accept_improvement(base, cand, report, regset=regset, train_fingerprints=fps[:1], eval_fingerprints=fps)
    assert not out["accepted"] and any("contamination" in r for r in out["reasons"])
    ok = accept_improvement(base, cand, report, regset=regset, train_fingerprints=[], eval_fingerprints=fps)
    assert ok["accepted"]


# ------------------------------------------------------------------ budgets

def test_token_budget_includes_reply_and_is_never_exceeded():
    def inner(messages, max_tokens, timeout):
        return "x" * 40000
    meter = MeteredProvider(inner, max_calls=5, max_tokens=500)
    for _ in range(3):
        meter([{"role": "user", "content": "u"}], 4096, 1)
    assert meter.tokens <= 500 and meter.calls == 0 and meter.exhausted


def test_reply_longer_than_allocation_is_counted_and_stops_calls():
    def inner(messages, max_tokens, timeout):
        return "y" * 4000                      # ~1000 tokens, more than the 10-token allocation
    meter = MeteredProvider(inner, max_calls=5, max_tokens=2000)
    meter([{"role": "user", "content": "u"}], 10, 1)
    meter([{"role": "user", "content": "u"}], 10, 1)
    assert meter.tokens <= 2000 and meter.calls == 2 and meter.clipped == 2


# ------------------------------------------------------------------ experience in editors' prompts

def _capture(reply):
    seen = []

    def provider(messages, max_tokens, timeout):
        seen.append(messages)
        return reply
    return provider, seen


@pytest.mark.parametrize("task_id", ["strict_port_parse", "exact_cents_multi_module", "order_validation_workspace"])
def test_editors_put_bounded_experience_in_their_prompt(tmp_path, task_id):
    from vincent.agents.debugging import MAX_EXPERIENCE_CHARS
    task = TASKS[task_id]
    small = {"fingerprint": "a" * 64, "task": "t", "failure": {"failure": "wrong_result"}, "fix": "print(1)",
             "expected": "SECRET-not-in-view"}
    huge = {"fingerprint": "b" * 64, "task": "t", "failure": {}, "fix": "x" * (MAX_EXPERIENCE_CHARS + 10)}
    provider, seen = _capture(ref(task))
    r = adv.run_task(task, provider, tmp_path / "with", experience=[huge, small])
    assert r.status == "passed"
    prompt = json.loads(seen[0][-1]["content"])
    assert prompt["verified_experience"] == [{k: small[k] for k in ("fingerprint", "task", "failure", "fix")}]
    assert "SECRET" not in seen[0][-1]["content"]
    provider, seen = _capture(ref(task))
    adv.run_task(task, provider, tmp_path / "none")
    assert "verified_experience" not in json.loads(seen[0][-1]["content"])


def test_planner_retrieval_reaches_editor_prompt(tmp_path):
    store, r = ExperienceStore.for_suite(SUITE), _passed(tmp_path / "w", SINGLE)
    store.add_verified(kind="trajectory", task=SINGLE, editor_result=r.editor_result, fix=r.passing_reply)
    provider, seen = _capture(ref(SINGLE))
    out = Planner(store=store).run(SINGLE, adv.materialize(SINGLE, tmp_path / "x"), provider)
    assert out.status == "passed"
    user = json.loads(seen[0][-1]["content"])
    assert user["verified_experience"][0]["fingerprint"] == task_fingerprint(SINGLE)
