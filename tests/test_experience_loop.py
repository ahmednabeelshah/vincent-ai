"""End-to-end verified learning loop with scripted components (real sandbox, no model):
collect verified experience -> retrieval in editor prompts -> decontaminated export ->
frozen regression set + cross-seed gate -> signed evidence -> human-approved promotion."""
import json
import os
import tempfile
from pathlib import Path

import pytest

from vincent.agents.experience import ExperienceStore
from vincent.agents.planner import Planner, PlannerConfig
from vincent.agents.simulated_policy import task_fingerprint
from vincent.benchmarks import adversarial_code as adv
from vincent.code_checks import check_source
from vincent.security.signing import SigningKey
from vincent.improve import promotion as P
from vincent.improve.experience_loop import (
    build_evidence,
    evaluate_candidate,
    promote_experience,
    read_stable,
    store_name,
)
from vincent.improve.regression import freeze_regression_set

SUITE = adv.load_suite()
TRAIN_IDS = ("strict_port_parse", "unicode_name_key")
TRAIN = [t for t in SUITE.tasks if t["id"] in TRAIN_IDS]
EVAL = [t for t in SUITE.tasks if t["id"] not in TRAIN_IDS]
SIGN, APPROVE = SigningKey.generate("evidence"), SigningKey.generate("approval")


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


def _collect(tmp_path, tasks):
    store = ExperienceStore.for_suite(SUITE, independent=True)
    for i, task in enumerate(tasks):
        r = Planner().run(task, adv.materialize(task, tmp_path / f"c{i}"), adv.replay([ref(task)]))
        store.add_verified(kind="trajectory", task=task, editor_result=r.editor_result, fix=r.passing_reply,
                           provenance={"source": "scripted-reference", "simulated": True})
    return store


def _pipeline(store):
    def run(task, reply):
        with tempfile.TemporaryDirectory() as d:
            return Planner(PlannerConfig(), store).run(task, adv.materialize(task, Path(d)), adv.replay([reply])).status
    return run


def _policy():
    return P.PromotionPolicy(evidence_public_key=SIGN.public, approval_public_key=APPROVE.public, memory_ledger=True, min_seeds=5)


def _evidence(tmp_path, store, base=None):
    base_scores = {s: 0.5 + 0.01 * (s % 2) for s in range(6)}
    cand_scores = {s: 0.8 + 0.01 * (s % 3) for s in range(6)}
    regset = freeze_regression_set(SUITE, store.entries.values())
    evals = [task_fingerprint(t) for t in EVAL]
    decision = evaluate_candidate(suite=SUITE, regset=regset, run=_pipeline(store), base_by_seed=base_scores,
                                  cand_by_seed=cand_scores,
                                  train_fingerprints=[e["fingerprint"] for e in store.entries.values()],
                                  eval_fingerprints=evals)
    export = tmp_path / "rows.jsonl"
    counts = store.export_training_rows(export, eval_fingerprints=evals)
    ev = build_evidence(store=store, base=base, decision=decision, base_by_seed=base_scores,
                        cand_by_seed=cand_scores, eval_fingerprints=evals, suite=SUITE, regset=regset,
                        export_path=export, signing_key=SIGN)
    return ev, decision, counts


def test_end_to_end_verified_learning_loop(tmp_path):
    store = _collect(tmp_path, TRAIN)
    assert len(store.entries) == len(TRAIN)

    # retrieval reaches the editor's prompt
    seen = []

    def spy(messages, max_tokens, timeout):
        seen.append(messages)
        return ref(TRAIN[0])
    assert Planner(store=store).run(TRAIN[0], adv.materialize(TRAIN[0], tmp_path / "r"), spy).status == "passed"
    assert json.loads(seen[0][-1]["content"])["verified_experience"]

    ev, decision, counts = _evidence(tmp_path, store)
    assert decision["accepted"], decision["reasons"]
    # rows copied from a public benchmark are exported for provenance but never train-eligible
    assert counts["rows"] == 2 and counts["train_eligible"] == 0 and counts["benchmark_contaminated"] == 2
    assert ev.gate_verdicts == {"seed_level_gate": True, "no_regression": True, "verifier": True,
                                "no_holdout_leak": True}

    state = tmp_path / "stable.json"
    policy = _policy()
    with pytest.raises(P.PromotionError):                       # no human approval -> refused
        promote_experience(store, ev, None, policy, state)
    token = P.mint_approval_token(ev.digest(), "operator", APPROVE)
    out = promote_experience(store, ev, token, policy, state)
    assert out["stable"] == store_name(store) == read_stable(state)
    with pytest.raises(P.PromotionError):                       # single use
        promote_experience(store, ev, token, policy, state)


def test_forged_or_contaminated_candidates_are_not_promoted(tmp_path):
    store = _collect(tmp_path, TRAIN)
    ev, _, _ = _evidence(tmp_path, store)
    policy, state = _policy(), tmp_path / "stable.json"

    forged = P.PromotionEvidence.from_json(json.loads(json.dumps(ev.to_json())))
    forged.per_seed["candidate"] = {str(s): 1.0 for s in range(6)}
    with pytest.raises(P.PromotionError):
        promote_experience(store, forged, P.mint_approval_token(forged.digest(), "op", APPROVE), policy, state)

    other = _collect(tmp_path / "o", TRAIN[:1])                  # evidence is bound to the evaluated store
    with pytest.raises(P.PromotionError):
        promote_experience(other, ev, P.mint_approval_token(ev.digest(), "op", APPROVE), policy, state)

    dirty = _collect(tmp_path / "d", TRAIN + EVAL[:1])          # memorised an evaluation task
    dirty_ev, decision, _ = _evidence(tmp_path, dirty)
    assert not decision["accepted"] and any("contamination" in r for r in decision["reasons"])
    assert dirty_ev.gate_verdicts["no_holdout_leak"] is False
    with pytest.raises(P.PromotionError):
        promote_experience(dirty, dirty_ev, P.mint_approval_token(dirty_ev.digest(), "op", APPROVE), policy, state)
    assert read_stable(state) is None
