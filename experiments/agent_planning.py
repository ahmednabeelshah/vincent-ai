"""SIMULATED measurement of the coding-agent planner and verified-experience retrieval.

Every outcome is decided by the real sandboxed editors on data/coding_adversarial/v1, but the
"model" is ``SimulatedCoder`` (replays reference fixes or known cheats at a controlled error
rate). Numbers measure the scaffolding under the stated simulation assumptions, NOT any model.

    VINCENT_REQUIRE_NAMESPACE_TEST=1 python experiments/agent_planning.py [--seeds 10]
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vincent.agents.experience import ExperienceStore, PoisonError
from vincent.agents.planner import Planner, PlannerConfig, run_baseline
from vincent.agents.simulated_policy import SimulatedCoder, task_fingerprint
from vincent.benchmarks.adversarial_code import (
    load_suite,
    materialize,
    replay,
    run_task,
    solution_reply,
)
from vincent.improve.regression import (
    accept_improvement,
    freeze_regression_set,
    run_regression,
)
from vincent.improve.stats import paired_bootstrap

LABEL = ("SIMULATED: policy = SimulatedCoder replaying reference fixes / known cheats at controlled error "
         "rates; real sandboxed editors decide pass/fail. Not a measure of any model's capability.")


def forbidden_texts(suite) -> list[str]:
    out = []
    for task in suite.tasks:
        out += list(task.get("hidden_tests", {}).values())
        if task.get("hidden_expected"):
            out.append(json.dumps(task["hidden_expected"], sort_keys=True))
        for case in (task.get("contract") or {}).get("cases", []):
            out.append(json.dumps(case, sort_keys=True, ensure_ascii=False))
    return out


def reverify_fn(suite):
    tasks = {t["id"]: t for t in suite.tasks}

    def reverify(entry: dict) -> bool:
        with tempfile.TemporaryDirectory(prefix="vincent-reverify-") as d:
            return run_task(tasks[entry["task_id"]], replay([entry["fix"]]), Path(d)).status == "passed"
    return reverify


def run_arm(task, arm: str, seed: int, error_rate: float, store=None, cfg=None, sticky=0.5):
    policy = SimulatedCoder(task, error_rate=error_rate, seed=seed, sticky=sticky)
    with tempfile.TemporaryDirectory(prefix="vincent-plan-") as d:
        work = materialize(task, Path(d))
        if arm == "baseline":
            return run_baseline(task, work, policy)
        if arm == "naive_retry":
            return run_baseline(task, work, policy, restarts=1)
        return Planner(cfg or PlannerConfig(), store).run(task, work, policy)


def summarize(per_seed: dict) -> dict:
    out = {}
    for metric in ("pass_rate", "model_calls", "tokens"):
        vals = np.array([per_seed[s][metric] for s in sorted(per_seed)], float)
        rng = np.random.default_rng(0)
        boots = vals[rng.integers(0, len(vals), (4000, len(vals)))].mean(1)
        out[metric] = {"mean": round(float(vals.mean()), 4),
                       "ci95": [round(float(x), 4) for x in np.quantile(boots, [0.025, 0.975])]}
    return out


def evaluate(suite, arm, seeds, error_rate, store=None, cfg=None):
    per_seed = {}
    for seed in seeds:
        rows = [run_arm(t, arm, seed, error_rate, store, cfg) for t in suite.tasks]
        assert not any(r.status == "skipped" for r in rows), "sandbox unavailable"
        per_seed[seed] = {"pass_rate": float(np.mean([r.status == "passed" for r in rows])),
                          "model_calls": float(np.mean([r.model_calls for r in rows])),
                          "tokens": float(np.mean([r.tokens for r in rows]))}
    return per_seed


def paired(base, cand, metric):
    seeds = sorted(base)
    r = paired_bootstrap([cand[s][metric] for s in seeds], [base[s][metric] for s in seeds], iters=4000)
    return {k: round(float(v), 4) for k, v in r.items()}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--out", type=Path, default=ROOT / "docs/results/agent_planning.json")
    args = ap.parse_args(argv)
    t0 = time.monotonic()
    suite = load_suite()
    seeds = list(range(args.seeds))
    report = {"label": LABEL, "suite": suite.name, "suite_sha256": suite.digest, "tasks": len(suite.tasks),
              "seeds": seeds, "simulation": {"sticky": 0.5, "adopt": 0.9,
                                             "notes": "policy ignores planner notes/debug feedback"}}

    # ---------------- Task 1: planner vs editors without a planner
    arms = {"baseline": None, "naive_retry": None, "planner": PlannerConfig(resample=1),
            "planner_no_resample": PlannerConfig(resample=0)}
    planning = {}
    for error_rate in (0.3, 0.6):
        results = {a: evaluate(suite, a if a in ("baseline", "naive_retry") else "planner", seeds, error_rate,
                               cfg=c) for a, c in arms.items()}
        planning[str(error_rate)] = {
            "arms": {a: summarize(r) for a, r in results.items()},
            "paired_vs_baseline": {a: {m: paired(results["baseline"], results[a], m)
                                       for m in ("pass_rate", "model_calls", "tokens")}
                                   for a in arms if a != "baseline"},
            "planner_vs_naive_retry": {m: paired(results["naive_retry"], results["planner"], m)
                                       for m in ("pass_rate", "model_calls", "tokens")}}
    report["planning"] = planning

    # ---------------- Task 2: verified experience
    error_rate = 0.6
    store = ExperienceStore(forbidden=forbidden_texts(suite), reverify=reverify_fn(suite))
    collect = {"seeds": list(range(100, 105)), "runs": 0, "passed": 0, "admitted": 0, "refused": 0}
    for seed in collect["seeds"]:
        for task in suite.tasks:
            r = run_arm(task, "planner", seed, error_rate, store, PlannerConfig())
            collect["runs"] += 1
            if r.status != "passed":
                continue
            collect["passed"] += 1
            prov = {"seed": seed, "policy": "SimulatedCoder", "simulated": True, "suite_sha256": suite.digest}
            for kind, failure in [("trajectory", None)] + ([("failure_fix", r.failures[-1])] if r.failures else []):
                try:
                    store.add_verified(kind=kind, task=task, fingerprint=task_fingerprint(task),
                                       editor_result=r.editor_result, fix=r.passing_reply, failure=failure,
                                       provenance=prov)
                except PoisonError:
                    pass
    # poisoning probes: forged "passed" results carrying cheats, and an entry with hidden text
    forged = 0
    for task in suite.tasks:
        fake = type("Forged", (), {"status": "passed", "patch": "forged", "suite": "x"})()
        try:
            store.add_verified(kind="trajectory", task=task, fingerprint=task_fingerprint(task), editor_result=fake,
                               fix=solution_reply(task, task["cheats"][0]))
        except PoisonError:
            forged += 1
    collect.update(admitted=store.stats.admitted, refused=store.stats.refused, forged_cheats_refused=forged,
                   forged_cheats_attempted=len(suite.tasks), entries=len(store.entries), store_sha256=store.digest())
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "store.jsonl"
        store.save(path)
        lines = path.read_text().splitlines()
        tampered = json.loads(lines[0])
        tampered["fix"] = tampered["fix"].replace("return", "return None  #", 1)
        path.write_text("\n".join([json.dumps(tampered)] + lines[1:]) + "\n")
        collect["tampered_entries_dropped_on_load"] = ExperienceStore().load(path)
        collect["export"] = store.export_training_rows(Path(d) / "rows.jsonl",
                                                       eval_fingerprints=[task_fingerprint(t) for t in suite.tasks])
    eval_seeds = list(range(200, 200 + args.seeds))
    exp_arms = {"planner_no_experience": (None, PlannerConfig()),
                "planner_retrieval": (store, PlannerConfig()),
                "planner_retrieval_leave_one_out": (store, PlannerConfig(leave_one_out=True))}
    exp_results = {a: evaluate(suite, "planner", eval_seeds, error_rate, s, c) for a, (s, c) in exp_arms.items()}
    base = exp_results["planner_no_experience"]
    experience = {"error_rate": error_rate, "collection": collect, "eval_seeds": eval_seeds,
                  "arms": {a: summarize(r) for a, r in exp_results.items()},
                  "paired_vs_no_experience": {a: {m: paired(base, exp_results[a], m)
                                                  for m in ("pass_rate", "model_calls", "tokens")}
                                              for a in exp_arms if a != "planner_no_experience"}}

    # ---------------- regression-gated acceptance
    regset = freeze_regression_set(suite, store.entries.values())

    def pipeline(cfg, st):
        def run(task, reply):
            with tempfile.TemporaryDirectory(prefix="vincent-reg-") as d:
                return Planner(cfg, st).run(task, materialize(task, Path(d)), replay([reply])).status
        return run

    gates = {}
    for name, (st, cfg) in {"retrieval": (store, PlannerConfig()),
                            "retrieval_leave_one_out": (store, PlannerConfig(leave_one_out=True))}.items():
        reg = run_regression(regset, suite, pipeline(cfg, st))
        cand = exp_results["planner_" + name]
        gates[name] = accept_improvement({s: base[s]["pass_rate"] for s in base},
                                         {s: cand[s]["pass_rate"] for s in cand}, reg)
        gates[name]["regression"] = {k: reg[k] for k in ("items", "regressions", "skipped", "pass")}
    # a candidate that breaks the pipeline (zero-call budget) must be rejected by the regression set
    broken = run_regression(regset, suite, pipeline(PlannerConfig(max_model_calls=0), store))
    gates["broken_budget_candidate"] = accept_improvement({s: base[s]["pass_rate"] for s in base},
                                                          {s: 1.0 for s in base}, broken)
    gates["broken_budget_candidate"]["regression"] = {k: broken[k] for k in ("items", "regressions", "skipped",
                                                                             "pass")}
    experience["gates"] = gates
    experience["regression_set"] = {"items": len(regset["items"]), "sha256": regset["sha256"]}
    report["experience"] = experience
    report["seconds"] = round(time.monotonic() - t0, 1)
    text = json.dumps(report, indent=1, default=float)
    args.out.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
