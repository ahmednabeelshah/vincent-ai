"""Workstream 1 experiment: adaptive reasoning controller vs existing baselines at matched compute (CPU, simulated
step generators -- NOT a language-model result).

Settings
  A  arith_noisy_verifier : 5-op expressions, NoisyArithPolicy (systematic misconceptions), NO exact verifier at
                            test time; an independent noisy step verifier (tpr .9, tnr .8, 5% correlated errors) at
                            1 compute unit per call. Calibrator fitted on a disjoint calibration split.
  B  countdown_allocation : Game-of-24 with exact goal test; per-problem fixed budget vs pooled budget with
                            dynamic allocation (same total compute).
  C  arith_pooled         : the calibrated controller under a fixed per-problem cap vs a pooled budget allocated
                            to the least-confident problems.

Run:  OMP_NUM_THREADS=1 python experiments/frontier_adaptive_reasoning.py [--quick | --confirm]
      -> docs/results/frontier_adaptive_reasoning.json
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
import json  # noqa: E402
import random  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vincent.improve.stats import paired_bootstrap, wilson  # noqa: E402
from vincent.reasoning import arith as A, core as K, countdown as C, search as S  # noqa: E402
from vincent.reasoning import adaptive as AD, calibration as CAL  # noqa: E402

QUICK = "--quick" in sys.argv
CONFIRM = "--confirm" in sys.argv     # pre-declared confirmatory run on fresh seeds (see handoff)
SEEDS = [3, 4, 5] if CONFIRM else [0, 1, 2]
N_TEST = 40 if QUICK else 150
N_CAL = 40 if QUICK else 150
BUDGETS = [24, 48] if QUICK else [24, 48, 96]
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs", "results",
                   "frontier_adaptive_reasoning.json")

VER = dict(tpr=0.9, tnr=0.8, sys_err=0.05)
D = A.ArithDomain()


def step_truth(p, s):
    return bool(A.ArithVerifier().check_step(p, s))


def final_truth(p, s):
    return D.correct(p, s)


def problems(seed, split, n):
    rng = random.Random(10_000 * seed + (0 if split == "test" else 7))
    return [A.make_problem(5, rng) for _ in range(n)]


def ctx_for(policy, i, salt):
    return K.Ctx(D, policy, None, None, budget=10 ** 9, seed=1000 * salt + i, step_check=False, final_check=False)


def verifier(seed, i):
    return AD.NoisyVerifier(step_truth, final_truth, seed=7919 * seed + i, **VER)


# ------------------------------------------------------------------ setting A
def calibrate(seed, budget):
    """Run the never-stopping controller on the calibration split, fit P(leader correct | features) and estimate
    the verifier operating point and step prior there (labels only from the calibration split)."""
    pol = A.NoisyArithPolicy(seed=seed)
    cal_probs = problems(seed, "cal", N_CAL)
    X, y, g = [], [], []
    Xn, yn, gn = [], [], []
    # operating point + step prior from the calibration split (verifier verdicts vs exact labels)
    acc_t = acc_n = n_t = n_n = 0
    for i, p in enumerate(cal_probs):
        for verify, (XX, yy, gg) in ((True, (X, y, g)), (False, (Xn, yn, gn))):
            cfg = AD.AdaptiveConfig(max_compute=budget, target=2.0, verify=verify, backtrack=True)
            r = AD.AdaptiveReasoner(ctx_for(pol, i, 3 + verify), p, cfg, verifier(seed + 100, i) if verify else None)
            r.trace = []
            r.advance()
            for f, ans, _ in r.trace:
                XX.append(f)
                yy.append(ans == str(p.truth))
                gg.append(i)
            if verify:
                for pre, vs in r.verdicts.items():
                    t = step_truth(p, pre)
                    if t:
                        n_t += len(vs)
                        acc_t += sum(vs)
                    else:
                        n_n += len(vs)
                        acc_n += sum(1 for v in vs if not v)
    tpr = acc_t / max(1, n_t)
    tnr = acc_n / max(1, n_n)
    prior = n_t / max(1, n_t + n_n)
    cal = CAL.FeatureCalibrator().fit(X, y)
    cal_nv = CAL.FeatureCalibrator().fit(Xn, yn)
    xv = CAL.split_fit_eval(X, y, g)
    return {"cal": cal, "cal_nv": cal_nv, "tpr": tpr, "tnr": tnr, "step_prior": prior,
            "crossfit_ece": CAL.ece(xv, y), "n_snapshots": len(y)}


def run_A(args):
    seed, budget = args
    t0 = time.perf_counter()
    cb = calibrate(seed, budget)
    op = dict(tpr=min(0.99, max(0.51, cb["tpr"])), tnr=min(0.99, max(0.51, cb["tnr"])),
              step_prior=min(0.99, max(0.5, cb["step_prior"])))
    pol = A.NoisyArithPolicy(seed=seed)
    test = problems(seed, "test", N_TEST)
    n_roll = max(1, budget // 5)
    out = {}

    def rec(name, i, p, ans, conf, compute, secs, extra=None):
        d = out.setdefault(name, {"correct": [], "conf": [], "compute": [], "seconds": [], "extra": []})
        d["correct"].append(ans == str(p.truth))
        d["conf"].append(float(conf))
        d["compute"].append(int(compute))
        d["seconds"].append(secs)
        if extra:
            d["extra"].append(extra)

    for i, p in enumerate(test):
        # oracle ceiling: does ANY of n_roll independent rollouts contain the right answer?
        c = ctx_for(pol, i, 9)
        anyc = False
        for _ in range(n_roll):
            s = S.rollout(c, p)
            anyc |= D.correct(p, s)
        out.setdefault("_oracle_any_correct", []).append(anyc)

        t = time.perf_counter()
        r = S.self_consistency(ctx_for(pol, i, 1), p, n_roll)
        rec("sc_fixed", i, p, r.answer, r.info.get("vote_share", 0.0), r.gens, time.perf_counter() - t)
        t = time.perf_counter()
        r = S.self_consistency(ctx_for(pol, i, 1), p, n_roll, tau=0.95)
        rec("sc_tau95", i, p, r.answer, r.info.get("vote_share", 0.0), r.gens, time.perf_counter() - t)
        t = time.perf_counter()
        c = ctx_for(pol, i, 1)
        c.budget.max_gens = budget
        r = S.uncertainty_stepwise(c, p)
        rec("uncertainty_stepwise", i, p, r.answer, r.info.get("vote_share", 0.0), r.gens, time.perf_counter() - t)

        base = AD.AdaptiveConfig(max_compute=budget, **op)
        rr = AD.verifier_rerank(ctx_for(pol, i, 1), p, max(1, budget // 10), verifier(seed, i), base)
        rec("verifier_rerank", i, p, rr.answer, rr.raw_confidence, rr.compute, rr.seconds)

        variants = {
            "adaptive_raw": (dict(backtrack=True), None),
            "adaptive_cal": (dict(backtrack=True), cb["cal"]),
            "adaptive_cal_no_repair": (dict(repair=False, backtrack=True), cb["cal"]),
            "adaptive_cal_no_backtrack": (dict(backtrack=False), cb["cal"]),
            "adaptive_cal_single_pass": (dict(explore=False, backtrack=True), cb["cal"]),
            "adaptive_cal_no_verify": (dict(verify=False), cb["cal_nv"]),
            "adaptive_full_budget": (dict(target=2.0, backtrack=True), cb["cal"]),
        }
        for name, (kw, cal) in variants.items():
            cfg = AD.AdaptiveConfig(**{**base.__dict__, **kw})
            ver = verifier(seed, i) if cfg.verify else None
            res = AD.adaptive_reason(ctx_for(pol, i, 1), p, cfg, ver, cal)
            rec(name, i, p, res.answer, res.confidence, res.compute, res.seconds,
                {"repairs": res.repairs, "backtracks": res.backtracks, "passes": res.passes, "stopped": res.stopped})
    return {"seed": seed, "budget": budget, "calibration": {k: v for k, v in cb.items() if k not in ("cal", "cal_nv")},
            "calibrator_weights": dict(zip(AD.FEATURES, cb["cal"].to_dict()["w"])), "methods": out,
            "seconds": time.perf_counter() - t0}


# ------------------------------------------------------------------ setting B
def run_B(args):
    seed, budget = args
    _, test = C.split_pool(seed=seed, n_test=N_TEST if not QUICK else 30)
    dom = C.CountdownDomain()
    pol = C.SimCountdownPolicy(skill=1.5, slip=0.1, seed=seed)

    def solvers():
        return [AD.GoalTestSolver(K.Ctx(dom, pol, None, C.CountdownVerifier(dom), budget=0, seed=17 * seed + i,
                                        step_check=True, final_check=True), p) for i, p in enumerate(test)]

    res = {}
    # uniform split: each problem gets exactly `budget`
    sv = solvers()
    for s in sv:
        s.advance(budget)
    res["uniform"] = {"solved": [s.solved for s in sv], "compute": [s.compute for s in sv]}
    total = budget * len(test)
    # pooled, round robin (priority = -compute)
    sv = solvers()
    st = AD.allocate(sv, total, chunk=max(4, budget // 4), priority=lambda s: -s.compute)
    res["pooled_round_robin"] = {"solved": [s.solved for s in sv], "compute": [s.compute for s in sv], **st}
    # pooled, empirical-Bayes posterior predictive success after a probe round
    sv = solvers()
    probe = max(4, budget // 4)
    for s in sv:
        s.advance(probe)
    a, b = AD.fit_beta_prior([int(s.solved) for s in sv], [max(1, s.attempts) for s in sv])
    st = AD.allocate(sv, total - sum(s.compute for s in sv), chunk=max(4, budget // 4),
                     priority=lambda s: a / (a + b + s.failures))
    res["pooled_posterior"] = {"solved": [s.solved for s in sv], "compute": [s.compute for s in sv],
                               "prior": [a, b], **st}
    return {"seed": seed, "budget": budget, "methods": res}


# ------------------------------------------------------------------ setting C
def run_C(args):
    seed, budget = args
    cb = calibrate(seed, budget * 2)
    op = dict(tpr=min(0.99, max(0.51, cb["tpr"])), tnr=min(0.99, max(0.51, cb["tnr"])),
              step_prior=min(0.99, max(0.5, cb["step_prior"])))
    pol = A.NoisyArithPolicy(seed=seed)
    test = problems(seed, "test", N_TEST)
    out = {}
    for name, cap in (("per_problem_cap", budget), ("pooled", budget * 2)):
        rs = [AD.AdaptiveReasoner(ctx_for(pol, i, 1), p, AD.AdaptiveConfig(max_compute=cap, target=0.95, backtrack=True,
                                                                          **op),
                                  verifier(seed, i), cb["cal"]) for i, p in enumerate(test)]
        if name == "per_problem_cap":
            for r in rs:
                r.advance()
        else:
            for r in rs:
                r.advance(budget // 2)                   # probe
            AD.allocate(rs, budget * len(test) - sum(r.compute for r in rs), chunk=8,
                        priority=lambda r: 1 - r.confidence())
        res = [r.result() for r in rs]
        out[name] = {"correct": [x.answer == str(p.truth) for x, p in zip(res, test)],
                     "compute": [x.compute for x in res], "conf": [x.confidence for x in res]}
    return {"seed": seed, "budget": budget, "methods": out}


# ------------------------------------------------------------------ aggregation
def summarize_A(runs):
    table = {}
    for b in BUDGETS:
        rs = [r for r in runs if r["budget"] == b]
        names = [n for n in rs[0]["methods"] if not n.startswith("_")]
        row = {"oracle_any_correct": float(np.mean(sum((r["methods"]["_oracle_any_correct"] for r in rs), [])))}
        base = {k: sum((r["methods"][k]["correct"] for r in rs), []) for k in ("sc_fixed", "verifier_rerank", "uncertainty_stepwise")}
        for n in names:
            corr = sum((r["methods"][n]["correct"] for r in rs), [])
            conf = sum((r["methods"][n]["conf"] for r in rs), [])
            comp = sum((r["methods"][n]["compute"] for r in rs), [])
            secs = sum((r["methods"][n]["seconds"] for r in rs), [])
            k = int(sum(corr))
            e = {"acc": k / len(corr), "wilson95": wilson(k, len(corr)), "n": len(corr),
                 "mean_compute": float(np.mean(comp)), "ms_per_problem": 1000 * float(np.mean(secs)),
                 "ece": CAL.ece(conf, corr), "brier": CAL.brier(conf, corr), "aurc": CAL.aurc(conf, corr),
                 "sel_acc@50": CAL.selective_accuracy(conf, corr, 0.5)}
            for bn, bv in base.items():
                if n != bn:
                    e[f"vs_{bn}"] = paired_bootstrap([float(x) for x in corr], [float(x) for x in bv])
            ex = sum((r["methods"][n]["extra"] for r in rs), [])
            if ex:
                e["mean_repairs"] = float(np.mean([x["repairs"] for x in ex]))
                e["mean_backtracks"] = float(np.mean([x["backtracks"] for x in ex]))
                e["mean_passes"] = float(np.mean([x["passes"] for x in ex]))
                e["stopped"] = {s: sum(1 for x in ex if x["stopped"] == s) for s in {x["stopped"] for x in ex}}
            row[n] = e
        row["calibration"] = [r["calibration"] for r in rs]
        table[str(b)] = row
    return table


def summarize_B(runs):
    table = {}
    for b in sorted({r["budget"] for r in runs}):
        rs = [r for r in runs if r["budget"] == b]
        row = {}
        uni = sum((r["methods"]["uniform"]["solved"] for r in rs), [])
        for n in rs[0]["methods"]:
            sol = sum((r["methods"][n]["solved"] for r in rs), [])
            comp = sum((r["methods"][n]["compute"] for r in rs), [])
            k = int(sum(sol))
            row[n] = {"solved": k / len(sol), "wilson95": wilson(k, len(sol)), "mean_compute": float(np.mean(comp)),
                      "vs_uniform": paired_bootstrap([float(x) for x in sol], [float(x) for x in uni])}
        table[str(b)] = row
    return table


def summarize_C(runs):
    table = {}
    for b in sorted({r["budget"] for r in runs}):
        rs = [r for r in runs if r["budget"] == b]
        row = {}
        cap = sum((r["methods"]["per_problem_cap"]["correct"] for r in rs), [])
        for n in rs[0]["methods"]:
            corr = sum((r["methods"][n]["correct"] for r in rs), [])
            comp = sum((r["methods"][n]["compute"] for r in rs), [])
            k = int(sum(corr))
            row[n] = {"acc": k / len(corr), "wilson95": wilson(k, len(corr)), "mean_compute": float(np.mean(comp)),
                      "max_compute": int(max(comp)),
                      "vs_per_problem_cap": paired_bootstrap([float(x) for x in corr], [float(x) for x in cap])}
        table[str(b)] = row
    return table


def main():
    t0 = time.perf_counter()
    jobs_a = [(s, b) for s in SEEDS for b in BUDGETS]
    jobs_b = [(s, b) for s in SEEDS for b in ([12, 24] if QUICK else [12, 24, 48])]
    jobs_c = [(s, b) for s in SEEDS for b in [24]]
    with ProcessPoolExecutor(max_workers=min(4, os.cpu_count() or 1)) as ex:
        fa = list(ex.map(run_A, jobs_a))
        fb = list(ex.map(run_B, jobs_b))
        fc = list(ex.map(run_C, jobs_c))
    res = {
        "what": "Simulated step generators + simulated independent verifier; measures orchestration policies, not "
                "learned model intelligence.",
        "config": {"seeds": SEEDS, "n_test": N_TEST, "n_cal": N_CAL, "budgets": BUDGETS, "verifier": VER,
                   "quick": QUICK},
        "A_arith_noisy_verifier": summarize_A(fa),
        "B_countdown_allocation": summarize_B(fb),
        "C_arith_pooled": summarize_C(fc),
        "calibrator_weights_seed0": [r["calibrator_weights"] for r in fa if r["seed"] == 0],
        "wall_seconds": time.perf_counter() - t0,
    }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    path = OUT.replace(".json", "_quick.json") if QUICK else OUT.replace(".json", "_confirm.json") if CONFIRM else OUT
    with open(path, "w") as f:
        json.dump(res, f, indent=1, default=float)
    print(json.dumps({k: v for k, v in res.items() if k.startswith(("A_", "B_", "C_"))}, indent=1, default=float)[:20000])
    print("wall", res["wall_seconds"])


if __name__ == "__main__":
    main()
