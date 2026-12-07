"""ws_autoarch: NAS/HPO algorithm comparison on a tiny TinyLM arithmetic objective. Run: nice -n 10 python experiments/ws_autoarch.py"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

torch.set_num_threads(1)
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from vincent.research.autoarch import arch, bo, pareto  # noqa: E402
from vincent.training.hpo import successive_halving  # noqa: E402

STEPS, BUDGET, SEEDS = 99, 16, [0, 1, 2]
T0 = time.time()
ms = lambda a: {"mean": float(np.mean(a)), "std": float(np.std(a, ddof=1)) if len(a) > 1 else 0.0}  # noqa: E731


def synthetic():
    out = {}
    for name, f, d, opt in [("branin", bo.branin, 2, bo.BRANIN_MIN), ("hartmann3", bo.hartmann3, 3, bo.HARTMANN3_MIN)]:
        out[name] = {}
        for an, a in [("random", bo.random_search), ("aging_evo", bo.aging_evolution), ("bo_matern", bo.bayes_opt),
                      ("bo_rbf", lambda f, d, n, seed: bo.bayes_opt(f, d, n, seed, kernel=bo.rbf))]:
            reg = [min(a(f, d, 40, seed=s)[1]) - opt for s in range(6)]
            out[name][an] = {"final_regret": ms(reg)}
    return out


def run_arch():
    obj = arch.CachedObjective(ROOT / "docs/results/ws_autoarch_evals.jsonl", steps=STEPS)
    runs = {a: [] for a in ["random", "aging_evo", "bo_ei", "succ_halving"]}   # list of (cost, best_so_far, [(cfg-record)])
    for s in SEEDS:
        for an, fn in [("random", bo.random_search), ("aging_evo", bo.aging_evolution), ("bo_ei", bo.bayes_opt)]:
            xs, ys = fn(obj.loss, len(arch.KEYS), BUDGET, seed=s)
            runs[an].append({"cfgs": [arch.decode(x) for x in xs]})
        # successive halving: same cost = BUDGET full evals (n*(1/3)+n/3*1 = 2n/3 -> n = 1.5*BUDGET... use n=24 -> 16)
        space = {k: ("int", 0, len(v) - 1) for k, v in arch.GRID.items()}
        log = []

        def sh_obj(c, b):
            cfg = arch.decode([(c[k] + 0.5) / len(arch.GRID[k]) for k in arch.KEYS])
            r = obj.record(cfg, b)
            log.append((b / STEPS, r["acc"], b, cfg))
            return r["acc"]
        successive_halving(sh_obj, space, n_configs=24, min_budget=STEPS // 3, eta=3, max_budget=STEPS, seed=s)
        cost, best, curve, cf = 0.0, 0.0, [], []
        for c, a, b, cfg in log:
            cost += c
            if b == STEPS:
                best = max(best, a)
                cf.append(cfg)
            curve.append((cost, best))
        runs["succ_halving"].append({"curve": curve, "cfgs": cf, "total_cost": cost})
        print(f"seed {s} done t={time.time()-T0:.0f}s calls={obj.calls}", flush=True)
    res = {}

    def at(c, r):                                  # SH best-so-far at cumulative cost <= c (full-eval equivalents)
        v = [b for cc, b in r["curve"] if cc <= c + 1e-9]
        return v[-1] if v else 0.0
    res["succ_halving"] = [[at(c, r) for c in range(1, BUDGET + 1)] for r in runs["succ_halving"]]
    # random/EA/BO curves: recompute best-so-far accuracy from cache
    for an in ["random", "aging_evo", "bo_ei"]:
        res[an] = [list(np.maximum.accumulate([obj.record(c)["acc"] for c in r["cfgs"]])) for r in runs[an]]
    summary = {an: {"best_so_far_mean": [float(np.mean([c[i] for c in cs])) for i in range(BUDGET)],
                    "final": ms([c[-1] for c in cs]), "finals": [c[-1] for c in cs]} for an, cs in res.items()}
    # Pareto over all unique evaluated configs, per algorithm (union over seeds)
    allr = [r for r in obj.cache.values() if r["steps"] == STEPS]
    ref = (0.0, math.log10(max(r["params"] for r in allr)) + 0.05, math.log10(max(r["flops"] for r in allr)) + 0.05)
    objv = lambda r: (-r["acc"], math.log10(r["params"]), math.log10(r["flops"]))  # noqa: E731
    pf = {}
    for an, rs_ in runs.items():
        hvs = []
        for r in rs_:
            pts = [objv(obj.record(c)) for c in r["cfgs"]]
            hvs.append(pareto.hypervolume(pts, ref))
        pf[an] = ms(hvs)
    front = [allr[i] for i in pareto.pareto_front([objv(r) for r in allr])]
    front.sort(key=lambda r: r["params"])
    sel = pareto.compute_aware_select([r["acc"] for r in allr], [r["flops"] for r in allr], lam=0.05)
    return obj, summary, {"hypervolume_by_algo": pf, "n_unique_evaluated": len(allr), "front": [{"cfg": r["config"], "acc": r["acc"], "params": r["params"], "flops": r["flops"]} for r in front],
                          "front_size": len(front), "compute_aware_pick": {"cfg": allr[sel]["config"], "acc": allr[sel]["acc"], "flops": allr[sel]["flops"]},
                          "best_acc_overall": max(r["acc"] for r in allr), "ref_point": ref}


def proxy(obj, n=8):
    rng = np.random.default_rng(7)
    cfgs = [arch.decode(rng.random(6)) for _ in range(n)]
    a33 = [obj.record(c, 33)["acc"] for c in cfgs]
    a99 = [obj.record(c, 99)["acc"] for c in cfgs]
    fin = [obj.record(c, 300)["acc"] for c in cfgs]
    return {"n": n, "spearman_33_vs_300": arch.spearman(a33, fin), "spearman_99_vs_300": arch.spearman(a99, fin),
            "acc33": a33, "acc99": a99, "acc300": fin}


def pbt_cmp():
    cfg = arch.decode([0.4, 0.4, 0.4, 0.4, 0.0, 0.0])
    out = {"cfg": cfg}
    for name, ex in [("pbt", True), ("independent", False)]:
        out[name] = ms([arch.pbt(cfg, pop=4, rounds=4, steps_per_round=30, seed=s, exploit=ex)["best"] for s in SEEDS])
    return out


if __name__ == "__main__":
    out = {"config": {"steps": STEPS, "eval_budget": BUDGET, "seeds": SEEDS, "task": "TinyLM '+' hi=30, token-acc"}}
    out["synthetic_40evals_6seeds"] = synthetic()
    print("synthetic", time.time() - T0, flush=True)
    obj, out["arch_search"], out["pareto"] = run_arch()
    print("arch", time.time() - T0, flush=True)
    out["proxy"] = proxy(obj)
    print("proxy", time.time() - T0, flush=True)
    out["pbt"] = pbt_cmp()
    out["cpu_seconds"] = time.process_time()
    (ROOT / "docs/results").mkdir(parents=True, exist_ok=True)
    (ROOT / "docs/results/ws_autoarch.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps({k: out[k] for k in ["synthetic_40evals_6seeds", "proxy", "pbt"]}, indent=1, default=float))
    print({a: v["final"] for a, v in out["arch_search"].items()}, out["pareto"]["hypervolume_by_algo"], out["cpu_seconds"])
