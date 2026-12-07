"""ws_reasoning experiment: matched-compute (step generations) comparison of search algorithms, simulated policy.
Run: nice -n 10 /opt/vvenv/bin/python experiments/ws_reasoning.py [--quick]  -> docs/results/ws_reasoning.json"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import json
import random
import sys
import time

import numpy as np
import torch

torch.set_num_threads(1)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vincent.reasoning import arith as A, core as K, countdown as C, reward as R, search as S  # noqa: E402

QUICK = "--quick" in sys.argv
SEEDS = [0, 1, 2]
BUDGETS = [12, 24, 48, 96] if not QUICK else [12, 48]
N_TEST = 40 if not QUICK else 10
N_TRAIN = 120 if not QUICK else 30


def methods(is_cd):
    m = {
        "best_of_n": lambda c, p: S.best_of_n(c, p, 10 ** 6),
        "self_consistency": lambda c, p: S.self_consistency(c, p, 10 ** 6),
        "self_consistency_tau": lambda c, p: S.self_consistency(c, p, 10 ** 6, tau=0.95),
        "beam": lambda c, p: S.beam_search(c, p, 3, 3),
        "tot_bfs": lambda c, p: S.tot_bfs(c, p, 3, 3),
        "tot_dfs": lambda c, p: S.tot_dfs(c, p, 3),
        "got": lambda c, p: S.graph_of_thoughts(c, p, 3, 3),
        "mcts_uct": lambda c, p: S.mcts(c, p, 3, 1.0, "uct"),
        "mcts_puct": lambda c, p: S.mcts(c, p, 3, 1.0, "puct"),
        "backtracking": lambda c, p: S.backtracking_search(c, p),
        "uncertainty_stepwise": lambda c, p: S.uncertainty_stepwise(c, p),
    }
    if not is_cd:
        m["decompose"] = lambda c, p: A.decompose_solve(c, p, 3)
    return m


def evaluate(domain, gen, verifier, value, test, fn, budget, seed, step_check, final_check, correct):
    ok, used = [], []
    for i, p in enumerate(test):
        c = K.Ctx(domain, gen, value, verifier, budget=budget, seed=seed * 10007 + i,
                  step_check=step_check, final_check=final_check)
        r = fn(c, p)
        ok.append(bool(correct(p, r.steps)) if r.steps else False)
        used.append(r.gens)
    return float(np.mean(ok)), float(np.mean(used))


def ms(xs):
    return {"mean": float(np.mean(xs)), "std": float(np.std(xs))}


def run_setting(name, domain, verifier, mk_policy, train, test, correct, is_cd, step_check, final_check, out):
    res = {}
    aucs = []
    for seed in SEEDS:
        pol = mk_policy(seed)
        t0 = time.time()
        prm = R.RewardModel(domain, agg="last")
        ex, cost = R.math_shepherd_examples(domain, pol, correct, train, 2, 3, seed)
        prm.fit(ex, epochs=15)
        orm = R.RewardModel(domain, agg="last")
        orm.fit(R.outcome_examples(domain, pol, correct, train, 4, seed), epochs=15)
        # held-out PRM quality: AUC vs exact oracle step labels (countdown) on test prefixes
        rng = random.Random(seed)
        sc, lb = [], []
        for p in test:
            s = ()
            while not domain.is_terminal(p, s):
                s = s + (pol.propose(p, s, 1, rng)[0].text,)
                sc.append(prm(p, [s])[0])
                lb.append(float(domain.oracle_step_label(p, s)))
        aucs.append(R.auc(sc, lb))
        vals = {"prm": prm, "orm": orm, "random": K.random_value(seed)}
        for mname, fn in methods(is_cd).items():
            for vname in (["prm", "random"] if mname in ("beam", "tot_bfs", "tot_dfs", "got", "mcts_uct", "mcts_puct", "backtracking") else ["orm", "prm"] if mname in ("best_of_n",) else ["prm"]):
                for b in BUDGETS:
                    a, u = evaluate(domain, pol, verifier, vals[vname], test, fn, b, seed, step_check, final_check, correct)
                    res.setdefault(f"{mname}|{vname}", {}).setdefault(str(b), {"acc": [], "gens": []})
                    res[f"{mname}|{vname}"][str(b)]["acc"].append(a)
                    res[f"{mname}|{vname}"][str(b)]["gens"].append(u)
        print(name, "seed", seed, f"{time.time() - t0:.1f}s", "prm_auc", round(aucs[-1], 3), "label_cost", cost, flush=True)
    out[name] = {"prm_auc_vs_oracle": ms(aucs), "step_check": step_check, "final_check": final_check,
                 "methods": {k: {b: {"acc": ms(v["acc"]), "mean_gens_used": float(np.mean(v["gens"])), "per_seed": v["acc"]}
                                 for b, v in d.items()} for k, d in res.items()}}


def main():
    out = {"seeds": SEEDS, "budgets": BUDGETS, "n_test": N_TEST, "note": "simulated policy: search mechanics, not LLM reasoning"}
    d = C.CountdownDomain()
    v = C.CountdownVerifier(d)
    tr, te = C.split_pool(0, N_TEST)
    tr = tr[:N_TRAIN]
    for lab, sk, slip in [("countdown_skill1.5_slip0.1", 1.5, 0.1), ("countdown_skill0.5_slip0.3", 0.5, 0.3)]:
        mk = lambda s, sk=sk, slip=slip: C.SimCountdownPolicy(skill=sk, slip=slip, seed=s)
        run_setting(lab + "_goaltest", d, v, mk, tr, te, d.correct, True, False, True, out)
        run_setting(lab + "_stepverifier_only", d, v, mk, tr, te, d.correct, True, True, False, out)
    ad = A.ArithDomain()
    av = A.ArithVerifier()
    rng = random.Random(5)
    atr = [A.make_problem(5, rng) for _ in range(N_TRAIN)]
    ate = [A.make_problem(5, rng) for _ in range(N_TEST)]
    for lab, sc_ in [("arith_noverifier", False), ("arith_stepverifier", True)]:
        run_setting(lab, ad, av, lambda s: A.NoisyArithPolicy(seed=s), atr, ate, ad.correct, False, sc_, False, out)
    json.dump(out, open("docs/results/ws_reasoning.json", "w"), indent=1)
    print("wrote docs/results/ws_reasoning.json")


if __name__ == "__main__":
    main()
