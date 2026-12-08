"""Independent measurement: does the effort router (``IntelligenceEngine.pick_effort`` = NeuralRouter route/confidence
+ DifficultyModel) beat fixed-effort baselines on held-out data?

Setup (SIMULATED backend, real engine/router code; quantifies policy behaviour, never model capability):
* router: ``NeuralRouter`` over the 8 routing classes, trained on the routing dataset TRAIN split, temperature-
  calibrated on DEV. Held-out prompts are built from the TEST split texts (never seen in training).
* tasks: each held-out text is followed by a seeded arithmetic question ``compute A * B + C``; ``hard`` (A or B > 40)
  raises ``SimSolver``'s error rate 0.05 -> 0.45. Ground truth is computed, scoring is exact match.
* policies: fixed ``none|low|medium|high|early_stop`` and ``auto`` (router), identical tasks and solver seeds.

Verdict: the router is justified only if, for every fixed policy using no more tokens than ``auto``, ``auto``'s paired
accuracy gain has a 95% bootstrap CI lower bound > 0, and no fixed policy is at least as accurate with fewer tokens.
"""
from __future__ import annotations

import random
from typing import Any, Dict, List

import numpy as np

from ..engine.engine import IntelligenceEngine
from ..engine.mocks import SimSolver
from ..engine.router import NeuralRouter
from ..engine.reasoning import canon
from .stats import paired_bootstrap, wilson

FIXED = ("none", "low", "medium", "high", "early_stop")


def _router(seed: int = 0) -> NeuralRouter:
    from ..routing import dataset as rd
    rows = rd.load()
    tr, dev = rd.split(rows, "train"), rd.split(rows, "dev")
    r = NeuralRouter(rd.CLASSES, hidden=32, seed=seed)
    r.fit([x["text"] for x in tr], [x["label"] for x in tr], epochs=40, seed=seed,
          val=([x["text"] for x in dev], [x["label"] for x in dev]))
    return r


def heldout_tasks(n: int, seed: int = 0) -> List[Dict[str, Any]]:
    from ..routing import dataset as rd
    test = rd.split(rd.load(), "test")
    rng = random.Random(f"router-eval:{seed}")
    out = []
    for i in range(n):
        hard = rng.random() < 0.5
        a, b = (rng.randint(41, 99), rng.randint(2, 99)) if hard else (rng.randint(2, 30), rng.randint(2, 30))
        c = rng.randint(1, 99)
        ctx = test[i % len(test)]["text"]
        out.append({"prompt": f"{ctx}\nAlso: compute {a} * {b} + {c}.", "truth": str(a * b + c), "hard": hard})
    return out


def _run(policy: str, tasks, router, solver_seed: int) -> Dict[str, Any]:
    eng = IntelligenceEngine(SimSolver(seed=solver_seed), router=router, effort_router=(policy == "auto"))
    ok, tok, eff = [], [], []
    for t in tasks:
        r = eng.solve(t["prompt"], effort=policy)
        ok.append(float(r.answer is not None and canon(r.answer) == canon(t["truth"])))
        tok.append(r.tokens)
        eff.append(r.effort)
    return {"ok": ok, "tokens": tok, "efforts": eff}


def evaluate(n: int = 200, solver_seeds=(0, 1, 2), seed: int = 0) -> Dict[str, Any]:
    router = _router(seed)
    tasks = heldout_tasks(n, seed)
    res: Dict[str, Dict[str, List]] = {}
    for pol in FIXED + ("auto",):
        agg = {"ok": [], "tokens": [], "efforts": []}
        for s in solver_seeds:
            r = _run(pol, tasks, router, s)
            for k in agg:
                agg[k] += r[k]
        res[pol] = agg
    table = {}
    for pol, r in res.items():
        k, m = int(sum(r["ok"])), len(r["ok"])
        table[pol] = {"accuracy": round(k / m, 4), "wilson95": [round(v, 4) for v in wilson(k, m)],
                      "mean_tokens": round(float(np.mean(r["tokens"])), 1),
                      "correct_per_1k_tokens": round(1000 * k / max(1, sum(r["tokens"])), 4)}
    auto = res["auto"]
    table["auto"]["effort_mix"] = {e: auto["efforts"].count(e) for e in sorted(set(auto["efforts"]))}
    vs = {}
    for pol in FIXED:
        d = paired_bootstrap(auto["ok"], res[pol]["ok"], seed=seed)
        vs[pol] = {"acc_delta": round(d["delta"], 4), "ci95": [round(d["lo"], 4), round(d["hi"], 4)],
                   "token_ratio": round(float(np.mean(auto["tokens"])) / max(1e-9, float(np.mean(res[pol]["tokens"]))), 3)}
    at = table["auto"]["mean_tokens"]
    cheaper = [p for p in FIXED if table[p]["mean_tokens"] <= at]
    dominated_by = [p for p in cheaper if table[p]["accuracy"] >= table["auto"]["accuracy"]]
    beats_all_cheaper = all(vs[p]["ci95"][0] > 0 for p in cheaper)
    justified = beats_all_cheaper and not dominated_by
    return {"label": "simulated solver (engine.mocks.SimSolver); real NeuralRouter/DifficultyModel/engine code; "
                     "measures routing POLICY, not model capability",
            "n_tasks": n, "solver_seeds": list(solver_seeds), "heldout": "routing dataset test split texts",
            "policies": table, "auto_vs_fixed": vs, "fixed_with_tokens_le_auto": cheaper,
            "auto_dominated_by": dominated_by, "justified": justified,
            "decision": ("keep effort router available by default" if justified else
                         "effort router NOT justified: 'auto' maps to 'early_stop' unless explicitly enabled "
                         "(IntelligenceEngine(effort_router=True) or VINCENT_EFFORT_ROUTER=1)")}
