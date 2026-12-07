#!/usr/bin/env python3
"""ws_algolab experiments: equal-compute, multi-seed comparisons of training algorithms on tiny byte-level arithmetic
LMs (81k params, CPU, one thread). Mechanics evidence only — NOT evidence about large-model behaviour.

Sections (run all, or a subset: python experiments/ws_algolab.py pref rl continual curriculum active):
  pref        DPO vs IPO vs ORPO vs KTO vs SimPO vs SFT-on-chosen, verifier-built pairs, from an under-trained '+' policy
  rl          PPO (value head + GAE) vs GRPO vs RLOO vs REINFORCE, exact-verifier reward (RLVR), same base
  continual   '+' -> '-' -> '*': naive vs EWC vs replay; forgetting matrix + backward transfer
  curriculum  easy->hard by operand size vs random order, from scratch on 2-digit '+'
  active      uncertainty (entropy / margin) vs random selection at equal label budget
Every test set is disjoint from the training prompts (split of the full operand grid). Results are merged into
docs/results/ws_algolab.json (section by section), with mean ± std over seeds and paired t-tests vs the baseline.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import copy
import json
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
torch.set_num_threads(1)

from vincent.training import tasks  # noqa: E402
from vincent.training.algolab import continual, core, data_order, preference, rl, stats  # noqa: E402

OUT = ROOT / "docs" / "results" / "ws_algolab.json"
Pair = Tuple[str, str]


def split(op: str, hi: int, n_test: int, seed: int = 12345) -> Tuple[List[Pair], List[Pair]]:
    """Disjoint train/test split of the full operand grid {0..hi}^2 (fixed seed: same test set for every run)."""
    grid = [(f"{a}{op}{b}=", str(tasks.OPS[op](a, b))) for a in range(hi + 1) for b in range(hi + 1)]
    random.Random(f"{seed}-{op}-{hi}").shuffle(grid)
    return grid[n_test:], grid[:n_test]


def summarize(per_seed: Dict[str, List[float]], baseline: str) -> Dict[str, object]:
    out = {k: stats.mean_std(v) for k, v in per_seed.items()}
    cmp_ = {k: stats.compare(v, per_seed[baseline]) for k, v in per_seed.items() if k != baseline}
    return {"per_seed": per_seed, "summary": out, f"vs_{baseline}": cmp_}


def base_policy(seed: int, train: Sequence[Pair], steps: int) -> torch.nn.Module:
    m = core.fresh(seed)
    core.sft_on(m, train, steps=steps, lr=3e-3, bs=64, seed=seed)
    return m


# ------------------------------------------------------------------ sections
def exp_pref(seeds: Sequence[int]) -> Dict[str, object]:
    train, test = split("+", 30, 250)
    arms = list(preference.METHODS)
    acc = {a: [] for a in arms}
    acc_tr = {a: [] for a in arms}
    ece = {a: [] for a in arms}
    shift = {a: [] for a in arms}
    meta = []
    for s in seeds:
        base = base_policy(s, train, 300)
        b = core.evaluate(base, test)
        rng = random.Random(s)
        pairs = preference.build_pairs(base, rng.sample(train, 500), n=4, seed=s)
        meta.append({"seed": s, "base_acc": b["acc"], "base_acc_train": core.evaluate(base, train[:250])["acc"], "base_ece": b["ece"],
                     "n_pairs": len(pairs)})
        held = preference.build_pairs(base, test[:120], n=4, seed=s + 1)
        for a in arms:
            m = preference.train_preference(a, base, pairs, steps=80, lr=1e-4, bs=32, seed=s)
            e = core.evaluate(m, test)
            acc[a].append(e["acc"])
            acc_tr[a].append(core.evaluate(m, train[:250])["acc"])
            ece[a].append(e["ece"])
            shift[a].append(preference.logp_shift(m, base, held))
        print("pref seed", s, meta[-1], {a: round(acc[a][-1], 3) for a in arms}, flush=True)
    res = summarize(acc, "dpo")
    res["vs_sft"] = {k: stats.compare(v, acc["sft"]) for k, v in acc.items() if k != "sft"}
    res["train_prompt_acc"] = summarize(acc_tr, "dpo")
    res["base"] = meta
    res["ece"] = {a: stats.mean_std(v) for a, v in ece.items()}
    res["logp_shift_heldout"] = {a: {k: stats.mean_std([d[k] for d in v]) for k in v[0]} for a, v in shift.items()}
    res["setup"] = {"task": "+ operands 0..30, 711 train / 250 test prompts", "base": "SFT 300 steps", "pairs": "500 train prompts x 4 samples",
                    "steps": 80, "bs_pairs": 32, "lr": 1e-4, "hparams": preference.DEFAULTS}
    return res


ITERS = 60


def exp_rl(seeds: Sequence[int]) -> Dict[str, object]:
    train, test = split("+", 30, 250)
    arms = ["ppo", "grpo", "rloo", "reinforce"]
    acc = {a: [] for a in arms}
    acc_tr = {a: [] for a in arms}
    rew = {a: [] for a in arms}
    meta = []
    for s in seeds:
        base = base_policy(s, train, 300)
        meta.append({"seed": s, "base_acc": core.evaluate(base, test)["acc"], "base_acc_train": core.evaluate(base, train[:250])["acc"]})
        for a in arms:
            m, log = rl.train_rl(a, base, train, iters=ITERS, P=8, G=8, epochs=2, lr=2e-4, seed=s)
            acc[a].append(core.evaluate(m, test)["acc"])
            acc_tr[a].append(core.evaluate(m, train[:250])["acc"])
            rew[a].append(sum(x["reward"] for x in log[:10]) / 10 - sum(x["reward"] for x in log[-10:]) / 10)
        print("rl seed", s, meta[-1], {a: round(acc[a][-1], 3) for a in arms}, flush=True)
    res = summarize(acc, "grpo")
    res["train_prompt_acc"] = summarize(acc_tr, "grpo")
    res["base"] = meta
    res["train_reward_gain_first10_to_last10"] = {a: stats.mean_std([-x for x in v]) for a, v in rew.items()}
    res["setup"] = {"iters": ITERS, "samples_per_iter": 64, "P": 8, "G": 8, "ppo": "64 prompts x 1 sample, GAE lambda .95, vf_coef .5",
                    "epochs": 2, "lr": 2e-4, "clip": 0.2, "kl_beta": 0.0, "reward": "1 if exact else 0"}
    return res


def exp_continual(seeds: Sequence[int], ewc_lambdas: Sequence[float]) -> Dict[str, object]:
    """Forgetting is measured on prompts each task was TRAINED on (retention of an acquired skill): with 256 problems per
    task and an 81k-param model, held-out generalisation of '-' and '*' is too low (< 0.2) to measure forgetting of."""
    ops = "+-*"
    stages = [split(o, 15, 0)[0] for o in ops]
    tests = [st[:120] for st in stages]
    arms = {"naive": ("naive", 0.0), "replay": ("replay", 0.0), **{f"ewc_{lam:g}": ("ewc", lam) for lam in ewc_lambdas}}
    out = {a: {"R": [], "bwt": [], "avg_acc": []} for a in arms}
    steps = 400
    for s in seeds:
        b0 = core.fresh(s)
        core.sft_on(b0, stages[0], steps=steps, lr=3e-3, seed=s)                  # stage 0 shared by all methods
        R0 = [[core.evaluate(b0, t)["acc"] for t in tests]]
        for a, (meth, lam) in arms.items():
            r = continual.run_sequence(meth, b0, stages, tests, steps, lr=3e-3, seed=s, ewc_lambda=lam, start_stage=1, R_prefix=R0)
            for k in ("R", "bwt", "avg_acc"):
                out[a][k].append(r[k])
        print("continual seed", s, {a: (round(out[a]["bwt"][-1], 3), round(out[a]["avg_acc"][-1], 3)) for a in arms}, flush=True)
    return {"bwt": summarize({a: out[a]["bwt"] for a in arms}, "naive"),
            "avg_acc": summarize({a: out[a]["avg_acc"] for a in arms}, "naive"),
            "forgetting_matrix_mean": {a: [[round(sum(r[i][j] for r in out[a]["R"]) / len(seeds), 4) for j in range(3)] for i in range(3)] for a in arms},
            "forgetting_matrix_per_seed": {a: out[a]["R"] for a in arms},
            "setup": {"tasks": "+ -> - -> *, operands 0..15 (256 problems each), R measured on 120 trained prompts per task",
                      "steps_per_stage": steps, "bs": 64, "lr": 3e-3, "ewc_lambdas": list(ewc_lambdas), "fisher_examples": 64,
                      "replay": "buffer 200/task, 25% of each batch",
                      "ewc_pilot_seed100_plus_to_minus": {"5e4": [0.11, 0.47], "5e5": [0.24, 0.08],
                                                          "note": "[acc '+', acc '-'] after stage 2; no lambda keeps '+' while learning '-'"}}}


def exp_curriculum(seeds: Sequence[int]) -> Dict[str, object]:
    train, test = split("+", 99, 400)
    arms = ["random", "curriculum", "anti"]
    acc = {a: [] for a in arms}
    buckets = {a: {"small(<10)": [], "mid(10-49)": [], "large(>=50)": []} for a in arms}
    tb = {"small(<10)": [x for x in test if data_order.difficulty(x[0]) < 10],
          "mid(10-49)": [x for x in test if 10 <= data_order.difficulty(x[0]) < 50],
          "large(>=50)": [x for x in test if data_order.difficulty(x[0]) >= 50]}
    for s in seeds:
        for a in arms:
            m = core.fresh(s)
            data_order.train_order(m, train, a, steps=400, lr=3e-3, seed=s)
            acc[a].append(core.evaluate(m, test)["acc"])
            for k, v in tb.items():
                buckets[a][k].append(core.evaluate(m, v)["acc"])
        print("curriculum seed", s, {a: round(acc[a][-1], 3) for a in arms}, flush=True)
    res = summarize(acc, "random")
    res["by_difficulty"] = {a: {k: stats.mean_std(v) for k, v in d.items()} for a, d in buckets.items()}
    res["bucket_sizes"] = {k: len(v) for k, v in tb.items()}
    res["setup"] = {"task": "+ operands 0..99 from scratch (9801 train / 400 test)", "steps": 400, "bs": 64, "lr": 3e-3,
                    "pacing": "g0=0.2, ramp=60% of steps, 10% replay (vincent.training.curriculum)"}
    return res


def exp_active(seeds: Sequence[int]) -> Dict[str, object]:
    pool, test = split("+", 40, 250)
    arms = ["random", "entropy", "margin"]
    acc = {a: [] for a in arms}
    curves = {a: [] for a in arms}
    for s in seeds:
        for a in arms:
            m = core.fresh(s)
            r = data_order.active_learning(m, pool, a, init=128, per_round=128, rounds=3, steps_per_round=100, lr=3e-3, seed=s,
                                           eval_fn=lambda mm: core.evaluate(mm, test)["acc"])
            acc[a].append(r["curve"][-1])
            curves[a].append(r["curve"])
            mean_diff = sum(data_order.difficulty(p) for p, _ in r["labelled"]) / len(r["labelled"])
            curves[a][-1] = {"curve": r["curve"], "mean_max_operand_of_labels": mean_diff}
        print("active seed", s, {a: round(acc[a][-1], 3) for a in arms}, flush=True)
    res = summarize(acc, "random")
    res["curves"] = curves
    res["setup"] = {"pool": "+ operands 0..40 (1431 unlabelled)", "test": 250, "labels": "128 init + 3 x 128 = 512",
                    "steps": "4 x 100 (equal for every arm)", "lr": 3e-3}
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("sections", nargs="*", default=["pref", "rl", "continual", "curriculum", "active"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--ewc-lambdas", type=float, nargs="+", default=[500.0, 50000.0])
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    res = json.loads(a.out.read_text()) if a.out.exists() else {}
    fns = {"pref": lambda: exp_pref(a.seeds), "rl": lambda: exp_rl(a.seeds), "continual": lambda: exp_continual(a.seeds, a.ewc_lambdas),
           "curriculum": lambda: exp_curriculum(a.seeds), "active": lambda: exp_active(a.seeds)}
    for sec in a.sections:
        t0 = time.process_time()
        r = fns[sec]()
        r["cpu_seconds"] = round(time.process_time() - t0, 1)
        r["seeds"] = list(a.seeds)
        res[sec] = r
        print(sec, "cpu_s", r["cpu_seconds"], flush=True)
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(res, indent=1))
    res["_note"] = ("Tiny 81k-param byte-level LMs on synthetic arithmetic, CPU, one thread. Mechanics evidence only; "
                    "significance = paired t-test over seeds, p < 0.05.")
    a.out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
