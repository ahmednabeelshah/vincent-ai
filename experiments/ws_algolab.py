"""ws_algolab experiment: head-to-head comparison of training algorithms at EQUAL compute on verifiable arithmetic.

Parts (every number is mean +- sample std over >= 3 seeds; held-out test prompts are disjoint from train prompts):
  A  preference optimisation  : sft (chosen only) / dpo / ipo / orpo / kto / simpo, same pairs, same steps
  B  RL with verifiable reward: ppo / grpo / rloo / reinforce, same number of sampled completions and updates
  C  continual learning       : naive / ewc / replay over the task sequence '+' -> '-' -> '*'
  D  data order               : random / curriculum / anti-curriculum, and active learning acquisition functions

CPU only, one small model (81k parameters). Usage: python experiments/ws_algolab.py [--seeds 0 1 2] [--quick] [--out ...]
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import random
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch  # noqa: E402

from vincent.training import tasks  # noqa: E402
from vincent.training.algolab import continual, core, data_order, preference, rl, stats  # noqa: E402

torch.set_num_threads(2)


def split(op: str, hi: int, n_test: int):
    """Exhaustive (a op b) pool, shuffled with a fixed rng, first n_test held out: train/test prompts never overlap."""
    items = [(f"{a}{op}{b}=", str(tasks.OPS[op](a, b))) for a in range(hi + 1) for b in range(hi + 1)]
    random.Random(f"split-{op}-{hi}").shuffle(items)
    test, train = items[:n_test], items[n_test:]
    assert not ({p for p, _ in test} & {p for p, _ in train})
    return train, test


def agg(per_seed: dict, baseline: str):
    """per_seed: arm -> [value per seed]. mean/std per arm and a paired comparison of every arm against `baseline`."""
    out = {}
    for arm, xs in per_seed.items():
        out[arm] = {**stats.mean_std(xs), "values": [round(x, 4) for x in xs]}
        if arm != baseline:
            out[arm]["vs_" + baseline] = stats.compare(xs, per_seed[baseline])
    return out


def part_a(seeds, q):
    train, test = split("+", 30, 200)
    res = {m: [] for m in preference.METHODS}
    base_acc, shifts, npairs = [], {m: [] for m in preference.METHODS}, []
    for s in seeds:
        base = core.fresh(s)
        core.sft_on(base, train[: 60 if q else 500], steps=15 if q else 500, bs=32, seed=s)
        base_acc.append(core.evaluate(base, test)["acc"])
        pairs = preference.build_pairs(base, train[500:500 + (60 if q else 261)], n=4, seed=s)
        npairs.append(len(pairs))
        for m in preference.METHODS:
            model = preference.train_preference(m, base, pairs, steps=20 if q else 150, bs=32, seed=s)
            res[m].append(core.evaluate(model, test)["acc"])
            shifts[m].append(preference.logp_shift(model, base, pairs[:100]))
    out = agg(res, "sft")
    out["_base_acc"] = stats.mean_std(base_acc)
    out["_pairs_per_seed"] = npairs
    out["_logp_shift_mean"] = {m: {k: sum(d[k] for d in v) / len(v) for k in v[0]} for m, v in shifts.items()}
    return out


def part_b(seeds, q):
    train, test = split("+", 30, 200)
    res = {m: [] for m in rl.METHODS}
    base_acc, curves = [], {m: [] for m in rl.METHODS}
    for s in seeds:
        base = core.fresh(s)
        core.sft_on(base, train[: 60 if q else 500], steps=15 if q else 500, bs=32, seed=s)
        base_acc.append(core.evaluate(base, test)["acc"])
        for m in rl.METHODS:
            model, log = rl.train_rl(m, base, train[500:], iters=4 if q else 60, P=4 if q else 8, G=8, epochs=2, seed=s)
            res[m].append(core.evaluate(model, test)["acc"])
            curves[m].append([round(x["reward"], 3) for x in log][:: max(1, len(log) // 10)])
    out = agg(res, "reinforce")
    out["_base_acc"] = stats.mean_std(base_acc)
    out["_reward_curve_seed0"] = {m: curves[m][0] for m in rl.METHODS}
    return out


def part_c(seeds, q):
    ops = "+-*"
    data = {o: split(o, 20, 100) for o in ops}
    stages = [data[o][0] for o in ops]
    tests = [data[o][1] for o in ops]
    metrics = {k: {m: [] for m in continual.METHODS} for k in ("bwt", "avg_acc", "max_forgetting")}
    final_R = {m: [] for m in continual.METHODS}
    for s in seeds:
        base = core.fresh(s)
        for m in continual.METHODS:
            r = continual.run_sequence(m, base, stages, tests, steps=15 if q else 400, bs=32, seed=s, ewc_lambda=1000.0, buffer=100)
            for k in metrics:
                metrics[k][m].append(r[k])
            final_R[m].append([[round(x, 3) for x in row] for row in r["R"]])
    return {"bwt": agg(metrics["bwt"], "naive"), "avg_acc": agg(metrics["avg_acc"], "naive"),
            "max_forgetting": agg(metrics["max_forgetting"], "naive"), "R_seed0": {m: final_R[m][0] for m in continual.METHODS}}


def part_d(seeds, q):
    train, test = split("+", 60, 400)
    orders = {o: [] for o in ("random", "curriculum", "anti")}
    for s in seeds:
        for o in orders:
            m = core.fresh(s)
            data_order.train_order(m, train[:600], o, steps=20 if q else 800, bs=32, seed=s)
            orders[o].append(core.evaluate(m, test)["acc"])
    acq = {a: [] for a in data_order.ACQUISITIONS}
    for s in seeds:
        for a in acq:
            m = core.fresh(s)
            r = data_order.active_learning(m, train[:600], a, init=100, per_round=100, rounds=1 if q else 4,
                                           steps_per_round=10 if q else 150, bs=32, seed=s,
                                           eval_fn=lambda mm: core.evaluate(mm, test)["acc"])
            acq[a].append(r["curve"][-1])
    return {"order": agg(orders, "random"), "active_learning_final_acc": agg(acq, "random"),
            "labels_total": 100 + 100 * (1 if q else 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default="docs/results/ws_algolab.json")
    ap.add_argument("--parts", default="ABCD")
    a = ap.parse_args()
    out = {"experiment": "ws_algolab", "git_commit": os.environ.get("VINCENT_COMMIT", "unknown (not run from a git checkout)"),
           "seeds": a.seeds, "quick": a.quick, "model": dict(core.SMALL), "parts": {}}
    for name, fn in (("A_preference", part_a), ("B_rl", part_b), ("C_continual", part_c), ("D_data_order", part_d)):
        if name[0] not in a.parts:
            continue
        t0 = time.time()
        out["parts"][name] = fn(a.seeds, a.quick)
        out["parts"][name]["_seconds"] = round(time.time() - t0, 1)
        print(f"{name} done in {time.time() - t0:.0f}s", flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, separators=(",", ":")))
    print(json.dumps({k: {m: round(v["mean"], 3) for m, v in p.items() if isinstance(v, dict) and "mean" in v}
                      for k, p in out["parts"].items() if k in ("A_preference", "B_rl")}, indent=1))


if __name__ == "__main__":
    main()
