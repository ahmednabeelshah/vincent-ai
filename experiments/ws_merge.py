"""ws_merge experiment: merge three arithmetic specialists (+, -, *) fine-tuned from one shared base.

Protocol per seed: pretrain a base on a mix of all three ops (TRAIN split), fine-tune one full-FT specialist per op
(TRAIN split, op-specific), then merge with every method and score on the held-out TEST split. All hyper-parameters
that need data (search coefficients, Fisher/Gram sample) use TRAIN or DEV only. Splits are disjoint by operand pair.

Methods: base, specialists (upper bound per task), uniform task arithmetic (the paired-test baseline), TIES, DARE,
SLERP chain, Fisher merge, RegMean, dev-searched coefficients. Reported: mean test accuracy over the 3 ops (teacher-forced,
identical to greedy exact match) and the same re-measured with real generation for the final table.

Usage: python experiments/ws_merge.py [--seeds 0 1 2] [--quick] [--out docs/results/ws_merge.json]
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch  # noqa: E402

from vincent.training import merge  # noqa: E402
from vincent.training.algolab import stats  # noqa: E402
from vincent.training.merge_lab import data as D  # noqa: E402
from vincent.training.merge_lab import methods as M  # noqa: E402
from vincent.training.merge_lab import training as T  # noqa: E402
from vincent.training.tinylm import TinyConfig, TinyLM  # noqa: E402

torch.set_num_threads(2)
OPS = D.OPS


def run_seed(seed: int, q: bool):
    cfg = TinyConfig(d=48 if q else 64, layers=2, heads=4, ff=96 if q else 128, max_len=24)
    sp = {o: D.op_splits(o) for o in OPS}
    mix = [e for o in OPS for e in D.subset(sp[o].train, 150 if q else 600, seed)]
    base = TinyLM(cfg, seed=seed)
    T.train(base, mix, steps=30 if q else 1500, lr=3e-3, bs=64, seed=seed)
    specs = {o: T.finetune(base, D.subset(sp[o].train, 150 if q else 600, seed + 1), steps=30 if q else 400, lr=1e-3, seed=seed + 7)
             for o in OPS}
    b = T.state(base)
    sds = [T.state(specs[o]) for o in OPS]
    test = {o: sp[o].test for o in OPS}
    dev = {o: sp[o].dev for o in OPS}

    def mean_acc(sd, sets=test, gen=False):
        return sum(D.eval_tasks(T.model_from(sd, cfg), sets, generate=gen).values()) / len(sets)

    fis = [M.fisher_diag(specs[o], D.subset(sp[o].train, 64, seed), n=32 if q else 64) for o in OPS]
    grams = [M.collect_grams(specs[o], D.subset(sp[o].train, 64, seed), bs=32) for o in OPS]
    cands = {"base": b, "task_arithmetic_uniform": merge.task_arithmetic(b, sds, 1.0 / len(sds)),
             "task_arithmetic_lam1": merge.task_arithmetic(b, sds, 1.0), "ties": merge.ties(b, sds, density=0.5, lam=1.0),
             "dare": merge.dare(b, sds, drop=0.3, lam=1.0, seed=seed), "slerp_chain": merge.slerp(merge.slerp(sds[0], sds[1], 0.5), sds[2], 1 / 3),
             "fisher": M.fisher_merge(sds, fis), "regmean": M.regmean(sds, grams, alpha=0.9)}
    coefs, dev_score, hist = M.coefficient_search(b, sds, lambda sd: mean_acc(sd, dev), budget=6 if q else 24, seed=seed)
    cands["searched_coefficients"] = M.weighted_task_arithmetic(b, sds, coefs)
    res = {k: {"test_tf": mean_acc(sd), "test_gen": mean_acc(sd, gen=True), "per_task": D.eval_tasks(T.model_from(sd, cfg), test)}
           for k, sd in cands.items()}
    res["specialists_on_own_task"] = {"test_tf": sum(D.eval_tasks(specs[o], {o: test[o]})[o] for o in OPS) / 3,
                                      "test_gen": sum(D.eval_tasks(specs[o], {o: test[o]}, generate=True)[o] for o in OPS) / 3}
    res["_search"] = {"coefs": [round(c, 3) for c in coefs], "dev_score": dev_score, "evals": len(hist)}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default="docs/results/ws_merge.json")
    a = ap.parse_args()
    t0 = time.time()
    per = {s: run_seed(s, a.quick) for s in a.seeds}
    methods = [k for k in per[a.seeds[0]] if not k.startswith("_")]
    out = {"experiment": "ws_merge", "git_commit": os.environ.get("VINCENT_COMMIT", "unknown (not run from a git checkout)"),
           "seeds": a.seeds, "quick": a.quick, "seconds": round(time.time() - t0, 1), "summary": {}, "per_seed_search": {s: per[s]["_search"] for s in per}}
    base_vals = [per[s]["task_arithmetic_uniform"]["test_tf"] for s in a.seeds]
    for m in methods:
        vals = [per[s][m]["test_tf"] for s in a.seeds]
        gens = [per[s][m]["test_gen"] for s in a.seeds]
        out["summary"][m] = {"test_tf": {**stats.mean_std(vals), "values": [round(v, 4) for v in vals]},
                             "test_gen": {**stats.mean_std(gens), "values": [round(v, 4) for v in gens]}}
        if m != "task_arithmetic_uniform":
            out["summary"][m]["vs_task_arithmetic_uniform"] = stats.compare(vals, base_vals)
    out["tf_equals_gen_everywhere"] = all(abs(per[s][m]["test_tf"] - per[s][m]["test_gen"]) < 1e-9 for s in a.seeds for m in methods)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, separators=(",", ":")))
    for m in methods:
        print(f"{m:26s} test {out['summary'][m]['test_tf']['mean']:.3f} +- {out['summary'][m]['test_tf']['std']:.3f}")


if __name__ == "__main__":
    main()
