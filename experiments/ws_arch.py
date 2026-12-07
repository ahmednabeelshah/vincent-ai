"""ws_arch experiment: architecture prototypes at roughly equal training budget on verifiable 2-digit addition.

Every preset in vincent.research.arch.models.PRESETS is trained with the repo's SFT loss (same data order, same
steps, same optimiser) for >= 3 seeds and scored by greedy exact match on held-out prompts (disjoint from train).
Reported: params, test accuracy mean +- sample std, paired comparison against the dense baseline, final train CE,
wall seconds, and the adaptive-compute statistics (loops, routed fraction, expert load).

This is a CPU-scale sanity comparison (<= 0.5M parameters, a few hundred steps). It cannot support claims about
frontier-scale behaviour; see docs/research/ws_arch.md.

Usage: python experiments/ws_arch.py [--seeds 0 1 2] [--steps 400] [--quick] [--out docs/results/ws_arch.json]
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch  # noqa: E402

from vincent.research.arch import models as M  # noqa: E402
from vincent.training import tasks  # noqa: E402
from vincent.training.algolab import core, stats  # noqa: E402

torch.set_num_threads(2)


def split(op: str, hi: int, n_test: int):
    items = [(f"{a}{op}{b}=", str(tasks.OPS[op](a, b))) for a in range(hi + 1) for b in range(hi + 1)]
    random.Random(f"split-{op}-{hi}").shuffle(items)
    test, train = items[:n_test], items[n_test:]
    assert not ({p for p, _ in test} & {p for p, _ in train})
    return train, test


def run(name: str, seed: int, steps: int, train, test):
    m = M.build(name, seed)
    t0 = time.time()
    log = core.sft_on(m, train, steps=steps, lr=3e-3, bs=32, seed=seed)
    secs = time.time() - t0
    m.eval()
    with torch.no_grad():
        acc = core.evaluate(m, test)["acc"]
    return {"acc": acc, "params": M.n_params(m), "final_ce": sum(x["ce"] for x in log[-20:]) / 20, "seconds": secs,
            "stats": m.stats() if hasattr(m, "stats") else {}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--presets", nargs="+", default=list(M.PRESETS))
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default="docs/results/ws_arch.json")
    a = ap.parse_args()
    steps = 15 if a.quick else a.steps
    train, test = split("+", 30, 100 if a.quick else 200)
    res = {n: [] for n in a.presets}
    for s in a.seeds:
        for n in a.presets:
            r = run(n, s, steps, train, test)
            res[n].append(r)
            print(f"seed {s} {n:15s} acc {r['acc']:.3f} ce {r['final_ce']:.3f} params {r['params']} {r['seconds']:.0f}s", flush=True)
    base = [r["acc"] for r in res["dense"]] if "dense" in res else None
    out = {"experiment": "ws_arch", "git_commit": os.environ.get("VINCENT_COMMIT", "unknown (not run from a git checkout)"),
           "seeds": a.seeds, "steps": steps, "quick": a.quick, "task": "a+b= (a,b<=30), greedy exact match, disjoint test prompts",
           "n_train": len(train), "n_test": len(test), "summary": {}}
    for n in a.presets:
        accs = [r["acc"] for r in res[n]]
        row = {"acc": {**stats.mean_std(accs), "values": [round(x, 4) for x in accs]},
               "final_ce": stats.mean_std([r["final_ce"] for r in res[n]]),
               "params": res[n][0]["params"], "seconds_mean": sum(r["seconds"] for r in res[n]) / len(res[n]),
               "stats_seed0": res[n][0]["stats"]}
        if base is not None and n != "dense":
            row["vs_dense"] = stats.compare(accs, base)
        out["summary"][n] = row
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, separators=(",", ":")))


if __name__ == "__main__":
    main()
