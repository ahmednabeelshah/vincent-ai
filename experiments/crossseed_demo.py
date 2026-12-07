"""Cross-seed runner demo on TINY-MODEL MECHANICS (CPU, TinyLM d=48, synthetic arithmetic). Not evidence about LLMs.

H_lr      pretraining with lr 3e-3 beats 1e-3 (200 steps) on gate macro accuracy over the four easy skills.
H_replay  while fine-tuning on add_2d_carry (100 steps), 50% replay of easy-skill data retains more easy-skill accuracy
          than no replay. Base model per seed: 300-step pretrain (shared by both arms of that seed).
Pre-registered: metric `easy_macro` (gate split), direction greater, min_effect 0.02, alpha 0.05, 5 discovery seeds,
5 disjoint reproduction seeds, seed-level Welch + Holm.

Usage: python experiments/crossseed_demo.py [--out docs/results/crossseed.json]
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch  # noqa: E402

from vincent.improve import crossseed as X  # noqa: E402
from vincent.improve import engine as E  # noqa: E402
from vincent.improve import skills as S  # noqa: E402
from vincent.training import algos  # noqa: E402
from vincent.training.tinylm import TinyConfig, TinyLM, collate  # noqa: E402
from vincent.training.trainer import Trainer, TrainerConfig  # noqa: E402

torch.set_num_threads(1)
D = 48


def train(model, data_fn, steps, lr, seed, tag):
    def batch_fn(step):
        r = random.Random(f"{tag}|{seed}|{step}")
        return collate(data_fn(r))
    Trainer(model, lambda m, b: algos.sft_loss(m, *b), batch_fn,
            TrainerConfig(steps=steps, lr=lr, warmup=20, log_every=max(1, steps), seed=seed)).train(resume="none")
    return model


def pretrain(seed, steps, lr):
    torch.manual_seed(seed)
    m = TinyLM(TinyConfig(d=D, layers=3, heads=4, ff=2 * D, max_len=32), seed=seed)
    data = S.make_mix(S.EASY_SKILLS, 3000, f"pre{seed}", "train")
    return train(m, lambda r: [r.choice(data) for _ in range(64)], steps, lr, seed, "pre")


def easy_macro(model, seed):
    sc = E.score_items(model, {s: S.make(s, 40, f"gate{seed}", "gate") for s in S.EASY_SKILLS})[0]
    return E.macro(sc)


def trial_lr(cfg, seed):
    return {"easy_macro": easy_macro(pretrain(seed, 200, cfg["lr"]), seed)}


_BASE = {}


def trial_replay(cfg, seed):
    if seed not in _BASE:
        _BASE[seed] = pretrain(seed, 300, 3e-3)
    m = copy.deepcopy(_BASE[seed])
    new = S.make("add_2d_carry", 1500, f"ft{seed}", "train")
    old = S.make_mix(S.EASY_SKILLS, 1500, f"rep{seed}", "train")
    k = int(64 * cfg["replay_frac"])
    train(m, lambda r: [r.choice(new) for _ in range(64 - k)] + [r.choice(old) for _ in range(k)], 100, 3e-3, seed, "ft")
    carry = E.acc_table(E.score_items(m, {"c": S.make("add_2d_carry", 40, f"gate{seed}", "gate")})[0])["c"]
    return {"easy_macro": easy_macro(m, seed), "target_acc": carry}


def clean(o):
    if isinstance(o, float):
        return None if not math.isfinite(o) else round(o, 5)
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, list):
        return [clean(v) for v in o]
    return o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="docs/results/crossseed.json")
    a = ap.parse_args()
    common = dict(metric="easy_macro", min_effect=0.02, seeds=(0, 1, 2, 3, 4), repro_seeds=(100, 101, 102, 103, 104))
    h_lr = X.Hypothesis("H_lr", "pretrain lr 3e-3 > 1e-3 at 200 steps", baseline={"_h": "H_lr", "lr": 1e-3}, treatment={"_h": "H_lr", "lr": 3e-3}, **common)
    h_rp = X.Hypothesis("H_replay", "50% replay retains more easy-skill accuracy than none during carry fine-tune",
                        baseline={"_h": "H_replay", "replay_frac": 0.0},
                        treatment={"_h": "H_replay", "replay_frac": 0.5}, secondary=("target_acc",), **common)
    fns = {"H_lr": trial_lr, "H_replay": trial_replay}
    ex = X.BoundedExecutor(max_trials=80, wall_budget_s=420, trial_timeout_s=60)
    t0 = time.time()
    out = X.run_family([h_lr, h_rp], lambda cfg, seed: fns[cfg.pop("_h")](cfg, seed), ex)
    out.update(experiment="crossseed_demo", label="TINY-MODEL MECHANICS ONLY (TinyLM d=48, synthetic arithmetic, CPU)",
               wall_seconds=round(time.time() - t0, 1), torch_threads=1)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(clean(out), indent=2) + "\n")
    for n, r in out["results"].items():
        print(n, r["status"], r.get("final"), "delta", r.get("delta"), "p_holm", r.get("p_holm"),
              "repro", (r.get("reproduction") or {}).get("delta"), (r.get("reproduction") or {}).get("p"))


if __name__ == "__main__":
    main()
