"""Phased training: progressive curriculum over families, retention (replay + Fisher anchor) and
error-driven self-correction. All verification is the internal programmatic checker in tasks.py.

cfg keys (in addition to run_arm keys): phases=[{"families":[...], "steps":N}, ...],
replay (fraction of each batch drawn from earlier phases), anchor (Fisher-weighted L2 strength),
adaptive (bool): re-mine the model's own failures every `mine_every` steps and reweight sampling
toward failing (family, level) cells; failed items themselves are oversampled.
"""
from __future__ import annotations

import random
import time
from collections import defaultdict
from typing import Dict, List, Sequence

import torch

from . import tasks as T
from .arch import build_testbed, trainable_report
from .encoding import Encoder, digit_token_ids
from .run_arm import get_tokenizer, make_sampler
from .train import Trainer, evaluate, greedy_generate, max_new_for, teacher_forced


def mine_failures(model, enc: Encoder, pool: Sequence[T.Task], n: int, rng: random.Random):
    sample = [pool[rng.randrange(len(pool))] for _ in range(n)]
    texts = greedy_generate(model, enc, sample, max_new_for(enc, sample))
    failed = [t for t, x in zip(sample, texts) if not T.verify(t, x, enc.resp_mode)]
    cell_total, cell_fail = defaultdict(int), defaultdict(int)
    for t in sample:
        cell_total[(t.family, t.level)] += 1
    for t in failed:
        cell_fail[(t.family, t.level)] += 1
    rate = {c: (cell_fail[c] + 0.5) / (cell_total[c] + 1.0) for c in cell_total}
    return failed, rate


def run_phased(cfg: dict) -> dict:
    torch.set_num_threads(1)
    tok = get_tokenizer()
    enc = Encoder(tok, cfg.get("enc", "digit"), cfg.get("resp", "direct"), max_len=cfg.get("max_len", 112))
    model = build_testbed(tok, digit_token_ids(tok), seed=cfg["seed"], place_value=cfg.get("pv", False), loops=cfg.get("loops", 1),
                          max_seq_len=cfg.get("max_seq_len", 128))
    phases = cfg["phases"]
    seed = cfg["seed"]
    all_fams = sorted({f for p in phases for f in p["families"]})
    tests = {i: T.generate(300, split="test", families=p["families"], seed=seed + 300, strict=False) for i, p in enumerate(phases)}
    trains = {i: T.generate(cfg.get("n_train", 5000), split="train", families=p["families"], seed=seed + 100, strict=False)
              for i, p in enumerate(phases)}
    trainer = Trainer(model, enc, lr=cfg.get("lr", 2e-3), bs=cfg["bs"], seed=seed, anchor_lambda=cfg.get("anchor", 0.0))
    rng = random.Random(seed + 7)
    out = {"cfg": cfg, "params": trainable_report(model), "phase_results": []}
    t0 = time.time()
    for i, p in enumerate(phases):
        train = trains[i]
        old_pool = [t for j in range(i) for t in trains[j]]
        replay = cfg.get("replay", 0.0) if i > 0 else 0.0
        steps = p["steps"]
        base_sampler = make_sampler(train, dict(cfg, curriculum=p.get("curriculum", cfg.get("curriculum", "mixed"))), steps)
        state = {"rate": None, "failed": []}

        def sampler(step, r, base_sampler=base_sampler, train=train, old_pool=old_pool, replay=replay, state=state):
            batch = []
            for _ in range(cfg["bs"]):
                u = r.random()
                if old_pool and u < replay:
                    batch.append(old_pool[r.randrange(len(old_pool))])
                elif cfg.get("adaptive") and state["rate"] is not None and u < replay + cfg.get("fail_frac", 0.35) and state["failed"]:
                    batch.append(state["failed"][r.randrange(len(state["failed"]))])
                elif cfg.get("adaptive") and cfg.get("cell_weight", True) and state["rate"] is not None:
                    # rejection-sample a training item with probability proportional to its cell's failure rate
                    for _try in range(30):
                        t = train[r.randrange(len(train))]
                        if r.random() < state["rate"].get((t.family, t.level), 0.5):
                            break
                    batch.append(t)
                else:
                    batch.extend(base_sampler(step, r)[:1])
            return batch

        def mine(step, train=train, state=state):
            if cfg.get("adaptive") and step % cfg.get("mine_every", 250) == 0 and step > 0:
                state["failed"], state["rate"] = mine_failures(model, enc, train, 500, rng)

        if i > 0 and cfg.get("anchor", 0.0) > 0:
            trainer.set_anchor([t for j in range(i) for t in trains[j]])
        trainer.step_count = 0
        trainer.run(steps, sampler, total_steps=steps, log_every=100, on_step=mine)
        res = {"phase": i, "families": p["families"], "steps": steps, "elapsed": time.time() - t0, "tests": {}}
        for j in range(i + 1):
            res["tests"][str(j)] = evaluate(model, enc, tests[j])
            res["tests"][str(j)].update(teacher_forced(model, enc, tests[j][:150]))
        out["phase_results"].append(res)
    out["total_seconds"] = time.time() - t0
    return out
