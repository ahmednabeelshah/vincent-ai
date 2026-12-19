"""Stage-2 matched experiment: safer alternatives to failure mining, from one shared base per seed.

Commands (one CPU thread each):
  base <seed> <ckpt_dir>             train the shared base (learning-core incumbent config), save weights
  mine <seed> <ckpt_dir>             baseline evaluation, process-faithfulness, pool mining
  arm  <seed> <arm> <ckpt_dir> <out> continue training 600 steps from the shared base, evaluate

All arms use identical steps, batch size, learning rate and the same fresh pool, so compute is matched.
"""
from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path

import torch

from vincent.learning_core import tasks as T
from vincent.learning_core.arch import build_testbed
from vincent.learning_core.encoding import Encoder, digit_token_ids
from vincent.learning_core.run_arm import get_tokenizer, make_sampler
from vincent.learning_core.train import Trainer, evaluate, greedy_generate, max_new_for, teacher_forced
from .selfplay import mine_pool, pass_at_k, process_verified

BASE_CFG = {"enc": "digit", "resp": "scratch2", "max_len": 140, "max_seq_len": 160, "bs": 32, "lr": 2e-3,
            "steps": 3000, "n_train": 6000, "curriculum": "mixed"}
STAGE_STEPS, STAGE_LR, FRAC, POOL_N, K_SAMPLES, TEMP, CELL_POOL = 600, 1e-3, 0.5, 1600, 2, 0.8, 2500
DEV_N, TEST_N = 400, 600  # sizes are module level so stage2_smoke can shrink them for plumbing checks


def _setup(seed):
    torch.set_num_threads(1)
    tok = get_tokenizer()
    enc = Encoder(tok, BASE_CFG["enc"], BASE_CFG["resp"], max_len=BASE_CFG["max_len"])
    model = build_testbed(tok, digit_token_ids(tok), seed=seed, max_seq_len=BASE_CFG["max_seq_len"])
    return tok, enc, model


def _sets(seed):
    test = T.generate(TEST_N, split="test", seed=seed + 300, strict=False)
    dev = T.generate(DEV_N, split="dev", seed=seed + 200, strict=False)
    return dev, test


def cmd_base(seed, d):
    tok, enc, model = _setup(seed)
    train = T.generate(BASE_CFG["n_train"], split="train", seed=seed + 100, strict=False)
    tr = Trainer(model, enc, lr=BASE_CFG["lr"], bs=BASE_CFG["bs"], seed=seed)
    t0 = time.time()
    tr.run(BASE_CFG["steps"], make_sampler(train, BASE_CFG, BASE_CFG["steps"]), log_every=500)
    torch.save(model.state_dict(), Path(d) / f"base_s{seed}.pt")
    print("base done", seed, round(time.time() - t0))


def cmd_mine(seed, d):
    tok, enc, model = _setup(seed)
    model.load_state_dict(torch.load(Path(d) / f"base_s{seed}.pt"))
    dev, test = _sets(seed)
    t0 = time.time()
    gt = greedy_generate(model, enc, test, max_new_for(enc, test))
    base_eval = pass_at_k(model, enc, test, 4, temperature=TEMP, seed=seed * 50, greedy_texts=gt)
    base_eval["test_em_final_only"] = sum(T.verify(t, x, enc.resp_mode) for t, x in zip(test, gt)) / len(test)
    pool = T.generate(POOL_N, split="train", seed=seed + 500, strict=False)
    pg = greedy_generate(model, enc, pool, max_new_for(enc, pool))
    sets = mine_pool(model, enc, pool, pg, K_SAMPLES, temperature=TEMP, seed=seed * 70)
    cells = {}
    for i, t in enumerate(pool):
        c = cells.setdefault(f"{t.family}|{t.level}", {"n": 0, "fail": 0, "front": 0})
        c["n"] += 1
    for i in sets["failed"]:
        cells[f"{pool[i].family}|{pool[i].level}"]["fail"] += 1
    for i in sets["frontier"]:
        cells[f"{pool[i].family}|{pool[i].level}"]["front"] += 1
    out = {"seed": seed, "base_eval": base_eval, "sizes": {k: len(v) for k, v in sets.items()}, "cells": cells,
           "mine_seconds": time.time() - t0}
    (Path(d) / f"mined_s{seed}.json").write_text(json.dumps(out))
    print("mined", seed, base_eval, out["sizes"], round(out["mine_seconds"]))


def cmd_arm(seed, arm, d, outp):
    tok, enc, model = _setup(seed)
    model.load_state_dict(torch.load(Path(d) / f"base_s{seed}.pt"))
    dev, test = _sets(seed)
    mined = json.loads((Path(d) / f"mined_s{seed}.json").read_text())
    # Fresh task pools per (family, level) cell; the focus arms reweight cells, items are never replayed from a failure list.
    cell_pools = {}
    for f in T.FAMILIES:
        for lv in (1, 2, 3, 4):
            cell_pools[(f, lv)] = T.generate(CELL_POOL, split="train", families=[f], levels=[lv], seed=seed * 31 + lv, strict=False)
    keys = [k for k in cell_pools if cell_pools[k]]
    allpool = [t for k in keys for t in cell_pools[k]]
    if arm == "control":
        w = None
    else:
        w = []
        for k in keys:
            c = mined["cells"].get(f"{k[0]}|{k[1]}", {"n": 1, "fail": 0, "front": 0})
            if arm == "fail_cell_fresh":
                w.append((c["fail"] + 0.5) / (c["n"] + 1.0))
            else:  # frontier: learnability proxy, share of items whose sampled pass rate is strictly between 0 and 1
                w.append((c["front"] + 0.5) / (c["n"] + 1.0))
    uses = {k: 0 for k in keys}

    def sampler(step, r):
        out = []
        for _ in range(BASE_CFG["bs"]):
            if w is not None and r.random() < FRAC:
                k = r.choices(keys, weights=w)[0]
                out.append(cell_pools[k][r.randrange(len(cell_pools[k]))])
                uses[k] += 1
            else:
                out.append(allpool[r.randrange(len(allpool))])
        return out

    tr = Trainer(model, enc, lr=STAGE_LR, bs=BASE_CFG["bs"], seed=seed + 9)
    t0 = time.time()
    tr.run(STAGE_STEPS, sampler, log_every=200)
    train_s = time.time() - t0
    gt = greedy_generate(model, enc, test, max_new_for(enc, test))
    res = pass_at_k(model, enc, test, 4, temperature=TEMP, seed=seed * 50, greedy_texts=gt)
    res.update({"seed": seed, "arm": arm, "test": evaluate(model, enc, test), "dev": evaluate(model, enc, dev),
                "max_cell_repeat": max((uses[k] / len(cell_pools[k]) for k in keys), default=0.0), "train_seconds": train_s,
                "cell_weights": None if w is None else {f"{k[0]}|{k[1]}": round(x, 3) for k, x in zip(keys, w)},
                "tf": teacher_forced(model, enc, test[:200])})
    Path(outp).write_text(json.dumps(res))
    print("arm", seed, arm, round(res["test"]["em"], 3), round(res["verified_pass_at_4"], 3))


def cmd_backtrack(seed, d, outp):
    from .selfplay import backtrack_pass
    tok, enc, model = _setup(seed)
    model.load_state_dict(torch.load(Path(d) / f"base_s{seed}.pt"))
    dev, test = _sets(seed)
    gt = greedy_generate(model, enc, test, max_new_for(enc, test))
    res = backtrack_pass(model, enc, test, gt, 3, temperature=TEMP, seed=seed * 90, mode=enc.resp_mode)
    res["seed"] = seed
    Path(outp).write_text(json.dumps(res))
    print("backtrack", seed, res)


if __name__ == "__main__":
    c = sys.argv[1]
    if c == "base":
        cmd_base(int(sys.argv[2]), sys.argv[3])
    elif c == "mine":
        cmd_mine(int(sys.argv[2]), sys.argv[3])
    elif c == "backtrack":
        cmd_backtrack(int(sys.argv[2]), sys.argv[3], sys.argv[4])
    elif c == "arm":
        cmd_arm(int(sys.argv[2]), sys.argv[3], sys.argv[4], sys.argv[5])
