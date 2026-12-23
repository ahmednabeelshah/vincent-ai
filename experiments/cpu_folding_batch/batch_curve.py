"""Roadmap F3 on the stand-in testbed: does a larger folded batch keep sample efficiency? Pre-registered in BATCH_PREREG.md (same directory).
Every arm trains with the exact folded step from the same initial weights and data and is measured on the same held out sets at the same numbers of
examples seen. Batch 4 is the chain's batch; larger batches cost less CPU time per example on the full size model (bench.py), so if they learn as
much per example they shorten the time to a quality target.

    python -m experiments.cpu_folding_batch.batch_curve --seeds 0 --out batch_0.json"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

ARMS = (("b4", 4, 1.0), ("b16", 16, 1.0), ("b16_lr2", 16, 2.0), ("b16_lr4", 16, 4.0))
MILESTONES = (640, 1280, 2560)          # examples seen; 2560 = 640 steps of batch 4 or 160 steps of batch 16
N_TRAIN, BASE_LR = 1600, 4e-3


def run_one(name: str, bs: int, lr_mult: float, seed: int, milestones=MILESTONES) -> dict:
    from vincent.learning_control import control as C, gap as G, gapb as GB
    from vincent.learning_core.arch import build_testbed
    from vincent.learning_core.encoding import digit_token_ids
    from vincent.learning_core.run_arm import get_tokenizer
    from vincent.neural_fusion.bridge_fold import BridgeFolder
    torch.set_num_threads(1)
    t0 = time.time()
    tok = get_tokenizer()
    d = G.build_data(seed, N_TRAIN)
    enc = C.ControlEncoder(tok, "digit", "trace", max_len=250)
    enc_letter = C.ControlEncoder(tok, "digit", "letter", max_len=250)
    cm = G.ClassMap(enc)
    model = GB.BankLM(build_testbed(tok, digit_token_ids(tok), seed=seed, max_seq_len=256).base, "normal")
    total = milestones[-1] // bs
    tr = G.GapTrainer(model, enc, cm, "control", lr=BASE_LR * lr_mult, bs=bs, seed=seed, extra_pool=d["pool"], enc_letter=enc_letter)
    folder = BridgeFolder(model)
    inner = tr._backward

    def backward(tasks, rots):
        loss = inner(tasks, rots)
        folder.unfold()
        return loss

    tr._backward = backward
    train, points, train_s = d["train"], [], 0.0
    for m in milestones:
        t1 = time.time()
        while tr.step_count < m // bs:
            tr.step([train[tr.rng.randrange(len(train))] for _ in range(bs)], total)
        train_s += time.time() - t1
        folder.close()                                    # measured on the plain dense forward, folds rebuilt on the next step
        r = GB._measure(model, cm, enc, enc_letter, d["wide"], d["dev_small"], d["ev_v2"], gen=False, steps_done=tr.step_count, bs=bs, n_tf=128,
                        posthoc=False)
        folder = BridgeFolder(model)
        tf = r["tf"]
        points.append({"examples": m, "steps": tr.step_count, "content_acc": tf["content_acc"], "ce": tf["ce"],
                       "template_acc": tf["acc_by_class"]["template"], "retention_acc": r["retention_acc"], "ret_ce": r["retention"].get("ce"),
                       "train_s": round(train_s, 1)})
    folder.close()
    return {"arm": name, "bs": bs, "lr": BASE_LR * lr_mult, "seed": seed, "points": points, "seconds": round(time.time() - t0, 1)}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--arms", nargs="+", default=[a[0] for a in ARMS])
    ap.add_argument("--milestones", type=int, nargs="+", default=list(MILESTONES))
    ap.add_argument("--out", default="batch.json")
    a = ap.parse_args(argv)
    rows = []
    for s in a.seeds:
        for name, bs, mult in ARMS:
            if name in a.arms:
                rows.append(run_one(name, bs, mult, s, tuple(a.milestones)))
                print(json.dumps(rows[-1]), flush=True)
    Path(a.out).write_text(json.dumps({"protocol": "fold-batch-curve-v1", "actual_model": False, "scope": "stand-in testbed only", "rows": rows},
                                      indent=1) + "\n")




def decide(rows, margin_mean: float = 0.01, margin_seed: float = 0.02, ret_slack: float = 0.05) -> dict:
    """Pre-registered rule (BATCH_PREREG.md): an arm keeps sample efficiency iff at every milestone the mean paired content_acc difference against b4
    is at least -margin_mean, no seed is below -margin_seed at the last milestone, and mean retention_acc is at most ret_slack below b4."""
    by = {(r["arm"], r["seed"]): {p["examples"]: p for p in r["points"]} for r in rows}
    seeds = sorted({r["seed"] for r in rows if r["arm"] == "b4"})
    out = {}
    for arm in sorted({r["arm"] for r in rows} - {"b4"}):
        if not all((arm, s) in by for s in seeds):
            continue
        ms = sorted(by[("b4", seeds[0])])
        delta = {m: [by[(arm, s)][m]["content_acc"] - by[("b4", s)][m]["content_acc"] for s in seeds] for m in ms}
        ret = [by[(arm, s)][ms[-1]]["retention_acc"] - by[("b4", s)][ms[-1]]["retention_acc"] for s in seeds]
        mean = {m: round(sum(v) / len(v), 4) for m, v in delta.items()}
        keeps = all(v >= -margin_mean for v in mean.values()) and min(delta[ms[-1]]) >= -margin_seed and sum(ret) / len(ret) >= -ret_slack
        out[arm] = {"mean_content_delta": mean, "last_seed_deltas": [round(x, 4) for x in delta[ms[-1]]],
                    "mean_retention_delta": round(sum(ret) / len(ret), 4), "keeps_sample_efficiency": keeps}
    return out


if __name__ == "__main__":
    main()
