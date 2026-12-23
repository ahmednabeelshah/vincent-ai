"""Does folding, and folding with bf16 products, keep held-out quality on the stand-in testbed? Pre-registered in PREREG.md (same directory).
Arms: dense fp32 (reference), fold fp32, fold bf16. Same data, seeds, initial weights, optimizer and step count (native160 protocol).

    python -m experiments.cpu_folding.quality --seeds 0 1 2 --out quality.json"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import torch

ARMS = ("dense_fp32", "fold_fp32", "fold_bf16")
MARGIN_MEAN, MARGIN_SEED = 0.01, 0.02
METRICS = ("content_acc", "template_acc", "ce")


def run_one(arm: str, seed: int, steps=None) -> dict:
    from vincent.learning_control import control as C, gap as G, gapb as GB
    from vincent.learning_core.arch import build_testbed
    from vincent.learning_core.encoding import digit_token_ids
    from vincent.learning_core.run_arm import get_tokenizer
    from vincent.neural_fusion.bridge_fold import BridgeFolder
    torch.set_num_threads(1)
    P = dict(G.PROTOCOLS["native160"])
    total = steps or P["steps"]
    t0 = time.time()
    tok = get_tokenizer()
    d = G.build_data(seed, P["n_train"])
    enc = C.ControlEncoder(tok, "digit", "trace", max_len=250)
    enc_letter = C.ControlEncoder(tok, "digit", "letter", max_len=250)
    cm = G.ClassMap(enc)
    model = GB.BankLM(build_testbed(tok, digit_token_ids(tok), seed=seed, max_seq_len=256).base, "normal")
    tr = G.GapTrainer(model, enc, cm, "control", lr=P["lr"], bs=P["bs"], seed=seed, extra_pool=d["pool"], enc_letter=enc_letter)
    folder = None
    if arm != "dense_fp32":
        folder = BridgeFolder(model, compute_dtype=torch.bfloat16 if arm == "fold_bf16" else None)
        inner = tr._backward

        def backward(tasks, rots):
            loss = inner(tasks, rots)
            folder.unfold()
            return loss

        tr._backward = backward
    train = d["train"]
    while tr.step_count < total:
        tr.step([train[tr.rng.randrange(len(train))] for _ in range(P["bs"])], total)
    if folder is not None:
        folder.close()                                # every arm is evaluated on the same dense fp32 forward
    final = GB._measure(model, cm, enc, enc_letter, d["wide"], d["dev_small"], d["ev_v2"], gen=False, steps_done=total, bs=P["bs"], n_tf=128,
                        posthoc=False)
    tf = final["tf"]
    return {"arm": arm, "seed": seed, "steps": total, "content_acc": tf["content_acc"], "ce": tf["ce"], "template_acc": tf["acc_by_class"]["template"],
            "seconds": round(time.time() - t0, 1)}


def decide(rows) -> dict:
    by = {(r["arm"], r["seed"]): r for r in rows}
    seeds = sorted({r["seed"] for r in rows})
    out = {}
    for arm in ARMS[1:]:
        delta = [by[(arm, s)]["content_acc"] - by[("dense_fp32", s)]["content_acc"] for s in seeds]
        out[arm] = {"content_acc_delta": [round(x, 4) for x in delta], "mean": round(statistics.mean(delta), 4),
                    "non_inferior": statistics.mean(delta) >= -MARGIN_MEAN and min(delta) >= -MARGIN_SEED}
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--out", default="quality.json")
    a = ap.parse_args(argv)
    rows = []
    for s in a.seeds:
        for arm in ARMS:
            rows.append(run_one(arm, s, a.steps))
            print(json.dumps(rows[-1]), flush=True)
    report = {"protocol": "fold-quality-native160-v1", "actual_model": False, "scope": "stand-in testbed only", "rows": rows, "verdicts": decide(rows)}
    Path(a.out).write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report["verdicts"]))


if __name__ == "__main__":
    main()
