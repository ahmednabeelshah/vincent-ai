"""Roadmap R1 on the stand-in testbed: loss based training data selection with the folded step. Pre-registered in PREREG.md (same directory).
Arm "hard": each step draws 4x as many candidate tasks as the batch, scores each with one forward pass (no gradient) and trains on the batch with the
highest loss. The scoring is charged at the measured full size cost of a folded forward (bench run 51253986112), so arms are compared at equal
examples and at equal projected CPU time. Arm "b4" is the batch_curve reference (experiments/cpu_folding_batch/results_local.json).

    python -m experiments.cpu_select.select_curve --seeds 0 --out select_0.json"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

N_TRAIN, BASE_LR, BS, POOL_MULT = 1600, 4e-3, 4, 4
STEP_S, FWD768_S = 2.262, 0.291                       # clean runner, folded fp32, 768 tokens (batch 4)
COST_PER_STEP = 1.0 + POOL_MULT * FWD768_S / STEP_S   # 1.515 batch 4 steps per selected step
RUNS = {"hard_eq_examples": (640, 1280, 2560), "hard_eq_time": (844, 1688)}   # 844 / 1688 trained examples cost what b4 pays for 1280 / 2560
# R1b (PREREG_R1B.md): 2x candidates, cost 1 + 8 x 0.291 / (4 x 2.262) = 1.257 reference steps per selected step
RUNS_P2 = {"hard2_eq_examples": (640, 1280, 2560), "hard2_eq_time": (1016, 2036)}   # 254 / 509 steps x 1.257 <= 320 / 640 b4 steps
PAIRS_P2 = {"hard2_eq_examples": ((640, 640), (1280, 1280), (2560, 2560)), "hard2_eq_time": ((1016, 1280), (2036, 2560))}


def run_one(name: str, seed: int, milestones, pool_mult: int = POOL_MULT) -> dict:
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
    total = milestones[-1] // BS
    tr = G.GapTrainer(model, enc, cm, "control", lr=BASE_LR, bs=BS, seed=seed, extra_pool=d["pool"], enc_letter=enc_letter)
    folder = BridgeFolder(model)
    inner = tr._backward

    def backward(tasks, rots):
        loss = inner(tasks, rots)
        folder.unfold()
        return loss

    tr._backward = backward
    train, points, train_s, scored = d["train"], [], 0.0, 0

    @torch.no_grad()
    def score(tasks):
        model.eval()
        out = []
        for t in tasks:
            x, y, w, lp = enc.batch([t], [0])
            out.append(float(model(x, labels=y)["loss"]))
        model.train()
        return out

    for m in milestones:
        t1 = time.time()
        while tr.step_count < m // BS:
            cand = [train[tr.rng.randrange(len(train))] for _ in range(BS * pool_mult)]
            losses = score(cand)
            scored += len(cand)
            keep = sorted(range(len(cand)), key=lambda i: -losses[i])[:BS]
            tr.step([cand[i] for i in keep], total)
        train_s += time.time() - t1
        folder.close()
        r = GB._measure(model, cm, enc, enc_letter, d["wide"], d["dev_small"], d["ev_v2"], gen=False, steps_done=tr.step_count, bs=BS, n_tf=128,
                        posthoc=False)
        folder = BridgeFolder(model)
        tf = r["tf"]
        points.append({"examples": m, "steps": tr.step_count, "scored": scored, "content_acc": tf["content_acc"], "ce": tf["ce"],
                       "template_acc": tf["acc_by_class"]["template"], "retention_acc": r["retention_acc"],
                       "projected_b4_step_equiv": round(tr.step_count * (1.0 + pool_mult * FWD768_S / STEP_S), 1), "train_s": round(train_s, 1)})
    folder.close()
    return {"arm": name, "seed": seed, "points": points, "seconds": round(time.time() - t0, 1)}


def decide(rows, ref, pairs=None) -> dict:
    """PREREG.md rule (PREREG_R1B.md with pairs=PAIRS_P2). ref: {seed: {examples: content_acc}} of b4."""
    by = {(r["arm"], r["seed"]): {p["examples"]: p["content_acc"] for p in r["points"]} for r in rows}
    out = {}
    pairs = pairs or {"hard_eq_examples": ((640, 640), (1280, 1280), (2560, 2560)), "hard_eq_time": ((844, 1280), (1688, 2560))}
    for arm, pp in pairs.items():
        seeds = sorted(s for (a, s) in by if a == arm and s in ref)
        if not seeds:
            continue
        deltas = {f"{h}v{b}": [by[(arm, s)][h] - ref[s][b] for s in seeds] for h, b in pp}
        mean = {k: round(sum(v) / len(v), 4) for k, v in deltas.items()}
        last = list(deltas)[-1]
        out[arm] = {"seeds": seeds, "mean_delta": mean, "last_seed_deltas": [round(x, 4) for x in deltas[last]],
                    "passes": all(v >= -0.01 for v in mean.values()) and min(deltas[last]) >= -0.03 and mean[last] >= 0.02}
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--runs", nargs="+", default=None)
    ap.add_argument("--pool-mult", type=int, default=POOL_MULT, choices=(2, 4))
    ap.add_argument("--out", default="select.json")
    a = ap.parse_args(argv)
    rows = []
    table = RUNS if a.pool_mult == POOL_MULT else RUNS_P2
    for s in a.seeds:
        for name in a.runs or list(table):
            rows.append(run_one(name, s, table[name], a.pool_mult))
            print(json.dumps(rows[-1]), flush=True)
    Path(a.out).write_text(json.dumps({"protocol": "fold-select-curve-v1", "actual_model": False, "scope": "stand-in testbed only", "rows": rows},
                                      indent=1) + "\n")


if __name__ == "__main__":
    main()
