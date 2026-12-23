"""Roadmap R2 on the stand-in testbed: loss based data selection that reuses the per example losses the training forward pass already computes.
Pre-registered in PREREG_R2.md (same directory). No extra forward pass: each training batch's logits are kept, one per row cross entropy is computed
from them (no gradient), and the next batches are drawn with probability proportional to each task's last seen loss (tasks not yet seen get the
running maximum). The selection overhead is timed separately so equal examples can be checked to be equal CPU time.

    python -m experiments.cpu_select.reuse_curve --seeds 0 --out reuse_0.json"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

N_TRAIN, BASE_LR, BS, ALPHA = 1600, 4e-3, 4, 1.0
MILESTONES = (640, 1280, 2560)
WORST_OVERHEAD = 0.07                                 # per row loss at a 151,936 token vocabulary: 0.158 s against the 2.262 s folded step
RUNS = {"reuse_eq_examples": MILESTONES, "reuse_eq_time": (596, 1192, 2392)}   # eq_time trains 1/1.07 as many examples: worst case equal CPU time
PAIRS = {"reuse_eq_examples": ((640, 640), (1280, 1280), (2560, 2560)), "reuse_eq_time": ((596, 640), (1192, 1280), (2392, 2560))}


def row_losses(logits: torch.Tensor, labels: torch.Tensor) -> list:
    """Mean next token cross entropy per row, same shift as the model's own loss (logits[:, :-1] predict labels[:, 1:])."""
    lg, tg = logits[:, :-1].float(), labels[:, 1:]
    tok = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), tg.reshape(-1), ignore_index=-100, reduction="none").view(tg.shape)
    n = (tg != -100).sum(1).clamp_min(1)
    return (tok.sum(1) / n).tolist()


def run_one(name: str, seed: int, milestones=MILESTONES) -> dict:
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
    inner_backward = tr._backward
    train = d["train"]
    score = torch.full((len(train),), float("nan"))
    gen = torch.Generator().manual_seed(seed * 2654435761 % (2 ** 31) + 11)
    seen = {"out": None, "y": None}
    stats = {"overhead_s": 0.0, "updates": 0, "skipped": 0}
    fwd = model.forward

    def capture(x, **kw):
        out = fwd(x, **kw)
        if model.training and kw.get("labels") is not None:
            seen["out"], seen["y"] = out["logits"].detach(), kw["labels"]
        return out

    model.forward = capture
    cur = {"idx": None}

    def backward(tasks, rots):
        seen["out"] = None
        loss = inner_backward(tasks, rots)
        folder.unfold()
        t1 = time.perf_counter()
        if seen["out"] is not None and seen["out"].shape[0] == len(cur["idx"]):
            for i, v in zip(cur["idx"], row_losses(seen["out"], seen["y"])):
                score[i] = v
            stats["updates"] += 1
        else:
            stats["skipped"] += 1
        stats["overhead_s"] += time.perf_counter() - t1
        return loss

    tr._backward = backward

    def draw():
        t1 = time.perf_counter()
        known = ~torch.isnan(score)
        fill = float(score[known].max()) if bool(known.any()) else 1.0
        p = torch.where(known, score, torch.full_like(score, fill)).clamp_min(1e-6) ** ALPHA
        idx = torch.multinomial(p, BS, replacement=False, generator=gen).tolist()
        stats["overhead_s"] += time.perf_counter() - t1
        return idx

    points, train_s = [], 0.0
    for m in milestones:
        t1 = time.time()
        while tr.step_count < m // BS:
            cur["idx"] = draw()
            tr.step([train[i] for i in cur["idx"]], total)
        train_s += time.time() - t1
        folder.close()
        r = GB._measure(model, cm, enc, enc_letter, d["wide"], d["dev_small"], d["ev_v2"], gen=False, steps_done=tr.step_count, bs=BS, n_tf=128,
                        posthoc=False)
        folder = BridgeFolder(model)
        tf = r["tf"]
        points.append({"examples": m, "steps": tr.step_count, "content_acc": tf["content_acc"], "ce": tf["ce"],
                       "template_acc": tf["acc_by_class"]["template"], "retention_acc": r["retention_acc"],
                       "distinct_seen": int((~torch.isnan(score)).sum()), "train_s": round(train_s, 1),
                       "overhead_s": round(stats["overhead_s"], 2), "overhead_frac": round(stats["overhead_s"] / max(train_s, 1e-9), 4)})
    folder.close()
    model.forward = fwd
    return {"arm": name, "seed": seed, "points": points, "updates": stats["updates"], "skipped": stats["skipped"],
            "seconds": round(time.time() - t0, 1)}


def decide(rows, ref) -> dict:
    """PREREG_R2.md rule. ref: {seed: {examples: content_acc}} of b4."""
    by = {(r["arm"], r["seed"]): {p["examples"]: p["content_acc"] for p in r["points"]} for r in rows}
    out = {}
    for arm, pp in PAIRS.items():
        seeds = sorted(s for (a, s) in by if a == arm and s in ref)
        if not seeds:
            continue
        deltas = {f"{h}v{b}": [by[(arm, s)][h] - ref[s][b] for s in seeds] for h, b in pp}
        mean = {k: round(sum(v) / len(v), 4) for k, v in deltas.items()}
        last = list(deltas)[-1]
        out[arm] = {"seeds": seeds, "mean_delta": mean, "last_seed_deltas": [round(x, 4) for x in deltas[last]],
                    "passes": all(v >= -0.01 for v in mean.values()) and mean[last] >= 0.02 and min(deltas[last]) >= -0.03}
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--runs", nargs="+", default=list(RUNS))
    ap.add_argument("--milestones", type=int, nargs="+", default=None, help="smoke test only")
    ap.add_argument("--out", default="reuse.json")
    a = ap.parse_args(argv)
    rows = []
    for s in a.seeds:
        for name in a.runs:
            rows.append(run_one(name, s, tuple(a.milestones) if a.milestones else RUNS[name]))
            print(json.dumps(rows[-1]), flush=True)
    Path(a.out).write_text(json.dumps({"protocol": "fold-reuse-select-v1", "actual_model": False, "scope": "stand-in testbed only", "rows": rows},
                                      indent=1) + "\n")


if __name__ == "__main__":
    main()
