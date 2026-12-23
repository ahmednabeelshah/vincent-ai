"""BF3 on the stand-in testbed: is the folded trainer's drift from the recompute trainer larger than plain floating point rounding drift?
Pre-registered in PREREG.md (same directory). Per seed, four runs of the same 250 step batch 4 recipe (cosine to 1,000 examples), measured at
1,000 examples: rec_t1 (recompute, 1 thread), rec_t1b (identical repeat: must match rec_t1 exactly), rec_t2 (recompute, 2 threads: only the
reduction order changes), rec_pert (recompute, 1 thread, every trainable weight multiplied by 1 + 1e-7 x a seeded normal draw
before training: a perturbation the size of one float32 rounding step) and fold_t1 (folded, 1 thread).

    python -m experiments.cpu_folding_noise.noise_floor --seeds 0 --out noise_0.json"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

N_TRAIN, BASE_LR, BS, EXAMPLES = 1600, 4e-3, 4, 1000
RUNS = {"rec_t1": (False, 1), "rec_t1b": (False, 1), "rec_t2": (False, 2), "rec_pert": (False, 1), "fold_t1": (True, 1)}
PERT = 1e-7                                                    # relative, about one float32 rounding step
METRICS = ("content_acc", "ce", "template", "number_copy", "number_derived", "retention_acc")


def run_one(name: str, seed: int) -> dict:
    from vincent.learning_control import control as C, gap as G, gapb as GB
    from vincent.learning_core.arch import build_testbed
    from vincent.learning_core.encoding import digit_token_ids
    from vincent.learning_core.run_arm import get_tokenizer
    from vincent.neural_fusion.bridge_fold import BridgeFolder
    fold, threads = RUNS[name]
    torch.set_num_threads(threads)
    t0 = time.time()
    tok = get_tokenizer()
    d = G.build_data(seed, N_TRAIN)
    enc = C.ControlEncoder(tok, "digit", "trace", max_len=250)
    enc_letter = C.ControlEncoder(tok, "digit", "letter", max_len=250)
    cm = G.ClassMap(enc)
    model = GB.BankLM(build_testbed(tok, digit_token_ids(tok), seed=seed, max_seq_len=256).base, "normal")
    total = EXAMPLES // BS
    if name == "rec_pert":
        g = torch.Generator().manual_seed(seed * 9973 + 5)
        with torch.no_grad():
            for p in model.parameters():
                if p.requires_grad:
                    p.mul_(1 + PERT * torch.randn(p.shape, generator=g))
    tr = G.GapTrainer(model, enc, cm, "control", lr=BASE_LR, bs=BS, seed=seed, extra_pool=d["pool"], enc_letter=enc_letter)
    folder = None
    if fold:
        folder = BridgeFolder(model)
        inner = tr._backward

        def backward(tasks, rots):
            loss = inner(tasks, rots)
            folder.unfold()
            return loss

        tr._backward = backward
    train = d["train"]
    while tr.step_count < total:
        tr.step([train[tr.rng.randrange(len(train))] for _ in range(BS)], total)
    if folder is not None:
        folder.close()
    torch.set_num_threads(1)                                   # every arm is measured the same way
    r = GB._measure(model, cm, enc, enc_letter, d["wide"], d["dev_small"], d["ev_v2"], gen=False, steps_done=tr.step_count, bs=BS, n_tf=128,
                    posthoc=False)
    tf = r["tf"]
    point = {"content_acc": tf["content_acc"], "ce": tf["ce"], "retention_acc": r["retention_acc"]}
    point.update({k: tf["acc_by_class"][k] for k in ("template", "number_copy", "number_derived")})
    return {"arm": name, "seed": seed, "point": point, "seconds": round(time.time() - t0, 1)}


def decide(rows) -> dict:
    """PREREG.md rule: per metric, mean |fold_t1 - rec_t1| against the rounding floor, the larger of mean |rec_t2 - rec_t1| and
    mean |rec_pert - rec_t1| over seeds."""
    by = {(r["arm"], r["seed"]): r["point"] for r in rows}
    seeds = sorted(s for (a, s) in by if a == "rec_t1" and all((b, s) in by for b in RUNS))
    if not seeds:
        return {}
    det = all(by[("rec_t1", s)] == by[("rec_t1b", s)] for s in seeds)
    out = {"seeds": seeds, "deterministic": det, "metrics": {}}
    ok = det
    for m in METRICS:
        fold = sum(abs(by[("fold_t1", s)][m] - by[("rec_t1", s)][m]) for s in seeds) / len(seeds)
        rnd = max(sum(abs(by[(b, s)][m] - by[("rec_t1", s)][m]) for s in seeds) / len(seeds) for b in ("rec_t2", "rec_pert"))
        bias = sum(by[("fold_t1", s)][m] - by[("rec_t1", s)][m] for s in seeds) / len(seeds)
        consistent = fold <= 1.5 * rnd or fold < 0.005
        out["metrics"][m] = {"fold_mean_abs": round(fold, 4), "rounding_mean_abs": round(rnd, 4), "fold_mean_signed": round(bias, 4),
                             "consistent": consistent}
        ok = ok and consistent
    out["folding_consistent_with_rounding"] = ok
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--runs", nargs="+", default=list(RUNS))
    ap.add_argument("--out", default="noise.json")
    a = ap.parse_args(argv)
    rows = []
    for s in a.seeds:
        for name in a.runs:
            rows.append(run_one(name, s))
            print(json.dumps(rows[-1]), flush=True)
    Path(a.out).write_text(json.dumps({"protocol": "fold-noise-floor-v1", "actual_model": False, "scope": "stand-in testbed only", "rows": rows},
                                      indent=1) + "\n")


if __name__ == "__main__":
    main()
