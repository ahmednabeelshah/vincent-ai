"""ws_improve experiment: does the compounding engine (weakness targeting + verified data + replay + promotion gate) beat a
compute-matched uniform-data baseline, and does the gate reject sabotaged candidates?

Protocol (CPU only, 3 seeds): pretrain a TinyLM on the EASY skills, then run N engine cycles (a) targeting the weakest
skill and (b) uniform over all skills with the same steps/examples/replay/gate. Sabotage candidates (corrupted labels,
no-replay x5 lr) are offered at fixed cycles and must be rejected. Final report on the never-used `final` split.

Usage: python experiments/ws_improve.py [--seeds 0 1 2] [--cycles 4] [--quick] [--out docs/results/ws_improve.json]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch  # noqa: E402

from vincent.improve import engine as E  # noqa: E402
from vincent.improve import skills as S  # noqa: E402
from vincent.improve import stats  # noqa: E402
from vincent.training import algos  # noqa: E402
from vincent.training.tinylm import TinyConfig, TinyLM, collate  # noqa: E402
from vincent.training.trainer import Trainer, TrainerConfig  # noqa: E402

torch.set_num_threads(2)


def commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL).decode().strip()
    except Exception:  # noqa: BLE001
        return os.environ.get("VINCENT_COMMIT", "unknown (not run from a git checkout)")


def biased_label_candidate(engine, target, data, cycle):
    """Sabotage that symmetric-noise averaging cannot undo: EVERY label is shifted by +1 (a systematic bias).
    Verification is bypassed on purpose; the verifier would reject 100% of these examples."""
    bad = [(p, str(int(a) + 1)) for p, a in data]
    return E.Candidate("sabotage_biased_labels", target, bad, engine.cfg.replay_frac, engine.cfg.lr, engine.cfg.ewc_lambda,
                       verified=False, note=f"verifier would reject {S.verify_batch(bad)[1]}/{len(bad)} examples")


def compact_cycles(cycles):
    """Per-cycle log reduced to what the analysis needs: candidate name, decision, target delta + CI, gate reasons."""
    out = []
    for c in cycles:
        out.append({"cycle": c["cycle"], "target": c["target"], "promoted": c["promoted"], "stopped": c["stopped"],
                    "cands": [[k["name"], k["decision"], k["target_delta"], k["target_ci"], k["reasons"]] for k in c["candidates"]]})
    return out


def pretrain(seed: int, steps: int, d: int) -> TinyLM:
    torch.manual_seed(seed)
    model = TinyLM(TinyConfig(d=d, layers=3, heads=4, ff=2 * d, max_len=32), seed=seed)
    data = S.make_mix(S.EASY_SKILLS, 4000, f"pre{seed}", "train")
    rng = random.Random(seed)

    def batch_fn(step):
        r = random.Random(f"pre|{seed}|{step}")
        return collate([r.choice(data) for _ in range(64)])

    Trainer(model, lambda m, b: algos.sft_loss(m, *b), batch_fn,
            TrainerConfig(steps=steps, lr=3e-3, warmup=30, log_every=max(1, steps), seed=seed)).train(resume="none")
    return model


def final_scores(model, n: int, seed: int):
    items = {s: S.make(s, n, f"final{seed}", "final") for s in S.SKILL_NAMES}
    return E.score_items(model, items)[0]


def run_arm(base, cfg, seed, cycles, sabotage_at):
    eng = E.CompoundingEngine(__import__("copy").deepcopy(base), cfg, seed=seed)
    extra = {c: [E.corrupted_label_candidate, E.forgetful_candidate, biased_label_candidate] for c in sabotage_at}
    t0 = time.time()
    eng.run(cycles, extra_at=extra)
    sab = [c for r in eng.log for c in r["candidates"] if c["name"].startswith("sabotage")]
    return eng, {"seconds": round(time.time() - t0, 1), "versions": eng.version, "train_steps": eng.train_steps_used,
                 "sabotage_offered": len(sab), "sabotage_promoted": sum(c["decision"] == "promoted" for c in sab),
                 "cycles": compact_cycles(E.summarize_log(eng.log)["cycles"])}


def mean_std(xs):
    return {"mean": statistics.fmean(xs), "std": statistics.pstdev(xs) if len(xs) > 1 else 0.0, "n": len(xs), "values": xs}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--cycles", type=int, default=4)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default="docs/results/ws_improve.json")
    a = ap.parse_args()
    d, pre_steps = (48, 150) if a.quick else (96, 1800)
    base_cfg = dict(dev_n=30 if a.quick else 60, gate_n=40 if a.quick else 100, gen_n=600 if a.quick else 2000,
                    steps=80 if a.quick else 300, bs=64, replay_capacity=300 if a.quick else 1000, boot_iters=1500, max_new=6,
                    min_gain=0.03, tol=0.05, ewc_lambda=0.0)
    out = {"experiment": "ws_improve", "git_commit": commit(), "config": {**base_cfg, "d": d, "pretrain_steps": pre_steps,
                                                                         "cycles": a.cycles, "quick": a.quick}, "seeds": {}}
    arms = {"targeted": E.EngineConfig(targeting="weakest", **base_cfg),
            "targeted_replay_all": E.EngineConfig(targeting="weakest", replay_min_acc=0.3, **base_cfg),
            "uniform": E.EngineConfig(targeting="uniform", **base_cfg)}
    agg = {k: [] for k in ("base", *arms)}
    per_item = {k: [] for k in agg}
    for seed in a.seeds:
        t0 = time.time()
        base = pretrain(seed, pre_steps, d)
        rec = {"pretrain_seconds": round(time.time() - t0, 1), "arms": {}}
        sc = final_scores(base, 60 if a.quick else 100, seed)
        rec["base_final_macro"], rec["base_final_acc"] = E.macro(sc), E.acc_table(sc)
        agg["base"].append(E.macro(sc))
        per_item["base"].append([x for s in sorted(sc) for x in sc[s]])
        for name, cfg in arms.items():
            eng, r = run_arm(base, cfg, seed, a.cycles, sabotage_at=(1, 2) if name.startswith("targeted") else ())
            sc = final_scores(eng.champion, 60 if a.quick else 100, seed)
            r["final_macro"], r["final_acc"] = E.macro(sc), E.acc_table(sc)
            rec["arms"][name] = r
            agg[name].append(E.macro(sc))
            per_item[name].append([x for s in sorted(sc) for x in sc[s]])
            print(f"seed {seed} {name}: macro {E.macro(sc):.3f} versions {r['versions']} sabotage promoted {r['sabotage_promoted']}/{r['sabotage_offered']}", flush=True)
        out["seeds"][str(seed)] = rec
    out["summary"] = {k: mean_std(v) for k, v in agg.items()}
    flat = lambda k: [x for row in per_item[k] for x in row]  # noqa: E731
    for arm in ("targeted", "targeted_replay_all"):
        out["summary"][f"{arm}_vs_uniform_paired_bootstrap"] = stats.paired_bootstrap(flat(arm), flat("uniform"), 4000)
        out["summary"][f"{arm}_vs_base_paired_bootstrap"] = stats.paired_bootstrap(flat(arm), flat("base"), 4000)
    out["summary"]["sabotage_total_offered"] = sum(r["arms"][k]["sabotage_offered"] for r in out["seeds"].values() for k in r["arms"])
    out["summary"]["sabotage_total_promoted"] = sum(r["arms"][k]["sabotage_promoted"] for r in out["seeds"].values() for k in r["arms"])
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    by_name = {}
    for r in out["seeds"].values():
        for arm in r["arms"].values():
            for c in arm["cycles"]:
                for name, dec, *_ in c["cands"]:
                    if name.startswith("sabotage"):
                        by_name.setdefault(name, {"offered": 0, "promoted": 0})
                        by_name[name]["offered"] += 1
                        by_name[name]["promoted"] += dec == "promoted"
    out["summary"]["sabotage_by_candidate"] = by_name
    Path(a.out).write_text(json.dumps(out, separators=(",", ":")))
    print(json.dumps(out["summary"], indent=1))


if __name__ == "__main__":
    main()
