#!/usr/bin/env python3
"""ws_improve experiments (CPU, tiny 0.29M-param byte-level LMs, fixed seeds).

Part A  compounding improvement engine: base model trained on easy skills -> 4 cycles of
        diagnose -> targeted generation -> verification -> retrain (replay) -> held-out gate -> promote/reject,
        with deliberately bad candidates, vs a compute-matched non-targeted (uniform) baseline. 3 seeds.
Part B  autonomous experimenter on 3 real hypotheses (+ Holm, reproduction on new seeds) and a Sobol
        recommendation sweep.
Run:  nice -n 10 python experiments/ws_improve.py [A] [B]      -> docs/results/ws_improve.json (+ runs/results.db rows)
These are mechanics experiments on toy arithmetic, NOT evidence about large-model behaviour.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import copy  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from dataclasses import asdict  # noqa: E402
from pathlib import Path  # noqa: E402

import torch  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
torch.set_num_threads(1)

from vincent.improve import autoexp as A, engine as E, skills as S, stats, trials as T  # noqa: E402
from vincent.improve.resultsdb import DEFAULT_DB, ResultsDB, git_commit  # noqa: E402
from vincent.training import recipes as R  # noqa: E402

OUT = ROOT / "docs" / "results" / "ws_improve.json"
WS = "ws_improve"
SEEDS = [0, 1, 2]
N_CYCLES = 4
BASE_STEPS = 800
CFG = dict(steps=300, dev_n=40, gate_n=80, gen_n=2000, lr=2e-3, bs=64, replay_frac=0.5, ewc_lambda=0.0, min_gain=0.05, tol=0.05)
FINAL_N = 100


def final_eval(model):
    items = {s: S.make(s, FINAL_N, "final", "final") for s in S.SKILL_NAMES}
    sc, _ = E.score_items(model, items)
    return sc


def part_a(db: ResultsDB):
    out = {"config": CFG, "base_steps": BASE_STEPS, "n_cycles": N_CYCLES, "seeds": SEEDS, "per_seed": {}}
    finals = {"base": [], "targeted": [], "uniform": []}
    rejected_sabotage, sabotage_total = 0, 0
    for seed in SEEDS:
        t0 = time.time()
        base_data = S.make_mix(S.EASY_SKILLS, 4000, f"base{seed}", "train")
        base = R.fresh(seed)
        R.sft(base, base_data, steps=BASE_STEPS, lr=3e-3, seed=seed)
        by_skill = {s: [p for p in base_data if S.skill_of(p[0]) == s] for s in S.EASY_SKILLS}
        res = {}
        for targeting in ("targeted", "uniform"):
            cfg = E.EngineConfig(targeting="weakest" if targeting == "targeted" else "uniform", **CFG)
            eng = E.CompoundingEngine(copy.deepcopy(base), cfg, seed=seed, base_data=by_skill)
            extra = {}
            if seed == SEEDS[0] and targeting == "targeted":    # sabotage candidates, must be rejected
                extra = {c: [E.corrupted_label_candidate] for c in range(1, N_CYCLES + 1)}
                extra[1] = [E.corrupted_label_candidate, E.forgetful_candidate]
            eng.run(N_CYCLES, extra)
            for rec in eng.log:
                for c in rec["candidates"]:
                    db.insert(WS, {"gate_macro_candidate": c["gate_macro_candidate"], "gate_macro_champion": c["gate_macro_champion"],
                                   "target_delta": c["gate"]["target_test"]["delta"], "promoted": c["decision"] == "promoted"},
                              name=f"partA/{targeting}/{c['name']}", hypothesis=f"cycle{rec['cycle']}:{rec['target']}",
                              config={**CFG, "targeting": targeting, "lr": c["lr"], "replay_frac": c["replay_frac"]}, seed=seed,
                              status=c["decision"])
                    if c["name"].startswith("sabotage"):
                        sabotage_total += 1
                        rejected_sabotage += c["decision"] == "rejected"
            fe = final_eval(eng.champion)
            finals[targeting].append(E.macro(fe))
            res[targeting] = {"log": E.summarize_log(eng.log)["cycles"], "promotions": sum(r.get("promoted") is not None for r in eng.log),
                              "train_steps": eng.train_steps_used, "final_acc": E.acc_table(fe), "final_macro": E.macro(fe),
                              "diagnosis_cycle1": eng.log[0]["diagnosis"], "_scores": fe}
        fb = final_eval(base)
        finals["base"].append(E.macro(fb))
        flat = lambda sc: [x for s in S.SKILL_NAMES for x in sc[s]]  # noqa: E731
        out["per_seed"][seed] = {
            "base_final_acc": E.acc_table(fb), "base_final_macro": E.macro(fb),
            "targeted": {k: v for k, v in res["targeted"].items() if k != "_scores"},
            "uniform": {k: v for k, v in res["uniform"].items() if k not in ("_scores", "diagnosis_cycle1")},
            "targeted_vs_uniform_paired_final": stats.paired_bootstrap(flat(res["targeted"]["_scores"]), flat(res["uniform"]["_scores"])),
            "targeted_vs_base_paired_final": stats.paired_bootstrap(flat(res["targeted"]["_scores"]), flat(fb)),
            "seconds": round(time.time() - t0, 1)}
        print(f"[A] seed {seed}: base {E.macro(fb):.3f} targeted {res['targeted']['final_macro']:.3f} "
              f"uniform {res['uniform']['final_macro']:.3f} ({time.time() - t0:.0f}s)", flush=True)
    out["summary"] = {k: stats.mean_std(v) for k, v in finals.items()}
    out["summary"]["targeted_vs_uniform_welch"] = stats.welch(finals["uniform"], finals["targeted"], "greater")
    out["summary"]["targeted_vs_uniform_hedges_g"] = stats.hedges_g(finals["uniform"], finals["targeted"])
    out["summary"]["sabotage_rejected"] = f"{rejected_sabotage}/{sabotage_total}"
    return out


def hypotheses():
    return [
        A.Hypothesis("H1_lr", "lr 3e-3 beats 1e-3 at 300 steps (2-digit addition)", "acc", "greater", 0.05,
                     {"lr": 1e-3, "steps": 300}, {"lr": 3e-3, "steps": 300}, "sft_add", [0, 1, 2], [100, 101, 102]),
        A.Hypothesis("H2_lora_rank", "LoRA r=16 beats r=4 (add->sub adaptation, 200 steps, alpha=2r)", "acc", "greater", 0.03,
                     {"r": 4, "steps": 200}, {"r": 16, "steps": 200}, "lora_sub", [0, 1, 2], [100, 101, 102]),
        A.Hypothesis("H3_weight_decay", "weight decay 0.1 helps (lr 2e-3, 300 steps)", "acc", "greater", 0.02,
                     {"lr": 2e-3, "weight_decay": 0.0, "steps": 300}, {"lr": 2e-3, "weight_decay": 0.1, "steps": 300}, "sft_add",
                     [0, 1, 2], [100, 101, 102]),
    ]


def part_b(db: ResultsDB):
    T.ensure_lora_base()
    ex = A.BoundedExecutor(timeout_s=180, cpu_s=240, total_budget_s=480)

    def log_trial(h, arm, r):
        db.insert(WS, r.metrics, name=f"partB/{h.name}/{arm}", hypothesis=h.claim, config=r.config, seed=r.seed, status=r.status)
        print(f"[B] {h.name} {arm} seed={r.seed} {r.status} {r.metrics.get(h.metric)} ({r.wall_s:.1f}s)", flush=True)

    ae = A.AutoExperimenter(T.REGISTRY, ex, alpha=0.05, on_trial=log_trial)
    res = ae.run(hypotheses())
    space = {"lr": A.LogUniform(5e-4, 1e-2), "weight_decay": A.Uniform(0.0, 0.2)}
    configs = [{**c, "steps": 300} for c in A.sobol_configs(space, 4, seed=0)]
    rec = ae.recommend("sft_add", "acc", configs, [0, 1])
    for t in rec["table"]:
        db.insert(WS, {"acc_mean": t["mean"], "acc_std": t["std"]}, name="partB/sobol_sweep", config=t["config"], status="ok")
    return {"hypotheses": [asdict(r) for r in res], "recommendation": rec,
            "executor": {"spent_wall_s": round(ex.spent, 1), "budget_s": ex.budget,
                         "statuses": {s: sum(r.status == s for r in ex.results) for s in {r.status for r in ex.results}},
                         "cpu_s_total": round(sum(r.cpu_s for r in ex.results), 1)}}


def main(parts):
    t0 = time.time()
    data = json.loads(OUT.read_text()) if OUT.exists() else {}
    data["meta"] = {"git_commit": git_commit(), "torch_threads": 1, "model": "TinyLM default (d=96, 3 layers, 0.29M params)",
                    "note": "toy-arithmetic mechanics evidence only"}
    with ResultsDB(DEFAULT_DB) as db:
        if "A" in parts:
            t = time.time()
            data["part_a"] = part_a(db)
            data["part_a"]["_seconds"] = round(time.time() - t, 1)
        if "B" in parts:
            t = time.time()
            data["part_b"] = part_b(db)
            data["part_b"]["_seconds"] = round(time.time() - t, 1)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(data, indent=1, default=str))
    print(f"wrote {OUT} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main(sys.argv[1:] or ["A", "B"])
