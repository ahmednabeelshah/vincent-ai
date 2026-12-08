"""Training strategies on tiny CPU models: KD, RFT, GRPO (RLVR), competence curriculum, staged recipe vs plain SFT.

TINY-MODEL CPU RESULTS ONLY (81k-param student, synthetic arithmetic). Not evidence for large models.
Protocol: vincent.improve.crossseed (pre-registered hypotheses, 5 discovery seeds, Holm, reproduction on 5 fresh seeds).
Run: OMP_NUM_THREADS=1 nice -n 10 /opt/vvenv/bin/python experiments/training_strategies.py [--quick]
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import threading
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from vincent.improve import crossseed  # noqa: E402
from vincent.training import tasks  # noqa: E402
from vincent.training import strategies as S  # noqa: E402
from vincent.training.algolab.core import evaluate, fresh, sft_on  # noqa: E402

OPS = ("+", "-")
HI, N_TEST, N_GOLD = 30, 150, 400
TOTAL_STEPS = 600            # gradient-step budget of every student arm (stages included)
TEACHER = dict(d=96, layers=3, heads=4, ff=192)
REGISTRY = {"tiny-local-test": {"output_distillation": "allowed", "training_use": "allowed", "license": "test", "verified_on": "2026-12-07"}}


def split(seed: int = 0):
    """Exhaustive a op b (0..HI) per op, shuffled once with a fixed rng: disjoint test / labelled gold / unlabelled pool.
    Data is identical across seeds (seeds vary init, batch order and sampling)."""
    train, pool, test = [], [], []
    for op in OPS:
        items = [(f"{a}{op}{b}=", str(tasks.OPS[op](a, b))) for a in range(HI + 1) for b in range(HI + 1)]
        random.Random(f"ts-{op}-{HI}").shuffle(items)
        test += items[:N_TEST]
        train += items[N_TEST:N_TEST + N_GOLD]
        pool += [p for p, _ in items[N_TEST + N_GOLD:]]
    assert not ({p for p, _ in test} & ({p for p, _ in train} | set(pool)))
    return train, pool, test


def difficulty(prompt: str) -> float:
    """Static prior (op, answer length); the curriculum then re-measures difficulty as observed pass status."""
    for i, o in enumerate("+-*"):
        j = prompt.find(o, 1)
        if j > 0:
            return i * 100 + len(str(tasks.OPS[o](int(prompt[:j]), int(prompt[j + 1:-1]))))
    return 999.0


_TEACHERS, _LOCK = {}, threading.Lock()


def teacher(seed: int, train, steps: int = 800):
    """steps=800 is the original (weak, ~19% acc) teacher; the sweep's kd_strong arm trains it longer."""
    with _LOCK:
        if (seed, steps) not in _TEACHERS:
            t0 = time.process_time()
            m = fresh(seed + 5000, **TEACHER)
            sft_on(m, train, steps, lr=2e-3, seed=seed + 5000)
            _TEACHERS[(seed, steps)] = (m, time.process_time() - t0, evaluate(m, split(seed)[2])["acc"])
        return _TEACHERS[(seed, steps)]


def trial(cfg, seed):
    torch.manual_seed(seed)
    t0 = time.process_time()
    train, pool, test = split(seed)
    arm = cfg["arm"]
    m = fresh(seed)
    out = {"grad_steps": TOTAL_STEPS, "sampled_sequences": 0.0, "teacher_cpu_s": 0.0}
    if arm == "sft":
        sft_on(m, train, TOTAL_STEPS, seed=seed)
    elif arm == "kd":
        t, tcpu, tacc = teacher(seed, train)
        S.logit_kd(m, t, train, TOTAL_STEPS, seed=seed, T=2.0, alpha=0.5)
        out.update(teacher_cpu_s=tcpu, teacher_acc=tacc)
    elif arm == "kd_strong":                                # better teacher (2.5x steps), same student budget
        t, tcpu, tacc = teacher(seed, train, cfg.get("teacher_steps", 2000))
        S.logit_kd(m, t, train, TOTAL_STEPS, seed=seed, T=2.0, alpha=0.5)
        out.update(teacher_cpu_s=tcpu, teacher_acc=tacc)
    elif arm == "sft400":                                   # the GRPO/RFT starting point, for "did RL improve its init"
        sft_on(m, train, 400, seed=seed)
        out["grad_steps"] = 400
    elif arm == "rft2":                                     # two rejection-sampling rounds of 100 steps each
        sft_on(m, train, 400, seed=seed)
        acc_n, ss = 0, 0
        for k in range(2):
            r = S.rft(m, train, pool, tasks.correct, 100, n=8, seed=seed + 7 * k)
            acc_n, ss = acc_n + r["accepted"], ss + r["compute"]["sampled_sequences"]
        out.update(sampled_sequences=ss, rft_accepted=acc_n)
    elif arm == "grpo_tuned":
        sft_on(m, train, 400, seed=seed)
        r = S.grpo_rlvr(m, [p for p, _ in train] + pool, tasks.reward, tasks.correct, iters=100, seed=seed,
                        lr=cfg["lr"], beta=cfg["beta"], temperature=cfg.get("T", 1.0))
        m = r["model"]
        lg = r["log"] or [{"kl": 0.0, "frac_pos": 0.0}]
        out.update(sampled_sequences=r["compute"]["sampled_sequences"], grad_steps=400 + r["compute"]["grad_steps"],
                   final_kl=lg[-1]["kl"], kl_stopped=float(bool(r["stopped"] and "kl" in r["stopped"])),
                   mean_frac_pos=sum(x["frac_pos"] for x in lg) / len(lg))
    elif arm == "seqkd":
        t, tcpu, tacc = teacher(seed, train)
        r = S.seq_kd_data(t, pool, tasks.correct, "tiny-local-test", registry=REGISTRY, strict=True)
        sft_on(m, train + r["pairs"], TOTAL_STEPS, seed=seed)
        out.update(teacher_cpu_s=tcpu, teacher_acc=tacc, seqkd_pairs=len(r["pairs"]), sampled_sequences=len(pool))
    elif arm == "curriculum":
        S.competence_curriculum(m, train, [difficulty(p) for p, _ in train], tasks.correct, TOTAL_STEPS, seed=seed)
    elif arm == "rft":
        sft_on(m, train, 400, seed=seed)
        r = S.rft(m, train, pool, tasks.correct, 200, n=8, seed=seed)
        out.update(sampled_sequences=r["compute"]["sampled_sequences"], rft_accepted=r["accepted"])
    elif arm == "grpo":
        sft_on(m, train, 400, seed=seed)
        r = S.grpo_rlvr(m, [p for p, _ in train] + pool, tasks.reward, tasks.correct, iters=100, seed=seed)
        m = r["model"]
        lg = r["log"] or [{"kl": 0.0, "frac_pos": 0.0}]
        out.update(sampled_sequences=r["compute"]["sampled_sequences"], grad_steps=400 + r["compute"]["grad_steps"],
                   final_kl=lg[-1]["kl"], kl_stopped=float(bool(r["stopped"] and "kl" in r["stopped"])), mean_frac_pos=sum(x["frac_pos"] for x in lg) / len(lg),
                   in_band_frac=r["band_stats"][0]["in_band"] / r["band_stats"][0]["total"])
    elif arm == "staged":                                   # curriculum SFT -> RFT -> GRPO (band filtered)
        S.competence_curriculum(m, train, [difficulty(p) for p, _ in train], tasks.correct, 300, seed=seed)
        r1 = S.rft(m, train, pool, tasks.correct, 100, n=8, seed=seed)
        r2 = S.grpo_rlvr(m, [p for p, _ in train] + pool, tasks.reward, tasks.correct, iters=100, seed=seed)
        m = r2["model"]
        out.update(sampled_sequences=r1["compute"]["sampled_sequences"] + r2["compute"]["sampled_sequences"],
                   grad_steps=400 + r2["compute"]["grad_steps"])
    else:
        raise ValueError(arm)
    out["acc"] = evaluate(m, test)["acc"]
    out["cpu_s"] = time.process_time() - t0
    return out


def hyps(quick: bool):
    seeds, rep = ((0, 1, 2, 3, 4), (100, 101, 102, 103, 104))
    H = lambda name, st, t, b="sft": crossseed.Hypothesis(  # noqa: E731
        name, st, "acc", {"arm": b}, {"arm": t}, seeds, rep, min_effect=0.02, secondary=("cpu_s", "sampled_sequences"))
    return [
        H("kd_logit_gt_sft", "Logit KD from a 4x larger tiny teacher beats plain SFT at equal student steps", "kd"),
        H("seqkd_gt_sft", "Verified sequence-level KD (teacher labels on an unlabelled pool) beats plain SFT", "seqkd"),
        H("rft_gt_sft", "SFT(400)+RFT(200) beats SFT(600)", "rft"),
        H("grpo_gt_sft", "SFT(400)+band-filtered GRPO beats SFT(600)", "grpo"),
        H("curriculum_gt_random", "Competence curriculum with replay beats random-order SFT at equal steps", "curriculum"),
        H("staged_gt_sft", "Staged curriculum-SFT -> RFT -> GRPO beats SFT(600)", "staged"),
    ]


GRPO_GRID = {"g_lr1e-4_b0.02": dict(lr=1e-4, beta=0.02), "g_lr1e-4_b0.1": dict(lr=1e-4, beta=0.1),
             "g_lr1e-4_b0.05_T0.7": dict(lr=1e-4, beta=0.05, T=0.7)}


def sweep_hyps():
    """Post-fix targeted sweep (pre-registered here, before running). GRPO grid chosen from a single-seed probe
    (seed 0) of lr {5e-4,1e-4,5e-5} x beta {0.02,0.05,0.1} x T {1,0.7}; seed 0 is reused below (disclosed)."""
    seeds, rep = (0, 1, 2, 3, 4), (100, 101, 102, 103, 104)
    H = lambda name, st, t, b: crossseed.Hypothesis(  # noqa: E731
        name, st, "acc", b, t, seeds, rep, min_effect=0.02, secondary=("cpu_s", "sampled_sequences"))
    out = [H(f"{k}_gt_sft400", f"GRPO ({k}) improves on its own SFT(400) init", {"arm": "grpo_tuned", "key": k, **v}, {"arm": "sft400"})
           for k, v in GRPO_GRID.items()]
    out += [H("grpo_old_gt_sft400", "Original GRPO (lr 5e-4, beta 0.02) improves on its SFT(400) init", {"arm": "grpo"}, {"arm": "sft400"}),
            H("kd_strong_gt_sft", "Logit KD from a 2000-step teacher beats SFT(600)", {"arm": "kd_strong"}, {"arm": "sft"}),
            H("rft2_gt_sft", "SFT(400) + two RFT rounds (100+100) beats SFT(600)", {"arm": "rft2"}, {"arm": "sft"})]
    return out


_CACHE, _CL = {}, threading.Lock()


def cached(cfg, seed):
    """Baseline arms are shared across hypotheses: run each (arm, seed) once."""
    k = (cfg.get("key", cfg["arm"]), seed)
    with _CL:
        if k in _CACHE:
            return _CACHE[k]
    r = trial(cfg, seed)
    with _CL:
        _CACHE[k] = r
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "docs/results/training_strategies.json"))
    ap.add_argument("--one", help="run a single arm on seed 0 (calibration)")
    ap.add_argument("--sweep", action="store_true", help="post-fix GRPO/KD/RFT sweep -> training_strategies_sweep.json")
    a = ap.parse_args()
    torch.set_num_threads(1)
    if a.sweep:
        return sweep(a)
    if a.one:
        print(json.dumps(trial({"arm": a.one}, 0)))
        return
    t0 = time.time()
    H = hyps(False)
    res = crossseed.run_family(H, cached, crossseed.BoundedExecutor(max_trials=400, wall_budget_s=1500, trial_timeout_s=400))
    per_arm = {}
    for (arm, seed), r in sorted(_CACHE.items()):
        per_arm.setdefault(arm, []).append({"seed": seed, **{k: round(v, 4) for k, v in r.items()}})
    summary = {arm: {k: round(sum(x[k] for x in rows) / len(rows), 4) for k in ("acc", "cpu_s", "grad_steps", "sampled_sequences")}
               for arm, rows in per_arm.items()}
    doc = {"label": "TINY-MODEL CPU RESULTS (81k-param student, 3-op arithmetic, exact verifier). NOT evidence for large models.",
           "setup": {"student": "algolab SMALL d=64 L=2", "teacher": TEACHER, "teacher_steps": 800, "student_grad_steps": TOTAL_STEPS,
                     "ops": OPS, "operand_max": HI, "gold": len(split()[0]), "unlabelled_pool": len(split(0)[1]), "test": len(split(0)[2]), "omp_threads": 1},
           "wall_s": round(time.time() - t0, 1), "summary_by_arm": summary, "per_seed": per_arm,
           "teacher_cpu_s_per_seed_note": "teacher training CPU is counted in teacher_cpu_s for kd/seqkd arms (once per seed, shared)",
           "crossseed": res}
    Path(a.out).write_text(json.dumps(doc, indent=2, default=str))
    print(json.dumps({"summary": summary, "final": {k: v.get("final") for k, v in res["results"].items()},
                      "p_holm": {k: v.get("p_holm") for k, v in res["results"].items()}, "wall_s": doc["wall_s"]}, indent=2))


def sweep(a):
    t0 = time.time()
    res = crossseed.run_family(sweep_hyps(), cached, crossseed.BoundedExecutor(max_trials=200, wall_budget_s=840, trial_timeout_s=200))
    per_arm = {}
    for (arm, seed), r in sorted(_CACHE.items()):
        per_arm.setdefault(arm, []).append({"seed": seed, **{k: round(v, 4) for k, v in r.items()}})
    keys = ("acc", "cpu_s", "grad_steps", "sampled_sequences", "final_kl", "kl_stopped", "teacher_acc")
    summary = {arm: {k: round(sum(x[k] for x in rows) / len(rows), 4) for k in keys if all(k in x for x in rows)}
               for arm, rows in per_arm.items()}
    doc = {"label": "TINY-MODEL CPU RESULTS (81k-param student, +/- arithmetic, exact verifier), AFTER the GRPO fixes. "
                    "NOT evidence for large models.", "grpo_grid": GRPO_GRID, "wall_s": round(time.time() - t0, 1),
           "summary_by_arm": summary, "per_seed": per_arm, "crossseed": res}
    out = Path(a.out).with_name("training_strategies_sweep.json")
    out.write_text(json.dumps(doc, indent=2, default=str))
    print(json.dumps({"summary": summary, "final": {k: v.get("final") for k, v in res["results"].items()},
                      "p_holm": {k: v.get("p_holm") for k, v in res["results"].items()}, "wall_s": doc["wall_s"]}, indent=2))


if __name__ == "__main__":
    main()
