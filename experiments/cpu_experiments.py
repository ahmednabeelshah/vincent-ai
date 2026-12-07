#!/usr/bin/env python3
"""Real CPU training experiments on tiny models (byte-level arithmetic LMs, ~0.3M params).

Purpose: prove every algorithm in vincent.training performs REAL weight updates that improve a VERIFIED objective, and
compare variants honestly. These are mechanics experiments, NOT evidence about Qwen3-32B-scale behaviour.
Run: python experiments/cpu_experiments.py [E1 E2 ...]   -> docs/results/cpu_experiments.json (+ stdout)
"""
from __future__ import annotations

import copy
import json
import random
import statistics
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
torch.set_num_threads(4)

from vincent.training import algos, curriculum, distill, hpo, lora, merge, recipes as R, tasks  # noqa: E402
from vincent.training.tinylm import TinyConfig, TinyLM, collate, generate  # noqa: E402
from vincent.training.trainer import Trainer, TrainerConfig  # noqa: E402
from vincent.evalab.runner import expert_utilization  # noqa: E402

OUT = ROOT / "docs" / "results" / "cpu_experiments.json"


def l2_delta(a, b):
    return float(sum(((a[k].float() - b[k].float()) ** 2).sum() for k in a) ** 0.5)


def sd(m):
    return {k: v.detach().clone() for k, v in m.state_dict().items()}


def base_model(seed=0, steps=800):
    m = R.fresh(seed)
    R.sft(m, tasks.make("+", 4000, 0), steps=steps)
    return m


def E1_sft():
    m0 = R.fresh(0)
    before = R.acc(m0, "+")
    w0 = sd(m0)
    m = copy.deepcopy(m0)
    tr = R.sft(m, tasks.make("+", 4000, 0), steps=800)
    return {"acc_before": before, "acc_after": R.acc(m, "+"), "weight_l2_delta": l2_delta(w0, sd(m)), "final_loss": tr.history[-1]["loss"],
            "params": m.n_params()}


def E2_E3_lora_qlora():
    base = base_model()
    w0 = sd(base)
    out = {"base_acc_plus": R.acc(base, "+"), "base_acc_minus_before": R.acc(base, "-")}
    data = tasks.make("-", 4000, 1)
    for tag, quant in (("lora", False), ("qlora_nf4", True)):
        m = copy.deepcopy(base)
        if quant:  # quantise-then-adapt: measure quantisation damage first
            lora.apply_lora(m, r=8, alpha=16, quantize=True)
            out["nf4_quantised_base_acc_plus"] = R.acc(m, "+")
        else:
            lora.apply_lora(m, r=8, alpha=16)
        n_tr = sum(p.numel() for p in m.parameters() if p.requires_grad)
        R.sft(m, data, steps=800, lr=3e-3)
        res = {"acc_minus_after": R.acc(m, "-"), "trainable_params": n_tr, "total_params": sum(p.numel() for p in m.parameters())}
        if not quant:
            res["base_weights_bitwise_unchanged"] = all(torch.equal(w0[k], v) for k, v in sd(m).items() if k in w0)
            ids, _ = collate([("12-5=", "7")])
            with torch.no_grad():
                pre = m(ids)
            lora.merge_all(m)
            with torch.no_grad():
                post = m(ids)
            res["merge_max_logit_diff"] = float((pre - post).abs().max())
        out[tag] = res
    return out


def E4_dml():
    """Two peers with small data (overfit regime): independent vs deep mutual learning; 3 seeds."""
    small, test_n = tasks.make("+", 250, 5), 300
    rows = []
    for seed in range(3):
        ind = [R.fresh(10 * seed + k) for k in range(2)]
        for m in ind:
            R.sft(m, small, steps=500, bs=32, seed=seed)
        dm = [R.fresh(10 * seed + k) for k in range(2)]

        class Group(torch.nn.Module):
            def __init__(s, ms):
                super().__init__()
                s.ms = torch.nn.ModuleList(ms)
        g = Group(dm)
        cfg = TrainerConfig(steps=500, lr=2e-3, warmup=30, log_every=100, ckpt_every=10 ** 9)
        Trainer(g, lambda gm, b: algos.dml_loss(list(gm.ms), *b, alpha=1.0), R.batch_from(small, 32, seed), cfg).train()
        a_ind = statistics.fmean(algos.accuracy(m, tasks.make("+", test_n, 99), tasks.correct) for m in ind)
        a_dml = statistics.fmean(algos.accuracy(m, tasks.make("+", test_n, 99), tasks.correct) for m in dm)
        rows.append({"seed": seed, "independent": a_ind, "dml": a_dml})
    return {"rows": rows, "mean_independent": statistics.fmean(r["independent"] for r in rows), "mean_dml": statistics.fmean(r["dml"] for r in rows),
            "train_examples": 250}


def E5_multi_teacher_kd():
    ta, tb = R.fresh(1), R.fresh(2)
    R.sft(ta, tasks.make("+", 4000, 0), steps=800)
    R.sft(tb, tasks.make("-", 4000, 0), steps=800)
    prompts = [p for p, _ in tasks.make("+", 1500, 7) + tasks.make("-", 1500, 7)]
    # teacher-generated labels are NOT used: student sees prompts + gold-free soft targets. For token-level KD we need
    # completion tokens as context -> use gold completions as the teacher-forcing path (labels themselves are not in the loss).
    data = tasks.make("+", 1500, 7) + tasks.make("-", 1500, 7)
    out = {"teacher_plus_acc": {"+": R.acc(ta, "+"), "-": R.acc(ta, "-")}, "teacher_minus_acc": {"+": R.acc(tb, "+"), "-": R.acc(tb, "-")}}
    for mode, tau in (("static", 1.0), ("entropy", 1.0), ("ce", 0.3)):
        st = R.fresh(5)
        cfg = TrainerConfig(steps=1200, lr=2e-3, warmup=30, log_every=200, ckpt_every=10 ** 9)
        Trainer(st, distill.kd_loss_fn([ta, tb], T=1.0, mode=mode, tau=tau), R.batch_from(data, 64, 0), cfg).train()
        out[f"student_{mode}"] = {"+": R.acc(st, "+"), "-": R.acc(st, "-")}
    st = R.fresh(5)    # reference: plain SFT on the same prompts+gold (upper bound; uses labels)
    R.sft(st, data, steps=1200)
    out["student_gold_sft_reference"] = {"+": R.acc(st, "+"), "-": R.acc(st, "-")}
    return out


def E6_dpo():
    m = R.fresh(3)
    R.sft(m, tasks.make("+", 4000, 0), steps=120)          # deliberately under-trained policy
    ref = copy.deepcopy(m)
    a0 = R.acc(m, "+")
    rng = random.Random(0)
    pairs = []
    for p, c in tasks.make("+", 2000, 3):
        wrong = str(int(c) + rng.choice([-10, -1, 1, 10]))
        pairs.append((p, c, wrong))
    cfg = TrainerConfig(steps=300, lr=5e-4, warmup=20, log_every=100, ckpt_every=10 ** 9)
    bf = lambda step: random.Random(step).sample(pairs, 32)  # noqa: E731
    Trainer(m, lambda mm, b: algos.dpo_step_loss(mm, ref, b, beta=0.1, sft_coef=0.1), bf, cfg).train()
    return {"acc_before": a0, "acc_after": R.acc(m, "+"), "final_pref_acc": None}


def E7_grpo_rlvr():
    """RLVR with an exact verifiable reward (no KL, no shaping). Two difficulty settings."""
    out = {}
    for hi, sft_steps in ((9, 60), (30, 300)):
        m = R.fresh(4)
        R.sft(m, tasks.make("+", 4000, 0, hi=hi), steps=sft_steps)
        ev = lambda mm: algos.accuracy(mm, tasks.make("+", 300, 99, hi=hi), tasks.correct)  # noqa: E731
        a0 = ev(m)
        opt = torch.optim.AdamW(m.parameters(), lr=2e-4)
        gen = torch.Generator().manual_seed(0)
        train = [p for p, _ in tasks.make("+", 2000, 4, hi=hi)]
        curve = []
        for it in range(250):
            ps = random.Random(it).sample(train, 48)
            comps, Rw = algos.rollout(m, ps, 12, lambda p, c: float(tasks.correct(p, c)), 1.0, 5, gen)
            loss, mets = algos.grpo_loss(m, None, ps, comps, Rw, beta=0.0)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
            curve.append(mets["reward"])
        out[f"operands_0_{hi}"] = {"greedy_acc_before": a0, "greedy_acc_after": ev(m), "train_reward_first10": statistics.fmean(curve[:10]),
                                   "train_reward_last10": statistics.fmean(curve[-10:]), "iterations": 250, "group_size": 12, "prompts_per_iter": 48}
    return out


def E8_rejection_sampling():
    m = R.fresh(6)
    R.sft(m, tasks.make("+", 4000, 0), steps=150)
    a0 = R.acc(m, "+")
    prompts = [p for p, _ in tasks.make("+", 3000, 8)]
    kept = algos.rejection_sample(m, prompts, tasks.correct, n=8, temperature=1.0, max_new=6, gen=torch.Generator().manual_seed(1))
    R.sft(m, kept, steps=400, lr=1e-3)
    return {"acc_before": a0, "prompts": len(prompts), "kept_verified": len(kept), "acc_after": R.acc(m, "+")}


def E9_merging():
    base = base_model()
    spec = {}
    for op in ("-", "*"):
        s = copy.deepcopy(base)
        R.sft(s, tasks.make(op, 4000, 2), steps=600, lr=1e-3)
        spec[op] = s
    ev = lambda m: {o: R.acc(m, o) for o in "+-*"}  # noqa: E731
    out = {"base": ev(base), "spec_minus": ev(spec["-"]), "spec_mul": ev(spec["*"])}
    B, S = sd(base), [sd(spec["-"]), sd(spec["*"])]

    def load(sdict):
        m = R.fresh(0)
        m.load_state_dict(sdict)
        return m
    soup = []
    for sd_ in (1, 2):                                        # sanity: same-task fine-tunes DO merge
        mm = copy.deepcopy(base)
        R.sft(mm, tasks.make("+", 4000, sd_), steps=200, lr=5e-4, seed=sd_)
        soup.append(sd(mm))
    out["same_task_soup"] = {"members_acc_plus": [R.acc(load(x), "+") for x in soup], "slerp": R.acc(load(merge.slerp(soup[0], soup[1])), "+"),
                             "ties": R.acc(load(merge.ties(B, soup, 0.5, 1.0)), "+"), "dare": R.acc(load(merge.dare(B, soup, 0.3, 1.0)), "+")}
    out["slerp_0.5"] = ev(load(merge.slerp(S[0], S[1], 0.5)))
    out["task_arith_lam0.5"] = ev(load(merge.task_arithmetic(B, S, 0.5)))
    out["task_arith_lam1.0"] = ev(load(merge.task_arithmetic(B, S, 1.0)))
    out["ties_d0.5_lam1"] = ev(load(merge.ties(B, S, 0.5, 1.0)))
    out["dare_p0.3_lam1"] = ev(load(merge.dare(B, S, 0.3, 1.0, weights=[1.0, 1.0])))
    out["dare_ties_p0.3"] = ev(load(merge.dare(B, S, 0.3, 1.0, ties_sign=True, weights=[1.0, 1.0])))
    return out


def E10_moe():
    data = tasks.make("+", 1500, 0) + tasks.make("-", 1500, 0) + tasks.make("*", 1500, 0)
    res = {}
    for aux in (0.0, 0.05):
        m = R.fresh(0, n_experts=4, top_k=1, aux_coef=aux)
        R.sft(m, data, steps=700)
        loads = {}
        for op in "+-*":
            ids, _ = collate(tasks.make(op, 256, 5))
            with torch.no_grad():
                m(ids)
            loads[op] = m.expert_load()[-1].tolist()
        agg = torch.tensor(loads["+"]) + torch.tensor(loads["-"]) + torch.tensor(loads["*"])
        assign = []
        for e, c in enumerate((agg / agg.sum() * 1000).round().int().tolist()):
            assign += [e] * c
        res[f"aux_{aux}"] = {"acc": {o: R.acc(m, o) for o in "+-*"}, "load_last_layer_by_op": loads,
                              "utilization": expert_utilization(assign, 4)}
    return res


def E11_curriculum_weakness():
    """Equal compute: uniform mix vs weakness-targeted rounds over three ops of different difficulty; 3 seeds."""
    pools = {op: tasks.make(op, 3000, 11, hi=30 if op != "*" else 12) for op in "+-*"}
    def ev(m): return {op: algos.accuracy(m, tasks.make(op, 150, 99, hi=30 if op != "*" else 12), tasks.correct) for op in "+-*"}
    res = {"uniform": [], "weakness": []}
    for seed in range(3):
        for name in ("uniform", "weakness"):
            m = R.fresh(seed)
            w = {op: 1 / 3 for op in "+-*"}
            accs = {op: 0.0 for op in "+-*"}
            for rnd in range(5):
                if name == "weakness" and rnd > 0:
                    w = curriculum.weakness_weights({o: 1 - a for o, a in accs.items()}, gamma=2.0)
                data = curriculum.mix_sample(pools, w, 1500, seed=rnd + 10 * seed)
                R.sft(m, data, steps=160, lr=2e-3 if rnd == 0 else 1e-3, seed=rnd + 10 * seed)
                accs = ev(m)
            res[name].append({"acc": accs, "min": min(accs.values()), "mean": statistics.fmean(accs.values())})
    return {k: {"runs": v, "mean_of_min_acc": statistics.fmean(r["min"] for r in v), "mean_of_mean_acc": statistics.fmean(r["mean"] for r in v)} for k, v in res.items()}


def E12_hpo():
    data = tasks.make("+", 3000, 0)
    def objective(cfg, budget):
        m = R.fresh(0)
        R.sft(m, data, steps=budget, lr=cfg["lr"], weight_decay=cfg["wd"])
        return R.acc(m, "+", n=150, seed=77)
    space = {"lr": ("log", 1e-5, 1e-2), "wd": ("uniform", 0.0, 0.1)}
    t0 = time.time()
    r = hpo.successive_halving(objective, space, n_configs=9, min_budget=100, eta=3, max_budget=900, seed=0)
    bad = objective({"lr": 1e-5, "wd": 0.0}, 900)
    m = R.fresh(0)
    R.sft(m, data, steps=900, lr=r["best_config"]["lr"], weight_decay=r["best_config"]["wd"])
    return {**r, "naive_config_acc(lr=1e-5)": bad, "best_config_heldout_acc": R.acc(m, "+", n=300, seed=99), "seconds": round(time.time() - t0, 1)}


def E13_resume_and_early_stop(tmp=Path("/tmp/vincent_e13")):
    import shutil
    shutil.rmtree(tmp, ignore_errors=True)
    data = tasks.make("+", 2000, 0)
    def run(d, stop_at=None, steps=300):
        m = R.fresh(0)
        cfg = TrainerConfig(steps=steps, lr=2e-3, warmup=20, ckpt_every=50, log_every=50)
        tr = Trainer(m, lambda mm, b: algos.sft_loss(mm, *b), R.batch_from(data, 32, 0), cfg, d)
        tr.train(stop_at=stop_at)
        return m
    full = run(tmp / "full")
    run(tmp / "res", stop_at=130)           # simulated crash at step 130 (checkpoint at 100 + final save at 130)
    (sorted((tmp / "res").glob("step_*.pt"))[-1]).write_bytes(b"corrupt")   # newest checkpoint is corrupted
    resumed = run(tmp / "res")
    same = all(torch.equal(a, b) for a, b in zip(full.state_dict().values(), resumed.state_dict().values()))
    # early stopping on a plateauing validation metric
    m = R.fresh(0)
    vals = iter([0.1, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2])
    cfg = TrainerConfig(steps=400, lr=1e-3, eval_every=20, patience=3, ckpt_every=10 ** 9, log_every=10 ** 9)
    tr = Trainer(m, lambda mm, b: algos.sft_loss(mm, *b), R.batch_from(data, 32, 0), cfg, tmp / "es", eval_fn=lambda mm: next(vals))
    r = tr.train()
    return {"resume_bitwise_identical_after_corrupt_ckpt_fallback": same, "early_stop_step": r["step"], "early_stopped": r["stopped_early"], "best_eval": r["best"]}


EXPS = {k: v for k, v in globals().items() if k.startswith("E") and k[1:2].isdigit()}


def main(argv):
    names = argv or list(EXPS)
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    for k in names:
        fn = next(f for n, f in EXPS.items() if n == k or n.startswith(k + "_"))
        t0 = time.time()
        r = fn()
        r["_seconds"] = round(time.time() - t0, 1)
        res[fn.__name__] = r
        print(f"== {fn.__name__} ({r['_seconds']}s)\n{json.dumps(r, indent=1)[:1800]}", flush=True)
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])
