"""Workstream 3 experiment: real weight updates on a CPU TinyLM (81k params) with verified-only data.

Stage 0: SFT on '+' and '-' (gold).                                   [shared start per seed]
Stage 1 (new skill '*', operands 0..20, 800 SFT steps, bs 64 for every method = equal gradient compute):
  naive          SFT on '*' gold only
  gold_replay    + 25% of each batch replayed from GOLD '+'/'-' data (classic rehearsal; needs stored labels)
  verified_replay+ 25% replay of the model's OWN stage-0 outputs on '+'/'-' prompts that the checker verified
                   correct (no stored gold; only an independent checker)
  verified_band  verified_replay + adaptive difficulty sampling (Beta/Thompson, target pass rate .5, over
                   operand-magnitude buckets) + failure-driven curriculum items
  verified_failure verified_replay + failure-driven curriculum: probes every 100 steps (fresh probe namespace),
                   buckets sampled in proportion to FailureCurriculum quotas, fresh items generated there
Stage P (preference learning on the weak '-' skill, from the stage-0 model, 150 steps, lr 3e-4; lr / beta /
NLL weight were selected on a separate DEV split, never on the EVAL split):
  rft              SFT on verified-correct own samples (rejection sampling FT) -- existing method
  dpo_random_nll   DPO (beta .5) + NLL on chosen; rejected = random wrong number
  dpo_hard_nll     DPO (beta .5) + NLL; rejected = the model's own checker-rejected sample with highest likelihood
  dpo_hard_pure    as dpo_hard_nll without the NLL anchor (documents likelihood displacement)
Metrics: held-out accuracy (disjoint seeds), retention report (paired McNemar) on '+'/'-', compute (grad steps,
probe/sampling generations). 3 seeds. Run: OMP_NUM_THREADS=1 python experiments/frontier_verified_learning.py
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
import copy  # noqa: E402
import json  # noqa: E402
import random  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402

import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vincent.improve.stats import paired_bootstrap  # noqa: E402
from vincent.training import algos, tasks as T  # noqa: E402
from vincent.training import verified_learning as VL  # noqa: E402
from vincent.training.algolab import core as C  # noqa: E402
from vincent.training.tinylm import collate, generate  # noqa: E402

QUICK = "--quick" in sys.argv
SEEDS = [0, 1] if QUICK else [0, 1, 2]
S0 = 600 if QUICK else 1500
S1 = 300 if QUICK else 800
SP = 80 if QUICK else 150
MUL_HI = 20
BS = 64
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs", "results",
                   "frontier_verified_learning.json")


def item(op, a, b):
    return (f"{a}{op}{b}=", str(T.OPS[op](a, b)))


def eval_set(op, hi, n=300):
    rng = random.Random(f"EVAL|{op}|{hi}")             # evaluation namespace (never used for training)
    return [item(op, rng.randint(0, hi), rng.randint(0, hi)) for _ in range(n)]


def per_item(model, data):
    outs = generate(model, [p for p, _ in data], 6, 0.0, 1)
    return {p: T.correct(p, o[0]) for (p, _), o in zip(data, outs)}


def bucket_of(a, b):
    m = max(a, b)
    return "s" if m < 7 else "m" if m < 14 else "l"


BUCKET_RANGE = {"s": (0, 6), "m": (7, 13), "l": (14, MUL_HI)}


def mul_gen(bucket):
    lo, hi = BUCKET_RANGE[bucket]

    def g(rng):
        a = rng.randint(lo, hi)
        b = rng.randint(0, hi)
        if rng.random() < 0.5:
            a, b = b, a
        return item("*", a, b)
    return g


def stage0(seed):
    torch.manual_seed(seed)
    m = C.fresh(seed)
    data = T.make("+", 3000, 100 + seed) + T.make("-", 3000, 100 + seed)
    C.sft_on(m, data, S0, bs=BS, seed=seed)
    return m


def run_stage1(base, seed, method, protected):
    m = copy.deepcopy(base)
    mul_train = [item("*", *ab) for ab in
                 ((random.Random(f"TRAIN|{seed}|{i}").randint(0, MUL_HI), random.Random(f"TRAIN|{seed}|{i}|b").randint(0, MUL_HI))
                  for i in range(3000))]
    gold_old = T.make("+", 1500, 200 + seed) + T.make("-", 1500, 200 + seed)
    probe_gens = 0
    replay = []
    if method.startswith("verified"):
        prompts = [p for p, _ in gold_old]                # prompts only; answers come from the model + checker
        outs = generate(m, prompts, 6, 0.0, 1)
        probe_gens += len(prompts)
        replay = [(p, o[0]) for p, o in zip(prompts, outs) if T.correct(p, o[0])]
    sampler = VL.AdaptiveSampler(["s", "m", "l"], target=0.5, seed=seed)
    cur = VL.FailureCurriculum({b: mul_gen(b) for b in "sml"}, protected_eval=protected, namespace=f"cur{seed}")
    pool = {b: [x for x in mul_train if bucket_of(*map(int, x[0][:-1].split("*"))) == b] for b in "sml"}
    hist = []
    last = {"recs": []}

    def probe(step):
        nonlocal probe_gens
        rng = random.Random(f"PROBE|{seed}|{step}")
        recs = []
        for b in "sml":
            items = [mul_gen(b)(rng) for _ in range(20)]
            outs = generate(m, [p for p, _ in items], 6, 0.0, 1)
            probe_gens += len(items)
            for (p, ref), o in zip(items, outs):
                ok = T.correct(p, o[0])
                sampler.update(b, ok)
                recs.append(VL.VerifiedRecord(p, o[0], ok, b))
        last["recs"] = recs
        new = cur.generate(recs, 300, seed=step)
        for p, ref, b in new:
            pool[b].append((p, ref))
        hist.append({"step": step, "sampler": sampler.state(), "new_items": len(new)})

    def fn(s):
        rng = random.Random(seed * 1_000_003 + s)
        k_rep = int(BS * 0.25) if method != "naive" else 0
        if method in ("verified_band", "verified_failure"):
            if s % 100 == 0:
                probe(s)
            if method == "verified_band":
                bks = sampler.sample(BS - k_rep)
            else:
                q = cur.quotas(last["recs"], BS - k_rep)
                bks = [b for b, k in q.items() for _ in range(k)]
            batch = [rng.choice(pool[b]) for b in bks]
        else:
            batch = rng.sample(mul_train, BS - k_rep)
        if method == "gold_replay":
            batch += rng.sample(gold_old, k_rep)
        elif method.startswith("verified"):
            batch += rng.sample(replay, min(k_rep, len(replay)))
        return algos.sft_loss(m, *collate(batch))

    C.train_loop(m, fn, S1, 3e-3)
    return m, {"grad_steps": S1, "probe_generations": probe_gens, "replay_items": len(replay),
               "curriculum_refused_eval_overlap": cur.refused, "history": hist}


def run_pref(base, seed, method):
    m = copy.deepcopy(base)
    ref = copy.deepcopy(base)
    for p in ref.parameters():
        p.requires_grad_(False)
    rng = random.Random(f"PREF|{seed}")
    prompts = [item("-", rng.randint(0, 30), rng.randint(0, 30))[0] for _ in range(400)]
    n = 8
    outs = generate(m, prompts, 6, 1.0, n)
    recs = []
    with torch.no_grad():
        for p, os_ in zip(prompts, outs):
            ids, mask = collate([(p, o) for o in os_])
            lp, _ = C.seq_logps(m, ids, mask)
            for o, l in zip(os_, lp.tolist()):
                recs.append(VL.VerifiedRecord(p, o, T.correct(p, o), "-", logprob=l, tokens=len(o) + 1))
    gens = len(prompts) * n
    stats = {}
    if method == "rft":
        data = [(r.prompt, r.response) for r in recs if r.ok]
        data = list(dict.fromkeys(data))
        stats["sft_items"] = len(data)
        if data:
            C.sft_on(m, data, SP, lr=3e-4, bs=BS, seed=seed)
    else:
        if method.startswith("dpo_hard"):
            pairs, stats = VL.build_preference_pairs(recs, per_prompt=1, length_ratio=None, hard=True)
        else:
            good = {}
            for r in recs:
                if r.ok:
                    good.setdefault(r.prompt, r.response)
            pairs = []
            for p, c in good.items():
                w = str(int(c) + rng.choice([-11, -7, -3, -2, -1, 1, 2, 3, 7, 11]))
                pairs.append((p, c, w))
            stats = {"pairs": len(pairs)}
        if pairs:
            def fn(s):
                r2 = random.Random(seed * 7 + s)
                return algos.dpo_step_loss(m, ref, r2.sample(pairs, min(BS, len(pairs))), beta=0.5,
                                           sft_coef=0.0 if method == "dpo_hard_pure" else 1.0)
            C.train_loop(m, fn, SP, 3e-4)
    stats.update({"grad_steps": SP, "sampled_sequences": gens,
                  "own_sample_acc": sum(bool(r.ok) for r in recs) / len(recs)})
    return m, stats


def run_seed(seed):
    t0 = time.perf_counter()
    torch.set_num_threads(1)
    base = stage0(seed)
    ev = {"+": eval_set("+", 30), "-": eval_set("-", 30), "*": eval_set("*", MUL_HI)}
    protected = [p for v in ev.values() for p, _ in v]
    before = {op: per_item(base, d) for op, d in ev.items()}
    out = {"seed": seed, "stage0": {op: sum(v.values()) / len(v) for op, v in before.items()}, "stage1": {}, "pref": {}}
    for method in ("naive", "gold_replay", "verified_replay", "verified_band", "verified_failure"):
        m, info = run_stage1(base, seed, method, protected)
        after = {op: per_item(m, d) for op, d in ev.items()}
        out["stage1"][method] = {
            "acc": {op: sum(v.values()) / len(v) for op, v in after.items()},
            "items_mul": [after["*"][p] for p, _ in ev["*"]],
            "retention": {op: VL.retention_report(before[op], after[op]) for op in "+-"}, "compute": info}
    for method in ("rft", "dpo_random_nll", "dpo_hard_nll", "dpo_hard_pure"):
        m, info = run_pref(base, seed, method)
        after = {op: per_item(m, d) for op, d in ev.items() if op in "+-"}
        out["pref"][method] = {"acc": {op: sum(v.values()) / len(v) for op, v in after.items()},
                               "items_minus": [after["-"][p] for p, _ in ev["-"]],
                               "retention_plus": VL.retention_report(before["+"], after["+"]),
                               "vs_base_minus": VL.retention_report(before["-"], after["-"]), "info": info}
    out["seconds"] = time.perf_counter() - t0
    return out


def main():
    with ProcessPoolExecutor(max_workers=min(3, os.cpu_count() or 1)) as ex:
        runs = list(ex.map(run_seed, SEEDS))
    summ = {"stage0": {op: sum(r["stage0"][op] for r in runs) / len(runs) for op in "+-*"}, "stage1": {}, "pref": {}}
    for m in runs[0]["stage1"]:
        s = {op: sum(r["stage1"][m]["acc"][op] for r in runs) / len(runs) for op in "+-*"}
        s["retention_regressions"] = sum(r["stage1"][m]["retention"][op]["regression"] for r in runs for op in "+-")
        s["mean_forgetting_rate"] = {op: sum(r["stage1"][m]["retention"][op]["forgetting_rate"] for r in runs) / len(runs)
                                     for op in "+-"}
        if m != "naive":
            def pooled(method, op):
                if op == "*":
                    return [float(x) for r in runs for x in r["stage1"][method]["items_mul"]]
                return None
            s["mul_vs_naive"] = paired_bootstrap(pooled(m, "*"), pooled("naive", "*"))
            if m.startswith("verified_") and m != "verified_replay":
                s["mul_vs_verified_replay"] = paired_bootstrap(pooled(m, "*"), pooled("verified_replay", "*"))
        summ["stage1"][m] = s
    for m in runs[0]["pref"]:
        s = {op: sum(r["pref"][m]["acc"][op] for r in runs) / len(runs) for op in "+-"}
        s["minus_vs_base"] = [r["pref"][m]["vs_base_minus"]["delta"] for r in runs]
        s["minus_vs_base_p"] = [r["pref"][m]["vs_base_minus"]["mcnemar_p"] for r in runs]
        if m != "rft":
            s["minus_vs_rft"] = paired_bootstrap([float(x) for r in runs for x in r["pref"][m]["items_minus"]],
                                                 [float(x) for r in runs for x in r["pref"]["rft"]["items_minus"]])
        if m == "dpo_hard_nll":
            s["minus_vs_dpo_random_nll"] = paired_bootstrap(
                [float(x) for r in runs for x in r["pref"][m]["items_minus"]],
                [float(x) for r in runs for x in r["pref"]["dpo_random_nll"]["items_minus"]])
        summ["pref"][m] = s
    for r in runs:
        for m in r["stage1"]:
            r["stage1"][m].pop("items_mul")
        for m in r["pref"]:
            r["pref"][m].pop("items_minus")
    res = {"what": "Real CPU weight updates on an 81k-parameter TinyLM with verified-only data. Tiny toy skills; "
                   "evidence about data-construction methods, not about large-model intelligence.",
           "config": {"seeds": SEEDS, "S0": S0, "S1": S1, "SP": SP, "mul_hi": MUL_HI, "bs": BS, "quick": QUICK},
           "summary": summ, "runs": runs}
    path = OUT.replace(".json", "_quick.json") if QUICK else OUT
    with open(path, "w") as f:
        json.dump(res, f, indent=1, default=float)
    print(json.dumps(summ, indent=1, default=float))


if __name__ == "__main__":
    main()
