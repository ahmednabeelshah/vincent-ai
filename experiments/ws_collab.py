#!/usr/bin/env python3
"""ws_collab experiments: collaborative learning vs independently trained baselines at equal compute.

Tiny byte-level arithmetic LMs (81k-param peers, 0.29M-param "large"), 3 seeds, data-scarce (250 train pairs/op) and
data-rich (1481 pairs/op) regimes, held-out disjoint test pairs (200/op). Mechanics evidence only.
Run:  nice -n 10 python experiments/ws_collab.py [online bidi spec grad corr]   -> docs/results/ws_collab.json
Sections can be run separately; results are merged into the JSON.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import copy  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import torch  # noqa: E402

torch.set_num_threads(1)
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from vincent.research.collab import common as C, correction, gradients as G, online as O, specialists as S  # noqa: E402
from vincent.research.collab.stats import compare, mean_std  # noqa: E402

OUT = ROOT / "docs" / "results" / "ws_collab.json"
SEEDS = (0, 1, 2)
REGIMES = (C.SCARCE, C.RICH)
BS = 32


def _acc(items):
    return sum(items) / len(items)


def _report(arms: dict, base: str, extra_pairs=()) -> dict:
    """arms[name] = list over seeds of per-item scores. Each arm compared with `base` (and extra (cand, base) pairs)."""
    out = {"acc": {k: mean_std([_acc(x) for x in v]) for k, v in arms.items()}, "vs_baseline": {}}
    for k in arms:
        if k != base:
            out["vs_baseline"][f"{k} vs {base}"] = compare(arms[k], arms[base])
    for c, b in extra_pairs:
        out["vs_baseline"][f"{c} vs {b}"] = compare(arms[c], arms[b])
    return out


# ---------------------------------------------------------------- 1. DML alternatives: ONE / KDCL / tempered-asym DML
def sec_online(steps=400):
    res = {}
    for rg in REGIMES:
        arms = {k: [] for k in ("independent", "dml", "dml_T2_asym", "kdcl_minlogit", "one_branch",
                                "ens_independent", "ens_kdcl", "ens_one_gated")}
        for seed in SEEDS:
            train, test = C.split("+", rg.hi, rg.n_train, seed)
            bf = C.sampler(train, BS, seed)
            mk = lambda: [C.fresh(100 * seed + k) for k in range(2)]  # noqa: E731
            ind = mk()
            C.fit(C.all_params(ind), C.sft_step(ind, [bf, bf]), steps)
            arms["independent"].append(C.group_items(ind, test))
            arms["ens_independent"].append(C.item_correct(C.Ensemble(ind), test))
            d = mk()
            C.fit(C.all_params(d), lambda s: O.dml_loss(d, *bf(s)), steps)
            arms["dml"].append(C.group_items(d, test))
            a = mk()
            C.fit(C.all_params(a), lambda s: O.dml_asym_loss(a, *bf(s), T=2.0, progress=s / steps), steps)
            arms["dml_T2_asym"].append(C.group_items(a, test))
            kc = mk()
            C.fit(C.all_params(kc), lambda s: O.kdcl_loss(kc, *bf(s), T=2.0, mode="minlogit"), steps)
            arms["kdcl_minlogit"].append(C.group_items(kc, test))
            arms["ens_kdcl"].append(C.item_correct(C.Ensemble(kc), test))
            # ONE: 1 shared block + 3 branch blocks = 4 blocks ~ the compute of 2 independent 2-block peers
            one = O.ONEModel(C.fresh(100 * seed), m=3, split=1, seed=seed)
            C.fit(list(one.parameters()), lambda s: O.one_loss(one, *bf(s), T=2.0), steps)
            arms["one_branch"].append(C.group_items([one.export_branch(i) for i in range(3)], test))
            arms["ens_one_gated"].append(C.item_correct(O.ONEEnsemble(one).eval(), test))
            print(rg.name, seed, {k: round(_acc(v[-1]), 3) for k, v in arms.items()}, flush=True)
        res[rg.name] = _report({k: v for k, v in arms.items()}, "independent",
                               [("ens_kdcl", "ens_independent"), ("ens_one_gated", "ens_independent")])
        for k in ("ens_independent", "ens_kdcl", "ens_one_gated"):
            res[rg.name]["vs_baseline"].pop(f"{k} vs independent", None)
    return {"setup": f"op '+', 2 peers (ONE: 3 branches sharing block 0), {steps} steps, bs {BS}, lr 3e-3 cosine", **res}


# ---------------------------------------------------------------- 2. bidirectional large <-> small
def sec_bidi(steps=300):
    res = {}
    for rg in REGIMES:
        arms = {k: [] for k in ("small_indep", "small_online_kd", "small_bidi", "small_offline_kd",
                                "large_indep", "large_online_kd", "large_bidi")}
        for seed in SEEDS:
            train, test = C.split("+", rg.hi, rg.n_train, seed)
            bf = C.sampler(train, BS, seed)
            mk = lambda: (C.fresh(100 * seed + 50, **C.LARGE), C.fresh(100 * seed + 51))  # noqa: E731
            L, Sm = mk()
            C.fit(C.all_params([L, Sm]), C.sft_step([L, Sm], [bf, bf]), steps)
            arms["large_indep"].append(C.item_correct(L, test))
            arms["small_indep"].append(C.item_correct(Sm, test))
            for tag, beta in (("online_kd", 0.0), ("bidi", 0.2)):
                L2, S2 = mk()
                C.fit(C.all_params([L2, S2]), lambda s: O.bidirectional_loss(L2, S2, *bf(s), alpha=1.0, beta=beta, T=2.0)[0], steps)
                arms[f"large_{tag}"].append(C.item_correct(L2, test))
                arms[f"small_{tag}"].append(C.item_correct(S2, test))
            S3 = mk()[1]     # offline: frozen trained large teacher; total compute = same L steps + same S steps
            L.eval()
            C.fit(list(S3.parameters()), lambda s: O.kd_from_frozen(L, S3, *bf(s), alpha=1.0, T=2.0), steps)
            arms["small_offline_kd"].append(C.item_correct(S3, test))
            print(rg.name, seed, {k: round(_acc(v[-1]), 3) for k, v in arms.items()}, flush=True)
        rep = _report(arms, "small_indep", [("large_online_kd", "large_indep"), ("large_bidi", "large_indep"),
                                             ("small_bidi", "small_online_kd")])
        for k in ("large_indep", "large_online_kd", "large_bidi"):
            rep["vs_baseline"].pop(f"{k} vs small_indep", None)
        res[rg.name] = rep
    return {"setup": f"op '+', large 0.29M (d96,L3) + small 81k (d64,L2), {steps} steps each, alpha=1, beta=0.2, T=2", **res}


# ---------------------------------------------------------------- 3+4. specialists -> generalist; FedAvg trunk sharing
OPS = "+-*"


def sec_spec(steps=250, fed_period=10):
    res = {}
    for rg in REGIMES:
        arms = {k: [] for k in ("gen_direct_eq_steps", "gen_direct_eq_compute", "gen_offline_kd", "gen_online_kd",
                                "spec_independent", "spec_fedavg_trunk", "spec_shared_trunk_p1")}
        for seed in SEEDS:
            data = {op: C.split(op, rg.hi, rg.n_train, seed) for op in OPS}
            tests = [x for op in OPS for x in data[op][1]]
            bfs = {op: C.sampler(data[op][0], BS, seed) for op in OPS}
            gbfs = {op: C.sampler(data[op][0], BS // 3 + 1, seed + 7) for op in OPS}
            mixed = S.routed_batches(gbfs, OPS)
            mkspec = lambda off: [C.fresh(100 * seed + off + i) for i in range(3)]  # noqa: E731

            def spec_items(ms):
                return [x for m, op in zip(ms, OPS) for x in C.item_correct(m, data[op][1])]
            specs = mkspec(0)
            C.fit(C.all_params(specs), C.sft_step(specs, [bfs[o] for o in OPS]), steps)
            arms["spec_independent"].append(spec_items(specs))
            for tag, period in (("spec_fedavg_trunk", fed_period), ("spec_shared_trunk_p1", 1)):
                fs = mkspec(0)          # same init as independent specialists
                avg = S.TrunkAverager(fs, period)
                avg.average()           # FedAvg starts from a common trunk
                C.fit(C.all_params(fs), C.sft_step(fs, [bfs[o] for o in OPS]), steps, after_step=avg.maybe)
                arms[tag].append(spec_items(fs))
            for tag, n in (("gen_direct_eq_steps", steps), ("gen_direct_eq_compute", 4 * steps)):
                g = C.fresh(100 * seed + 9)
                C.fit(list(g.parameters()), C.sft_step([g], [mixed]), n)
                arms[tag].append(C.item_correct(g, tests))
            for s in specs:
                s.eval()
            g = C.fresh(100 * seed + 9)
            C.fit(list(g.parameters()), lambda s: S.kd_generalist_loss(specs, g, *mixed(s)), steps)
            arms["gen_offline_kd"].append(C.item_correct(g, tests))
            sp2, g2 = mkspec(0), C.fresh(100 * seed + 9)

            def online(s):
                loss = C.sft_step(sp2, [bfs[o] for o in OPS])(s)
                return loss + S.kd_generalist_loss(sp2, g2, *mixed(s))
            C.fit(C.all_params(sp2 + [g2]), online, steps)
            arms["gen_online_kd"].append(C.item_correct(g2, tests))
            print(rg.name, seed, {k: round(_acc(v[-1]), 3) for k, v in arms.items()}, flush=True)
        rep = _report(arms, "gen_direct_eq_compute", [("gen_offline_kd", "gen_direct_eq_steps"), ("gen_online_kd", "gen_direct_eq_steps"),
                                                       ("spec_fedavg_trunk", "spec_independent"), ("spec_shared_trunk_p1", "spec_independent")])
        for k in ("spec_independent", "spec_fedavg_trunk", "spec_shared_trunk_p1"):
            rep["vs_baseline"].pop(f"{k} vs gen_direct_eq_compute", None)
        res[rg.name] = rep
    return {"setup": f"ops + - *, 3 specialists x {steps} steps (bs {BS}); generalist {steps} steps on 3x{BS // 3 + 1} routed batches; "
                     f"eq_compute generalist = {4 * steps} steps (= 3 specialists + 1 distillation run); FedAvg period {fed_period}; "
                     "label-agreement multi-teacher KD (tau 0.3, T 1, +CE)", **res}


# ---------------------------------------------------------------- 5. gradient surgery / consensus
def sec_grad(steps=300):
    res = {}
    for rg in REGIMES:
        arms = {k: [] for k in ("mean_task_grads", "pcgrad_tasks", "and_mask_tasks", "and_mask_peer_shards")}
        conflicts = []
        for seed in SEEDS:
            data = {op: C.split(op, rg.hi, rg.n_train, seed) for op in OPS}
            tests = [x for op in OPS for x in data[op][1]]
            gbfs = {op: C.sampler(data[op][0], BS // 3 + 1, seed + 7) for op in OPS}
            mixed = S.routed_batches(gbfs, OPS)
            for arm in arms:
                g = C.fresh(100 * seed + 9)
                params = list(g.parameters())

                def task_losses(s):
                    out = []
                    for op in OPS:
                        ids, mask = gbfs[op](s)
                        out.append(C.masked_mean(C.ce_tokens(g(ids)[:, :-1], ids, mask), mask[:, 1:]))
                    return out

                def shard_losses(s):
                    ids, mask = mixed(s)
                    perm = torch.randperm(ids.shape[0], generator=torch.Generator().manual_seed(s))
                    return [C.masked_mean(C.ce_tokens(g(ids[i])[:, :-1], ids[i], mask[i]), mask[i][:, 1:]) for i in perm.chunk(3)]
                log = [] if arm == "mean_task_grads" else None
                method = {"mean_task_grads": "mean", "pcgrad_tasks": "pcgrad"}.get(arm, "and_mask")
                fn = shard_losses if arm == "and_mask_peer_shards" else task_losses
                C.fit(params, G.combined_step(params, fn, method, seed=seed, tau=1.0, log=log), steps, manual_grads=True)
                if log is not None:
                    conflicts.append(sum(log) / len(log))
                arms[arm].append(C.item_correct(g, tests))
            print(rg.name, seed, {k: round(_acc(v[-1]), 3) for k, v in arms.items()}, flush=True)
        rep = _report(arms, "mean_task_grads")
        rep["task_gradient_conflict_rate"] = mean_std(conflicts)
        res[rg.name] = rep
    return {"setup": f"generalist on + - *, {steps} steps, 3 sources x {BS // 3 + 1} examples per step; AND-mask tau=1 (unanimous sign)", **res}


# ---------------------------------------------------------------- 6. cross-model error correction, 3 rounds
def sec_corr(init_steps=400, ft_steps=100, rounds=3, pool_n=600):
    rg = C.SCARCE
    arms = ("plain_sft", "collab_verifier", "self_verifier", "collab_consensus", "self_consensus")
    per = {a: [] for a in arms}
    traj = {a: [] for a in arms}
    for seed in SEEDS:
        labeled, test = C.split("+", rg.hi, rg.n_train, seed)
        lab = set(labeled)
        pool_all, _ = C.split("+", rg.hi, None, seed)
        pool = [p for p, a in pool_all if (p, a) not in lab][:pool_n]
        base = [C.fresh(100 * seed + k) for k in range(3)]
        bf = C.sampler(labeled, BS, seed)
        C.fit(C.all_params(base), C.sft_step(base, [bf] * 3), init_steps)

        def ft(m, data, s):
            C.fit(list(m.parameters()), C.sft_step([m], [C.sampler(data, BS, s)]), ft_steps, lr=1e-3, warmup=10)
        for arm in arms:
            peers = copy.deepcopy(base)
            mode = None if arm == "plain_sft" else arm.split("_")[1]
            out = correction.run_rounds(peers, labeled, pool, test, ft, C.item_correct, mode, arm.startswith("collab"),
                                        rounds=rounds, n=4, seed=seed)
            per[arm].append(out["rounds"][-1]["items"])
            traj[arm].append([{k: v for k, v in h.items() if k != "items"} for h in out["rounds"]])
        print("corr", seed, {a: [round(h["acc"], 3) for h in traj[a][-1]] for a in arms}, flush=True)
    rep = _report(per, "plain_sft", [("collab_verifier", "self_verifier"), ("collab_consensus", "self_consensus")])
    rep["per_round_acc"] = {a: [mean_std([t[r]["acc"] for t in traj[a]]) for r in range(rounds + 1)] for a in arms}
    rep["per_round_stats"] = traj
    return {"setup": f"scarce '+' ({rg.n_train} labeled), {pool_n} unlabeled prompts, 3 peers x {init_steps} init steps, "
                     f"{rounds} rounds x {ft_steps} fine-tune steps/peer (lr 1e-3), n=4 samples/peer (self: 12), T=0.8", "scarce": rep}


SECTIONS = {"online": sec_online, "bidi": sec_bidi, "spec": sec_spec, "grad": sec_grad, "corr": sec_corr}


def main(names):
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    res["_meta"] = {"seeds": list(SEEDS), "regimes": {r.name: {"hi": r.hi, "n_train_per_op": r.n_train or 1481} for r in REGIMES},
                    "test_per_op": 200, "peer_params": C.fresh(0).n_params(), "large_params": C.fresh(0, **C.LARGE).n_params(),
                    "significance": "significant iff Welch p<0.05 on seed means AND paired item-level bootstrap 95% CI excludes 0"}
    for n in names:
        t0 = time.process_time()
        res[n] = SECTIONS[n]()
        res[n]["cpu_seconds"] = round(time.process_time() - t0, 1)
        print(n, "cpu", res[n]["cpu_seconds"], flush=True)
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:] or list(SECTIONS))
