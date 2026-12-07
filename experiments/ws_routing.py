#!/usr/bin/env python3
"""ws_routing experiment: held-out routing benchmark. Writes docs/results/ws_routing.json.

Run:  nice -n 10 /opt/vvenv/bin/python experiments/ws_routing.py   (~4-5 CPU-minutes, single thread)
Seeds: 0, 1, 2 for every stochastic component; bootstrap B=1000 over test items.
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import numpy as np
import torch

torch.set_num_threads(1)
from vincent.routing import bandit as B, costaware as CA, dataset as D, metrics as M, routers as R

SEEDS = [0, 1, 2]
K = len(D.CLASSES)
T0 = time.time()
out: dict = {"seeds": SEEDS}

rows = D.build()
D.write_jsonl(rows)
tr, dv, te = (D.split(rows, s) for s in ("train", "dev", "test"))
X = lambda rs: [r["text"] for r in rs]
Y = lambda rs: [r["label"] for r in rs]
yte, ytr = R.labels_to_idx(Y(te)), R.labels_to_idx(Y(tr))
diff_te = [r["difficulty"] for r in te]
nonen = np.array([r["lang"] != "en" for r in te])
amb = np.array([r["ambiguous"] for r in te])
orch = np.array([D.CLASSES.index(D.TO_ORCH[c]) for c in D.CLASSES])   # 8-class index -> 6-class (orchestrator) index

# ------------------------------------------------------------------ 1. dataset card + leakage audit
from collections import Counter
rand = rows[:]
random.Random(0).shuffle(rand)
r_tr, r_te = rand[:len(tr)], rand[len(tr) + len(dv):]
from vincent.evalab import build_suite
syn_a, syn_b = [t.prompt for t in build_suite(100, seed=11)], [t.prompt for t in build_suite(60, seed=13)]
out["dataset"] = {
    "n": len(rows), "splits": dict(Counter(r["split"] for r in rows)), "labels": dict(Counter(r["label"] for r in rows)),
    "test_labels": dict(Counter(r["label"] for r in te)), "langs": dict(Counter(r["lang"] for r in rows)),
    "non_english_frac": float(np.mean([r["lang"] != "en" for r in rows])), "ambiguous": int(sum(r["ambiguous"] for r in rows)),
    "difficulty": dict(Counter(r["difficulty"] for r in rows)),
    "clusters": {s: sorted({r["cluster"] for r in rows if r["split"] == s}) for s in ("train", "dev", "test")},
    "overlap_cluster_split_train_vs_test": D.overlap_report(X(tr), X(te)),
    "overlap_random_split_train_vs_test": D.overlap_report(X(r_tr), X(r_te)),
    "overlap_prior_synthetic_templates_seed11_vs_13": D.overlap_report(syn_a, syn_b),
}
print("dataset", out["dataset"]["splits"], f"{time.time() - T0:.0f}s", flush=True)

# ------------------------------------------------------------------ 2. classifiers
def fitcal(m):
    m.fit(X(tr), Y(tr))
    if not isinstance(m, R.RegexRouter):
        m.calibrate(X(dv), Y(dv))
    return m

def report(P, y=yte):
    r = M.classification_report(P, y, K)
    pred = P.argmax(1)
    r["acc_orch6"] = float(np.mean(orch[pred] == orch[y]))
    r["acc_non_english"] = float(np.mean(pred[nonen] == y[nonen]))
    r["acc_english"] = float(np.mean(pred[~nonen] == y[~nonen]))
    r["acc_unambiguous"] = float(np.mean(pred[~amb] == y[~amb]))
    for d in CA.DELTA:
        m = np.array(diff_te) == d
        r[f"acc_{d}"] = float(np.mean(pred[m] == y[m]))
    return r

regex, lr, knn = fitcal(R.RegexRouter()), fitcal(R.LogRegRouter()), fitcal(R.KNNRouter())
probs = {"regex": [regex.proba(X(te))], "logreg": [lr.proba(X(te))], "knn": [knn.proba(X(te))],
         "neural_router": [], "byte_transformer": [], "ensemble": [], "ensemble_lr_tf": []}
models = {"regex": regex, "logreg": lr, "knn": knn}
for s in SEEDS:
    nr = fitcal(R.NeuralRouterAdapter(seed=s))
    tf = fitcal(R.ByteTransformerRouter(seed=s, epochs=20, max_len=160))
    ens = R.EnsembleRouter([lr, knn, nr, tf])
    ens.calibrate(X(dv), Y(dv))
    ens2 = R.EnsembleRouter([lr, tf])
    ens2.calibrate(X(dv), Y(dv))
    for k, m in (("neural_router", nr), ("byte_transformer", tf), ("ensemble", ens), ("ensemble_lr_tf", ens2)):
        probs[k].append(m.proba(X(te)))
        models.setdefault(k, m)
    print("seed", s, f"{time.time() - T0:.0f}s", flush=True)

clf = {}
for k, Ps in probs.items():
    reps = [report(P) for P in Ps]
    agg = {m: {"mean": float(np.mean([r[m] for r in reps])), "std": float(np.std([r[m] for r in reps]))} for m in reps[0]}
    P0 = Ps[0]
    agg["acc_bootstrap_ci_seed0"] = M.bootstrap_ci(lambda i: float(np.mean(P0[i].argmax(1) == yte[i])), len(yte))
    agg["macro_f1_bootstrap_ci_seed0"] = M.bootstrap_ci(lambda i: M.macro_f1(P0[i].argmax(1), yte[i], K), len(yte))
    agg["n_seeds"] = len(Ps)
    clf[k] = agg
out["classifiers_test"] = clf
correct = {k: (Ps[0].argmax(1) == yte).astype(float) for k, Ps in probs.items()}
out["paired_bootstrap_acc"] = {"logreg_minus_regex": M.paired_bootstrap(correct["logreg"], correct["regex"]),
                               "logreg_minus_neural_router": M.paired_bootstrap(correct["logreg"], correct["neural_router"]),
                               "ensemble_minus_logreg": M.paired_bootstrap(correct["ensemble"], correct["logreg"]),
                               "logreg_minus_byte_transformer": M.paired_bootstrap(correct["logreg"], correct["byte_transformer"])}
cm = Counter((D.CLASSES[g], D.CLASSES[p]) for g, p in zip(yte, probs["logreg"][0].argmax(1)) if g != p)
out["logreg_top_confusions"] = {f"{g}->{p}": c for (g, p), c in cm.most_common(8)}
cmr = Counter((D.CLASSES[g], D.CLASSES[p]) for g, p in zip(yte, probs["regex"][0].argmax(1)) if g != p)
out["regex_top_confusions"] = {f"{g}->{p}": c for (g, p), c in cmr.most_common(8)}

# in-distribution inflation check: same LR on a random (cluster-mixing) split
rnd_acc = []
for s in SEEDS:
    rr = rows[:]
    random.Random(100 + s).shuffle(rr)
    a, b = rr[:len(tr)], rr[len(tr) + len(dv):]
    m = R.LogRegRouter().fit(X(a), Y(a))
    rnd_acc.append(float(np.mean(np.array(m.predict(X(b))) == np.array(Y(b)))))
out["logreg_random_split_acc"] = {"mean": float(np.mean(rnd_acc)), "std": float(np.std(rnd_acc)), "per_seed": rnd_acc}

# latency / throughput per decision
out["latency"] = {k: R.time_per_decision(models[k].proba, X(te)[:60]) for k in ("regex", "logreg", "knn", "neural_router", "byte_transformer", "ensemble")}
print("classifiers done", f"{time.time() - T0:.0f}s", flush=True)

# ------------------------------------------------------------------ 3. abstention (selective classification)
def risk_coverage(P, y):
    conf, ok = P.max(1), P.argmax(1) == y
    order = np.argsort(-conf)
    sel_acc = np.cumsum(ok[order]) / np.arange(1, len(y) + 1)
    aurc = float(np.mean(1 - sel_acc))
    pts = {}
    for cov in (1.0, 0.9, 0.8, 0.7, 0.5):
        n = max(1, int(round(cov * len(y))))
        pts[f"{cov:.1f}"] = float(sel_acc[n - 1])
    return {"aurc": aurc, "selective_acc_at_coverage": pts}
out["abstention"] = {k: {"seed_mean_aurc": float(np.mean([risk_coverage(P, yte)["aurc"] for P in probs[k]])),
                         **risk_coverage(probs[k][0], yte)} for k in ("logreg", "knn", "neural_router", "byte_transformer", "ensemble")}

# ------------------------------------------------------------------ 4. multi-stage cascade: regex -> logreg -> ensemble
lat = {k: out["latency"][k]["latency_us_median"] for k in out["latency"]}
ens0 = models["ensemble"]
def st_regex(ts):
    return regex.proba(ts), np.array([regex.margin(t) >= 4 for t in ts], float)
def st_lr(ts):
    P = lr.proba(ts); return P, P.max(1)
def st_ens(ts):
    P = ens0.proba(ts); return P, P.max(1)
casc = []
for k_rx in (True, False):
    for tau in (0.5, 0.7, 0.9):
        stages = ([("regex", st_regex, 1.0)] if k_rx else []) + [("logreg", st_lr, tau), ("ensemble", st_ens, 0.0)]
        P, stage = R.CascadeRouter(stages).route(X(te))
        names = [s[0] for s in stages]
        # latency: every query pays the stages it passed through
        cost_us = np.array([sum(lat[{"regex": "regex", "logreg": "logreg", "ensemble": "ensemble"}[names[j]]] for j in range(st + 1)) for st in stage])
        casc.append({"stages": names, "tau_logreg": tau, "acc": float(np.mean(P.argmax(1) == yte)),
                     "stage_share": {names[j]: float(np.mean(stage == j)) for j in range(len(names))},
                     "mean_latency_us": float(cost_us.mean())})
out["cascade"] = casc

# ------------------------------------------------------------------ 5. cost-aware routing
pool = CA.ModelPool()
prior = CA.difficulty_prior([r["difficulty"] for r in tr])
out["model_pool"] = {"lambda_per_usd": pool.lam, "mu_per_s": pool.mu, "delta": CA.DELTA, "fallback": pool.fallback,
                     "models": {m: {"cost_usd": float(pool.cost[i]), "latency_s": float(pool.lat[i]), "robustness": float(pool.rho[i]),
                                    "success_by_class": dict(zip(D.CLASSES, map(float, pool.S[i])))} for i, m in enumerate(pool.names)}}
U = pool.true_utility(yte, diff_te)
pol = {}
for i, m in enumerate(pool.names):
    pol[f"always_{m}"] = pool.evaluate(np.full(len(yte), i), yte, diff_te)
pol["oracle"] = pool.evaluate(U.argmax(1), yte, diff_te)
onehot = np.eye(K)[yte]
pol["oracle_class_known_difficulty_unknown"] = pool.evaluate(pool.eu_route(onehot, prior), yte, diff_te)
pol["oracle_expert_sets(reference for dynamic_expert_sets regret)"] = pool.evaluate_sets(pool.set_oracle(yte, diff_te), yte, diff_te)
for name in ("regex", "logreg", "neural_router", "ensemble"):
    runs = {"class_route": [], "eu_route": [], "eu_route_escalate_tau0.5": [], "dynamic_expert_sets": []}
    for P in probs[name]:
        runs["class_route"].append(pool.evaluate(pool.class_route(P, prior), yte, diff_te))
        eu = pool.eu_route(P, prior)
        runs["eu_route"].append(pool.evaluate(eu, yte, diff_te))
        runs["eu_route_escalate_tau0.5"].append(pool.evaluate(pool.escalate(eu, P, 0.5), yte, diff_te))
        runs["dynamic_expert_sets"].append(pool.evaluate_sets(pool.dynamic_route(P, prior), yte, diff_te))
    for k, rs in runs.items():
        pol[f"{name}:{k}"] = {m: {"mean": float(np.mean([r[m] for r in rs])), "std": float(np.std([r[m] for r in rs]))}
                              for m in rs[0] if m != "model_share"}
best_fixed = max((k for k in pol if k.startswith("always_")), key=lambda k: pol[k]["utility"])
pol["best_fixed_model"] = best_fixed
out["cost_aware_test"] = pol
ui_eu = pool.per_item_utility(pool.eu_route(probs["logreg"][0], prior), yte, diff_te)
ui_cls = pool.per_item_utility(pool.class_route(probs["logreg"][0], prior), yte, diff_te)
ui_fix = pool.per_item_utility(np.full(len(yte), pool.names.index(best_fixed.replace("always_", ""))), yte, diff_te)
ui_rx = pool.per_item_utility(pool.eu_route(probs["regex"][0], prior), yte, diff_te)
out["cost_aware_paired"] = {"logreg_eu_minus_best_fixed": M.paired_bootstrap(ui_eu, ui_fix),
                            "logreg_eu_minus_logreg_class_route": M.paired_bootstrap(ui_eu, ui_cls),
                            "logreg_eu_minus_regex_eu": M.paired_bootstrap(ui_eu, ui_rx)}
sweep = []
for lam in (0.0, 3.0, 10.0, 30.0, 100.0):
    p2 = CA.ModelPool(lam=lam)
    e = p2.evaluate(p2.eu_route(probs["logreg"][0], prior), yte, diff_te)
    sweep.append({"lambda": lam, "success": e["success"], "cost_usd": e["cost_usd"], "latency_s": e["latency_s"], "regret": e["regret"]})
out["cost_lambda_sweep_logreg_eu"] = sweep
print("cost-aware done", f"{time.time() - T0:.0f}s", flush=True)

# ------------------------------------------------------------------ 6. contextual bandit (online) + learning curve
pool_rows = tr + dv
y_pool = R.labels_to_idx(Y(pool_rows))
d_pool = [r["difficulty"] for r in pool_rows]
# out-of-fold (cluster-grouped) logreg probabilities as bandit context, so training contexts are not over-confident
clusters = sorted({r["cluster"] for r in pool_rows})
oof = np.zeros((len(pool_rows), K))
for f in range(5):
    hold = set(clusters[f::5])
    idx_in = [i for i, r in enumerate(pool_rows) if r["cluster"] not in hold]
    idx_out = [i for i, r in enumerate(pool_rows) if r["cluster"] in hold]
    m = R.LogRegRouter().fit([pool_rows[i]["text"] for i in idx_in], [pool_rows[i]["label"] for i in idx_in])
    m.T = lr.T
    oof[idx_out] = m.proba([pool_rows[i]["text"] for i in idx_out])
phi = lambda P: np.hstack([P, np.ones((len(P), 1))])
Phi_pool, Phi_te = phi(oof), phi(probs["logreg"][0])
Mn = len(pool.names)
T_ROUNDS, EVAL_EVERY = 2000, 100
curves, final = {}, {}
for algo in ("linucb", "lints", "eps_greedy_ridge"):
    cs, fs = [], []
    for s in SEEDS:
        rng = np.random.default_rng(1000 + s)
        ag = B.LinUCB(Mn, Phi_pool.shape[1], alpha=0.5 if algo == "linucb" else 0.0, thompson=algo == "lints", seed=s)
        cum_regret, curve = 0.0, []
        for t in range(1, T_ROUNDS + 1):
            i = int(rng.integers(len(pool_rows)))
            x = Phi_pool[i]
            a = (int(rng.integers(Mn)) if rng.random() < 0.1 else ag.greedy(x[None])[0]) if algo == "eps_greedy_ridge" else ag.choose(x)
            r = pool.sample_reward(a, y_pool[i], d_pool[i], rng)
            ag.update(a, x, r)
            u = pool.true_utility(y_pool[i:i + 1], d_pool[i:i + 1])[0]
            cum_regret += u.max() - u[a]
            if t % EVAL_EVERY == 0:
                ev = pool.evaluate(ag.greedy(Phi_te), yte, diff_te)
                curve.append({"t": t, "test_regret": ev["regret"], "test_utility": ev["utility"], "train_cum_regret": cum_regret})
        cs.append(curve)
        fs.append(curve[-1])
    curves[algo] = [{"t": c[0]["t"], **{k: float(np.mean([cc[j][k] for cc in cs])) for k in ("test_regret", "test_utility", "train_cum_regret")},
                     "test_regret_std": float(np.std([cc[j]["test_regret"] for cc in cs]))} for j, c in enumerate(zip(*cs))]
    final[algo] = {k: {"mean": float(np.mean([f[k] for f in fs])), "std": float(np.std([f[k] for f in fs]))} for k in ("test_regret", "test_utility")}
out["bandit_online"] = {"rounds": T_ROUNDS, "context": "out-of-fold calibrated logreg class probabilities + bias", "final": final,
                        "learning_curve": curves}
print("bandit online done", f"{time.time() - T0:.0f}s", flush=True)

# ------------------------------------------------------------------ 7. offline learning from logged feedback (IPS / DR)
reg_P = regex.proba(X(pool_rows))
off = {"ips_value_est": [], "learned": []}
EPS_LOG, N_LOG = 0.3, 2000
for s in SEEDS:
    rng = np.random.default_rng(2000 + s)
    base = pool.class_route(reg_P, prior)                    # logging policy: regex router + eps-uniform exploration
    I = rng.integers(len(pool_rows), size=N_LOG)
    A = np.array([int(rng.integers(Mn)) if rng.random() < EPS_LOG else base[i] for i in I])
    Pp = np.where(A == base[I], 1 - EPS_LOG + EPS_LOG / Mn, EPS_LOG / Mn)
    Rr = np.array([pool.sample_reward(a, y_pool[i], d_pool[i], rng) for a, i in zip(A, I)])
    Ph = Phi_pool[I]
    th_dm = B.ridge_per_arm(Ph, A, Rr, Mn)
    rhat = Ph @ th_dm.T
    G = B.dr_pseudo_rewards(Ph, A, Rr, Pp, rhat)
    th_dr = np.stack([np.linalg.solve(Ph.T @ Ph + np.eye(Ph.shape[1]), Ph.T @ G[:, k]) for k in range(Mn)])
    th_ips = B.ridge_per_arm(Ph, A, Rr, Mn, w=1 / Pp)
    Utrue = pool.true_utility(y_pool[I], [d_pool[i] for i in I])
    tgt = {"logging_policy": base[I], "eu_route_logreg": pool.eu_route(oof[I], prior), "dr_learned": (Ph @ th_dr.T).argmax(1)}
    off["ips_value_est"].append({k: {**B.ope(v, A, Rr, Pp, rhat), "true": float(Utrue[np.arange(N_LOG), v].mean())} for k, v in tgt.items()})
    off["learned"].append({"logging_policy(regex)": pool.evaluate(pool.class_route(probs["regex"][0], prior), yte, diff_te)["regret"],
                           "direct_method": pool.evaluate((Phi_te @ th_dm.T).argmax(1), yte, diff_te)["regret"],
                           "ips_weighted_ridge": pool.evaluate((Phi_te @ th_ips.T).argmax(1), yte, diff_te)["regret"],
                           "doubly_robust": pool.evaluate((Phi_te @ th_dr.T).argmax(1), yte, diff_te)["regret"]})
out["bandit_offline"] = {
    "n_logged": N_LOG, "logging_epsilon": EPS_LOG,
    "test_regret": {k: {"mean": float(np.mean([o[k] for o in off["learned"]])), "std": float(np.std([o[k] for o in off["learned"]]))} for k in off["learned"][0]},
    "ope_abs_error_vs_true": {pk: {est: {"mean": float(np.mean([abs(o[pk][est] - o[pk]["true"]) for o in off["ips_value_est"]])),
                                         "std": float(np.std([abs(o[pk][est] - o[pk]["true"]) for o in off["ips_value_est"]]))}
                                   for est in ("ips", "snips", "dr", "dm")} for pk in off["ips_value_est"][0]},
}

# ------------------------------------------------------------------ 8. self-improvement from label feedback (NeuralRouter.update)
si = []
for s in SEEDS:
    order = list(range(len(pool_rows)))
    random.Random(300 + s).shuffle(order)
    seed_n = 40
    nr = R.NeuralRouterAdapter(seed=s)
    nr.fit([pool_rows[i]["text"] for i in order[:seed_n]], [pool_rows[i]["label"] for i in order[:seed_n]])
    curve = [{"n_feedback": 0, "test_acc": float(np.mean(nr.proba(X(te)).argmax(1) == yte))}]
    for j, i in enumerate(order[seed_n:], 1):
        for _ in range(3):
            nr.nr.update(pool_rows[i]["text"], pool_rows[i]["label"], lr=3e-3)
        if j % 40 == 0 or j == len(order) - seed_n:
            curve.append({"n_feedback": j, "test_acc": float(np.mean(nr.proba(X(te)).argmax(1) == yte))})
    si.append(curve)
out["self_improvement_label_feedback"] = {"seed_examples": 40, "updates_per_feedback": 3,
    "curve": [{"n_feedback": c[0]["n_feedback"], "test_acc_mean": float(np.mean([x["test_acc"] for x in c])),
               "test_acc_std": float(np.std([x["test_acc"] for x in c]))} for c in zip(*si)]}

out["wall_seconds"] = round(time.time() - T0, 1)
dst = ROOT / "docs" / "results" / "ws_routing.json"
dst.write_text(json.dumps(out, indent=1, ensure_ascii=False))
print("wrote", dst, out["wall_seconds"], "s")
