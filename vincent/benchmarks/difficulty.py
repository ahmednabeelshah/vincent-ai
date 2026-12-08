"""Why the difficulty router fails, and a probe-then-escalate replacement, evaluated on held-out tasks.

Diagnosis (``router_diagnosis``): the old router (``engine.router.NeuralRouter`` over the routing
dataset's hand-set difficulty labels) is compared with a majority-class baseline in distribution
(routing test split) and out of distribution (``reasoning_bench``), and we measure how much of the
per-task solve rate the *operator* difficulty label explains at all.

Replacement (``probe_escalate``): draw k=2 samples, compute cheap inference-time features (prompt
length, numbers in the prompt, code task, whether the 2 probes agree, how many probes are usable),
predict P(the 2-probe answer is correct) with an L2 logistic regression (calibrated by construction on
its own training data; ECE reported on held-out data), stop if it clears a threshold, otherwise
escalate to Beta-posterior early stopping with up to 9 samples. Fit + threshold choice use only
training tasks/seeds; evaluation is leave-one-task-out on disjoint seeds. Code tasks use
``code_selection`` in every multi-sample policy so that routing is the only difference.

The solver is ``reasoning_adaptive.SimulatedSolver`` (SIMULATED, hand-set noise). How informative
probe agreement is depends on that noise model; the numbers are policy behaviour, not model results.
"""
from __future__ import annotations

import collections
import math
import re

import numpy as np

from ..engine.reasoning import EFFORT, adaptive_consistency, vote
from ..verifiers import extract_final_answer
from .code_selection import Prober, sample_until_agreement, select
from .reasoning_adaptive import (DIFFICULTY_LABEL, LABEL_TIER, TIER_BY_DIFFICULTY, CheckCache, SimulatedSolver,
                                 build_prompt, train_difficulty_router)
from .reasoning_bench import extract_single_code

PROBES = 2
MAX = 9


# ------------------------------------------------------------------ diagnosis
def router_diagnosis(suite, seeds=(0, 1, 2, 3, 4)) -> dict:
    from ..engine.router import NeuralRouter
    from ..improve.stats import wilson
    from ..routing import dataset as rd
    rows = rd.load()

    def part(name):
        return [r for r in rd.split(rows, name) if r["label"] in ("coding", "pro_code", "reasoning")]

    train, test = part("train"), part("test")
    majority = collections.Counter(r["difficulty"] for r in train).most_common(1)[0][0]
    accs = []
    for seed in seeds:
        router = NeuralRouter(["easy", "medium", "hard"], seed=seed)
        router.fit([r["text"] for r in train], [r["difficulty"] for r in train])
        accs.append(float(np.mean([router.route(r["text"])[0] == r["difficulty"] for r in test])))
    router, _ = train_difficulty_router()
    bench_pred = [router.route(t["question"])[0] for t in suite.tasks]
    bench_true = [DIFFICULTY_LABEL[t["difficulty"]] for t in suite.tasks]
    k_bench = sum(p == y for p, y in zip(bench_pred, bench_true))
    bench_major = collections.Counter(bench_true).most_common(1)[0]
    lens = {d: float(np.mean([len(r["text"].split()) for r in train if r["difficulty"] == d])) for d in ("easy", "medium", "hard")}
    qlen = np.array([len(t["question"].split()) for t in suite.tasks], float)
    qdiff = np.array([t["difficulty"] for t in suite.tasks], float)
    k_test = int(round(np.mean(accs) * len(test)))
    return {
        "train_rows": len(train), "train_label_counts": dict(collections.Counter(r["difficulty"] for r in train)),
        "test_rows": len(test),
        "in_distribution": {"router_accuracy_mean_over_seeds": round(float(np.mean(accs)), 4),
                            "router_wilson95": [round(v, 4) for v in wilson(k_test, len(test))],
                            "majority_class": majority,
                            "majority_accuracy": round(float(np.mean([r["difficulty"] == majority for r in test])), 4)},
        "reasoning_bench": {"router_accuracy": round(k_bench / len(bench_true), 4),
                            "router_wilson95": [round(v, 4) for v in wilson(k_bench, len(bench_true))],
                            "majority_class": bench_major[0],
                            "majority_accuracy": round(bench_major[1] / len(bench_true), 4),
                            "confusion_true_pred": {f"{y}->{p}": c for (y, p), c in
                                                    sorted(collections.Counter(zip(bench_true, bench_pred)).items())}},
        "mean_words_by_label_routing_train": {k: round(v, 1) for k, v in lens.items()},
        "bench_corr_question_words_vs_difficulty": round(float(np.corrcoef(qlen, qdiff)[0, 1]), 4),
    }


def label_explained_variance(suite, profile: str) -> float:
    """R^2 of the operator difficulty label for the simulated per-task logit solve rate (upper bound
    for any difficulty classifier, however accurate)."""
    s = SimulatedSolver(profile, 0)
    z = np.array([math.log(s.p_correct(t) / (1 - s.p_correct(t))) for t in suite.tasks])
    d = np.array([t["difficulty"] for t in suite.tasks])
    resid = sum(((z[d == k] - z[d == k].mean()) ** 2).sum() for k in set(d))
    return float(1 - resid / ((z - z.mean()) ** 2).sum())


# ------------------------------------------------------------------ runs
_NUM = re.compile(r"\d+")


def prompt_features(question: str, domain: str) -> list:
    return [math.log(1 + len(question.split())), math.log(1 + len(_NUM.findall(question))), float(domain == "code")]


def collect(suite, profile: str, seeds, check: CheckCache, prober: Prober) -> list:
    """Nine compressed-prompt samples per (seed, task) with tokens; probes are the first two."""
    runs = []
    for seed in seeds:
        solver = SimulatedSolver(profile, seed)
        for task in suite.tasks:
            prompt = build_prompt(task, True)
            samples = [solver.sample(task, prompt, i) for i in range(MAX)]
            texts = [t for t, _ in samples]
            tokens = [prompt.tokens + t for _, t in samples]
            if task["domain"] == "math":
                keys = [extract_final_answer(t) or "" for t in texts[:PROBES]]
                usable = sum(bool(k) for k in keys)
                agree = float(usable == PROBES and vote(keys)[1] == PROBES)
                probe_answer = texts[0] if agree else None
            else:
                prof = [prober.profile(extract_single_code(t), task) for t in texts[:PROBES]]
                usable = sum(p.valid for p in prof)
                agree = float(usable == PROBES and len({p.signature for p in prof}) == 1)
                probe_answer = texts[select(texts[:PROBES], task, prober)["index"]]
            probe_answer = probe_answer if probe_answer is not None else texts[0]
            runs.append({"seed": seed, "task": task, "texts": texts, "tokens": tokens,
                         "x": prompt_features(task["question"], task["domain"]) + [agree, usable / PROBES],
                         "y": float(check(probe_answer, task).ok)})
    return runs


def _logit_fit(X: np.ndarray, y: np.ndarray, l2: float = 1.0, iters: int = 300) -> np.ndarray:
    """L2 logistic regression by Newton steps (bias unpenalised)."""
    X = np.hstack([np.ones((len(X), 1)), X])
    w = np.zeros(X.shape[1])
    reg = np.eye(X.shape[1]) * l2
    reg[0, 0] = 0
    for _ in range(iters):
        p = 1 / (1 + np.exp(-X @ w))
        g = X.T @ (p - y) + reg @ w
        H = X.T @ (X * (p * (1 - p))[:, None]) + reg + 1e-9 * np.eye(len(w))
        step = np.linalg.solve(H, g)
        w -= step
        if np.abs(step).max() < 1e-8:
            break
    return w


def _predict(w, X):
    X = np.hstack([np.ones((len(X), 1)), np.asarray(X, float)])
    return 1 / (1 + np.exp(-X @ w))


def auc(scores, y) -> float:
    scores, y = np.asarray(scores, float), np.asarray(y, float)
    pos, neg = scores[y == 1], scores[y == 0]
    if not len(pos) or not len(neg):
        return float("nan")
    return float(((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean()))


def ece(p, y, bins: int = 10) -> float:
    p, y = np.asarray(p, float), np.asarray(y, float)
    idx = np.minimum((p * bins).astype(int), bins - 1)
    return float(sum(abs(p[idx == b].mean() - y[idx == b].mean()) * (idx == b).mean() for b in range(bins) if (idx == b).any()))


# ------------------------------------------------------------------ policies on precomputed samples
def _run(run: dict, max_samples: int, check: CheckCache, prober: Prober, stop_at_probe: bool = False) -> dict:
    texts, task = run["texts"], run["task"]
    n = [0]

    def draw():
        n[0] += 1
        return texts[n[0] - 1]

    if max_samples == 1:
        chosen = draw()
    elif stop_at_probe:
        draw(), draw()
        if task["domain"] == "math":
            chosen = texts[0]
        else:
            chosen = texts[select(texts[:PROBES], task, prober)["index"]]
    elif task["domain"] == "math":
        chosen = adaptive_consistency(draw, max_samples)["text"]
    else:
        chosen = sample_until_agreement(draw, task, prober, max_samples)["text"]
    return {"ok": float(check(chosen, task).ok), "tokens": float(sum(run["tokens"][:n[0]])), "samples": n[0]}


def _outcomes(runs, check, prober) -> None:
    """Every policy outcome per run is fold-independent: compute once."""
    for r in runs:
        r["out"] = {"single": _run(r, 1, check, prober), "stop": _run(r, MAX, check, prober, stop_at_probe=True)}
        for tier in ("low", "medium", "high"):
            r["out"][tier] = _run(r, EFFORT[tier]["max_samples"], check, prober)


def _pick_threshold(train_runs, p_train, base_acc, grid=np.linspace(0.5, 0.99, 50), slack=0.005):
    """Lowest-cost threshold whose training accuracy is within ``slack`` of early_stop9's."""
    escalate = [r["out"]["high"] for r in train_runs]
    stop = [r["out"]["stop"] for r in train_runs]
    best = (1.01, None)
    for t in grid:
        use = [(s if (r["x"][3] == 1 and p >= t) else e) for r, p, s, e in zip(train_runs, p_train, stop, escalate)]
        acc = np.mean([u["ok"] for u in use])
        tok = np.mean([u["tokens"] for u in use])
        if acc >= base_acc - slack and (best[1] is None or tok < best[1]):
            best = (float(t), float(tok))
    return best[0]


def evaluate(suite, *, profiles=("sim_strong", "sim_weak"), fit_seeds=(0, 1, 2, 3, 4),
             test_seeds=(5, 6, 7, 8, 9)) -> dict:
    from ..improve.stats import paired_bootstrap, wilson
    check, prober = CheckCache(), Prober()
    router, _ = train_difficulty_router()
    routed = {t["id"]: LABEL_TIER[router.route(t["question"])[0]] for t in suite.tasks}
    out = {"diagnosis": router_diagnosis(suite), "profiles": {}}
    ids = [t["id"] for t in suite.tasks]
    for profile in profiles:
        fit_runs = collect(suite, profile, fit_seeds, check, prober)
        test_runs = collect(suite, profile, test_seeds, check, prober)
        _outcomes(fit_runs + test_runs, check, prober)
        per = collections.defaultdict(lambda: collections.defaultdict(list))
        est = {"prompt_only": ([], []), "prompt_plus_probe": ([], []), "router_label": ([], []), "base_rate": ([], [])}
        thresholds = []
        for held in ids:
            tr = [r for r in fit_runs if r["task"]["id"] != held]
            te = [r for r in test_runs if r["task"]["id"] == held]
            Xtr, ytr = np.array([r["x"] for r in tr]), np.array([r["y"] for r in tr])
            Xte, yte = np.array([r["x"] for r in te]), np.array([r["y"] for r in te])
            w_full, w_prompt = _logit_fit(Xtr, ytr), _logit_fit(Xtr[:, :3], ytr)
            p_tr, p_te = _predict(w_full, Xtr), _predict(w_full, Xte)
            est["prompt_plus_probe"][0].extend(p_te)
            est["prompt_only"][0].extend(_predict(w_prompt, Xte[:, :3]))
            lab_rate = {}
            for r in tr:
                lab_rate.setdefault(routed[r["task"]["id"]], []).append(r["y"])
            est["router_label"][0].extend([np.mean(lab_rate.get(routed[held], ytr))] * len(te))
            est["base_rate"][0].extend([ytr.mean()] * len(te))
            for v in est.values():
                v[1].extend(yte)
            base_acc = np.mean([r["out"]["high"]["ok"] for r in tr])
            t = _pick_threshold(tr, p_tr, base_acc)
            thresholds.append(t)
            for r, p in zip(te, p_te):
                o = r["out"]
                per["single"][held].append(o["single"])
                per["early_stop9"][held].append(o["high"])
                per["router_adaptive"][held].append(o[routed[held]])
                per["oracle_adaptive"][held].append(o[TIER_BY_DIFFICULTY[r["task"]["difficulty"]]])
                per["probe_escalate"][held].append(o["stop"] if (r["x"][3] == 1 and p >= t) else o["high"])
        policies = {}
        for name, by_task in per.items():
            rs = [u for i in ids for u in by_task[i]]
            k, n, tok = sum(u["ok"] for u in rs), len(rs), sum(u["tokens"] for u in rs)
            policies[name] = {"accuracy": round(k / n, 4), "wilson95_pooled": [round(v, 4) for v in wilson(int(k), n)],
                              "tokens_per_task": round(tok / n, 1),
                              "samples_per_task": round(float(np.mean([u["samples"] for u in rs])), 3),
                              "acc_per_1k_tokens": round(k / tok * 1000, 4)}
        cmp_ = {}
        for a, b in (("probe_escalate", "early_stop9"), ("probe_escalate", "router_adaptive"),
                     ("probe_escalate", "single"), ("router_adaptive", "early_stop9"), ("oracle_adaptive", "early_stop9")):
            acc_a = [np.mean([u["ok"] for u in per[a][i]]) for i in ids]
            acc_b = [np.mean([u["ok"] for u in per[b][i]]) for i in ids]
            tok_a = [np.mean([u["tokens"] for u in per[a][i]]) for i in ids]
            tok_b = [np.mean([u["tokens"] for u in per[b][i]]) for i in ids]
            cmp_[f"{a}_vs_{b}"] = {
                "accuracy": {k2: round(v, 4) for k2, v in paired_bootstrap(acc_a, acc_b, seed=4).items()},
                "tokens": {k2: round(v, 1) for k2, v in paired_bootstrap(tok_a, tok_b, seed=5).items()},
                "token_ratio": round(sum(tok_a) / sum(tok_b), 4)}
        rng = np.random.default_rng(7)
        estimators = {}
        n_te = len(est["base_rate"][1])
        boot = [rng.integers(0, n_te, n_te) for _ in range(500)]
        for name, (p, y) in est.items():
            p, y = np.asarray(p), np.asarray(y)
            aucs = [auc(p[b], y[b]) for b in boot]
            estimators[name] = {"auc": round(auc(p, y), 4),
                                "auc95": [round(float(v), 4) for v in np.nanquantile(aucs, [0.025, 0.975])],
                                "brier": round(float(((p - y) ** 2).mean()), 4), "ece": round(ece(p, y), 4)}
        out["profiles"][profile] = {
            "policies": policies, "paired_over_tasks": cmp_, "estimators_heldout": estimators,
            "target": "P(answer from the first 2 probes is correct)", "positive_rate": round(float(np.mean(est["base_rate"][1])), 4),
            "threshold_mean": round(float(np.mean(thresholds)), 4),
            "label_r2_of_solve_logit": round(label_explained_variance(suite, profile), 4)}
    out["protocol"] = {"held_out": "leave-one-task-out; estimator and threshold fit on the other 31 tasks with seeds "
                                    f"{list(fit_seeds)}, evaluated on the held-out task with seeds {list(test_seeds)}",
                       "ci": "paired bootstrap over 32 tasks (2000 resamples); estimator AUC: bootstrap over held-out runs",
                       "code": "every multi-sample policy uses code_selection (generated inputs)"}
    out["sandbox"] = {"executions": prober.executions, "wall_seconds": round(prober.wall, 2)}
    return out


__all__ = ["router_diagnosis", "evaluate", "prompt_features", "auc", "ece"]
