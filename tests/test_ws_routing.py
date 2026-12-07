"""Fast deterministic tests for ws_routing (dataset integrity, routers, cost-aware routing, bandits)."""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import pytest
import torch

torch.set_num_threads(1)
from vincent.routing import bandit as B, costaware as CA, dataset as D, metrics as M, routers as R


@pytest.fixture(scope="module")
def rows():
    return D.load()


def test_dataset_size_labels_and_committed_file_matches_sources(rows):
    assert len(rows) >= 400
    assert set(r["label"] for r in rows) == set(D.CLASSES)
    assert all(r["difficulty"] in D.DIFFICULTIES for r in rows)
    assert all((r["alt_label"] is None) != r["ambiguous"] for r in rows)
    built = D.build()
    assert [(r["id"], r["label"], r["split"], r["text"]) for r in built] == [(r["id"], r["label"], r["split"], r["text"]) for r in rows]
    assert len({r["text"] for r in rows}) == len(rows)                    # no exact duplicates
    assert sum(r["lang"] != "en" for r in rows) >= 50


def test_splits_are_cluster_disjoint_and_low_overlap(rows):
    cl = {s: {r["cluster"] for r in rows if r["split"] == s} for s in ("train", "dev", "test")}
    assert not (cl["train"] & cl["test"]) and not (cl["train"] & cl["dev"]) and not (cl["dev"] & cl["test"])
    for s in ("dev", "test"):                                              # every class present in every split
        assert {r["label"] for r in rows if r["split"] == s} == set(D.CLASSES)
    tr, te = [r["text"] for r in D.split(rows, "train")], [r["text"] for r in D.split(rows, "test")]
    rep = D.overlap_report(tr, te)
    assert rep["near_dup_frac"] == 0.0 and rep["word3_frac_seen_mean"] < 0.1


def test_overlap_report_detects_templates():
    tpl = [f"Compute {a} + {b}. Show steps then 'Final answer'." for a in range(10) for b in range(3)]
    rep = D.overlap_report(tpl[:20], tpl[20:])
    assert rep["near_dup_frac"] > 0.9


def test_tfidf_is_l2_normalised_and_handles_non_latin():
    f = R.CharTfidf().fit(["hello world", "بریانی اور پلاؤ", "为什么月亮"])
    X = f.transform(["hello", "پلاؤ", "月亮", "zzz"])
    n = np.sqrt(np.asarray(X.multiply(X).sum(1)).ravel())
    assert np.allclose(n[:3], 1.0) and n[3] == 0.0


def test_logreg_and_knn_learn_separable_toy():
    texts = ["write python code for a sort function", "fix this javascript bug", "translate this into french please",
             "how do you say hello in spanish", "write a poem about the sea", "compose a haiku about rain"] * 3
    labels = ["coding", "coding", "multilingual", "multilingual", "creative", "creative"] * 3
    for m in (R.LogRegRouter(), R.KNNRouter(k=3)):
        m.fit(texts, labels)
        assert m.predict(["debug my python code", "translate to spanish", "write a poem about stars"]) == ["coding", "multilingual", "creative"]
        P = m.proba(["anything"])
        assert P.shape == (1, len(D.CLASSES)) and abs(P.sum() - 1) < 1e-6


def test_regex_router_wraps_orchestrator():
    import orchestrator
    rx = R.RegexRouter()
    for t in ("summarize this article in 3 bullets", "hi", "write a python function to sort a list"):
        assert rx.predict([t])[0] == orchestrator.classify_intent(t)
    assert rx.margin("hi") == 0.0


def test_temperature_scaling_reduces_nll_of_overconfident_router():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 4, 400)
    P = np.full((400, 4), 0.01)
    pred = np.where(rng.random(400) < 0.6, y, rng.integers(0, 4, 400))   # 60% accurate, 97% confident
    P[np.arange(400), pred] = 0.97
    T = R.fit_temperature(P, y)
    assert T > 1.5 and M.nll(R.apply_temperature(P, T), y) < M.nll(P, y)


def test_metrics_and_bootstrap():
    y = np.array([0, 1, 2, 0, 1, 2])
    assert M.macro_f1(y, y, 3) == 1.0 and M.accuracy(np.array([0, 0, 0, 0, 0, 0]), y) == 0.5
    ci = M.bootstrap_ci(lambda i: float(np.mean(y[i] == y[i])), len(y), B=50)
    assert ci["lo"] == ci["hi"] == 1.0
    pb = M.paired_bootstrap([1] * 50, [0] * 50, B=100)
    assert pb["significant"] and pb["diff"] == 1.0


def test_cascade_routes_confident_queries_at_first_stage():
    s1 = lambda ts: (np.eye(len(D.CLASSES))[[0] * len(ts)], np.array([1.0 if t == "easy" else 0.1 for t in ts]))
    s2 = lambda ts: (np.eye(len(D.CLASSES))[[1] * len(ts)], np.ones(len(ts)))
    P, stage = R.CascadeRouter([("a", s1, 0.5), ("b", s2, 0.0)]).route(["easy", "hard", "easy"])
    assert list(stage) == [0, 1, 0] and list(P.argmax(1)) == [0, 1, 0]


def test_cost_aware_oracle_dominates_and_eu_uses_uncertainty():
    pool = CA.ModelPool()
    prior = {"easy": 0.0, "medium": 1.0, "hard": 0.0}   # matches the true difficulty => EU objective == true utility
    y = np.arange(len(D.CLASSES))
    diff = ["medium"] * len(y)
    U = pool.true_utility(y, diff)
    oracle = pool.evaluate(U.argmax(1), y, diff)
    assert oracle["regret"] == pytest.approx(0.0)
    for i in range(len(pool.names)):
        assert pool.evaluate(np.full(len(y), i), y, diff)["utility"] <= oracle["utility"] + 1e-12
    # perfect one-hot posterior: EU routing never worse than hard class routing
    onehot = np.eye(len(D.CLASSES))[y]
    assert pool.evaluate(pool.eu_route(onehot, prior), y, diff)["utility"] >= pool.evaluate(pool.class_route(onehot, prior), y, diff)["utility"] - 1e-9
    # uniform posterior -> escalation to fallback below tau
    flat = np.full((len(y), len(D.CLASSES)), 1 / len(D.CLASSES))
    esc = pool.escalate(pool.eu_route(flat, prior), flat, tau=0.5)
    assert set(esc) == {pool.names.index(pool.fallback)}
    sets = pool.dynamic_route(onehot, prior)
    assert pool.evaluate_sets(sets, y, diff)["utility"] >= pool.evaluate(pool.eu_route(onehot, prior), y, diff)["utility"] - 1e-9


def test_linucb_learns_best_arm_and_sherman_morrison_matches_inverse():
    rng = np.random.default_rng(0)
    ag = B.LinUCB(3, 2, alpha=0.3)
    true = np.array([[0.2, 0.0], [0.0, 0.8], [0.5, 0.1]])
    for _ in range(600):
        x = np.array([rng.random(), 1.0])
        a = ag.choose(x)
        ag.update(a, x, float(true[a] @ x + 0.05 * rng.normal()))
    assert np.allclose(ag.Ainv[1], np.linalg.inv(ag.A[1]), atol=1e-6)
    assert ag.greedy(np.array([[0.5, 1.0]]))[0] == 1


def test_off_policy_estimators_unbiased_on_simple_problem():
    rng = np.random.default_rng(1)
    n, arms = 20000, 3
    mean = np.array([0.2, 0.5, 0.8])
    a = rng.integers(0, arms, n)
    p = np.full(n, 1 / arms)
    r = (rng.random(n) < mean[a]).astype(float)
    target = np.full(n, 2)
    est = B.ope(target, a, r, p, np.zeros((n, arms)))
    assert abs(est["ips"] - 0.8) < 0.03 and abs(est["snips"] - 0.8) < 0.02 and abs(est["dr"] - 0.8) < 0.03
    G = B.dr_pseudo_rewards(np.ones((n, 1)), a, r, p, np.zeros((n, arms)))
    assert np.allclose(G.mean(0), mean, atol=0.03)
