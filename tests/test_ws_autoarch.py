import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import torch

torch.set_num_threads(1)
from vincent.research.autoarch import arch, bo, pareto


def test_branin_hartmann_known_minima():
    assert abs(bo.branin(np.array([(np.pi + 5) / 15, 2.275 / 15])) - bo.BRANIN_MIN) < 1e-3
    assert abs(bo.hartmann3(np.array([0.114614, 0.555649, 0.852547])) - bo.HARTMANN3_MIN) < 1e-3


def test_gp_interpolates_and_ei_properties():
    X = np.random.default_rng(0).random((12, 2))
    y = np.sin(3 * X[:, 0]) + X[:, 1]
    gp = bo.GP().fit(X, y)
    mu, var = gp.predict(X)
    assert np.abs(mu - y).max() < 0.05 and var.max() < 0.05
    _, far = gp.predict(np.array([[5.0, 5.0]]))
    assert far[0] > var.max()
    ei = bo.expected_improvement(np.array([0.0, 1.0]), np.array([0.5, 0.5]), best=0.5)
    assert ei[0] > ei[1] >= 0


def test_optimizers_beat_random_on_branin_and_hartmann():
    for f, opt_val, tol in [(bo.branin, bo.BRANIN_MIN, 0.5), (bo.hartmann3, bo.HARTMANN3_MIN, 0.3)]:
        res = {}
        for name, opt in [("rs", bo.random_search), ("bo", bo.bayes_opt), ("ea", bo.aging_evolution)]:
            res[name] = np.mean([min(opt(f, 2 if f is bo.branin else 3, 40, seed=s)[1]) for s in range(4)])
        assert res["bo"] < res["rs"], (f.__name__, res)
        assert res["bo"] - opt_val < tol, (f.__name__, res)
        assert res["ea"] < res["rs"] + 0.5


def test_nondominated_and_hypervolume():
    P = [[1, 4], [2, 2], [4, 1], [3, 3], [5, 5]]
    fr = pareto.nondominated_sort(P)
    assert sorted(fr[0]) == [0, 1, 2] and fr[1] == [3] and fr[2] == [4]
    assert abs(pareto.hypervolume([[1, 1]], [3, 4]) - 6) < 1e-9
    assert abs(pareto.hypervolume([[1, 4], [2, 2], [4, 1]], [5, 5]) - 11) < 1e-9
    assert abs(pareto.hypervolume([[0, 0, 0], [1, 1, 1]], [2, 2, 2]) - 8) < 1e-9
    assert abs(pareto.hypervolume([[0, 1, 1], [1, 0, 1]], [2, 2, 2]) - 3) < 1e-9
    assert pareto.hypervolume([[3, 3]], [2, 2]) == 0


def test_compute_aware_select():
    assert pareto.compute_aware_select([0.9, 0.88], [1e12, 1e10], lam=0.05) == 1
    assert pareto.compute_aware_select([0.9, 0.5], [1e12, 1e10], lam=0.05) == 0


def test_decode_space_and_cache_resume(tmp_path):
    cfg = arch.decode([0, 0, 0, 0, 0, 0.99])
    assert cfg == dict(d=16, layers=1, heads=1, ff=32, n_experts=0, top_k=1)
    cfg = arch.decode(np.ones(6))
    assert cfg["d"] % cfg["heads"] == 0 and cfg["top_k"] <= cfg["n_experts"]
    assert arch.n_params(cfg) > arch.n_params(arch.decode(np.zeros(6)))
    p = tmp_path / "c.jsonl"
    o = arch.CachedObjective(p, steps=15)
    a = o.record(arch.decode(np.zeros(6)))["acc"]
    assert o.calls == 1 and 0 <= a <= 1
    o2 = arch.CachedObjective(p, steps=15)
    assert o2.record(arch.decode(np.zeros(6)))["acc"] == a and o2.calls == 0


def test_spearman_and_pbt_runs():
    assert arch.spearman([1, 2, 3, 4], [10, 20, 30, 40]) == 1.0
    assert arch.spearman([1, 2, 3, 4], [4, 3, 2, 1]) == -1.0
    r = arch.pbt(arch.decode(np.zeros(6)), pop=2, rounds=2, steps_per_round=5)
    assert len(r["history"]) == 2 and 0 <= r["best"] <= 1
