import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import random

import torch

torch.set_num_threads(1)
from vincent.reasoning import arith as A, core as K, countdown as C, reward as R, search as S

D = C.CountdownDomain()
V = C.CountdownVerifier(D)
PROBS = C.split_pool(0, 8)[1]
POL = C.SimCountdownPolicy()


def run(fn, budget=48, seed=0, **kw):
    ok = 0
    for i, p in enumerate(PROBS):
        c = K.Ctx(D, POL, K.verifier_value(V, D), V, budget=budget, seed=seed + i, **kw)
        r = fn(c, p)
        assert r.gens <= budget
        ok += bool(r.verified)
    return ok


def test_domain_exact():
    p = C.CDProblem((4, 6, 8, 2))
    assert C.solvable(tuple(sorted(p.nums)), 24)
    assert D.correct(p, ("8*4=32",)) is False
    sol = C.random_solution(p, random.Random(0))
    assert D.correct(p, sol) and V.check_final(p, sol)
    assert V.check_step(p, ("2+4=7",)) is False


def test_all_algorithms_respect_budget_and_run():
    for fn in [lambda c, p: S.best_of_n(c, p, 99), lambda c, p: S.self_consistency(c, p, 99, tau=0.9),
               lambda c, p: S.beam_search(c, p), lambda c, p: S.tot_bfs(c, p), lambda c, p: S.tot_dfs(c, p),
               lambda c, p: S.graph_of_thoughts(c, p), lambda c, p: S.mcts(c, p, variant="uct"),
               lambda c, p: S.mcts(c, p, variant="puct"), lambda c, p: S.backtracking_search(c, p),
               lambda c, p: S.uncertainty_stepwise(c, p)]:
        run(fn, budget=30)


def test_more_budget_helps_best_of_n_and_dfs():
    f = lambda c, p: S.best_of_n(c, p, 999)
    assert run(f, 150) >= run(f, 6)
    assert run(lambda c, p: S.tot_dfs(c, p), 150) >= 1


def test_beta_posterior_and_early_stop():
    assert S.beta_gt_half(5, 5) > 0.95 and S.beta_gt_half(0, 5) < 0.05
    ap, av, ad = A.NoisyArithPolicy(q_easy=0, q_hard=0, p_main=0.99), A.ArithVerifier(), A.ArithDomain()
    p = A.make_problem(3, random.Random(1))
    c = K.Ctx(ad, ap, None, av, budget=200, final_check=False)
    r = S.self_consistency(c, p, 50, tau=0.9)
    assert r.info["samples"] < 50 and ad.correct(p, r.steps)


def test_decompose_with_step_verifier_is_correct():
    ad, av = A.ArithDomain(), A.ArithVerifier()
    pol = A.NoisyArithPolicy(seed=3)
    rng = random.Random(0)
    for _ in range(5):
        p = A.make_problem(4, rng)
        c = K.Ctx(ad, pol, None, av, budget=500, final_check=False)
        r = A.decompose_solve(c, p, per_goal=12)
        assert ad.correct(p, r.steps)


def test_prm_training_learns_signal_and_auc():
    assert R.auc([0.9, 0.8, 0.1], [1, 1, 0]) == 1.0
    ad = A.ArithDomain()
    pol = A.NoisyArithPolicy(q_easy=0.3, q_hard=0.3)
    rng = random.Random(0)
    tr = [A.make_problem(3, rng) for _ in range(60)]
    ex, cost = R.math_shepherd_examples(ad, pol, ad.correct, tr, 2, 3, 0)
    assert cost > 0 and all(0 <= y <= 1 for _, _, y in ex)
    m = R.RewardModel(ad)
    h = m.fit(ex, epochs=12)
    assert h[-1] < h[0]


def test_adaptive_depth_stops_early():
    c = K.Ctx(D, POL, K.verifier_value(V, D), V, budget=200, seed=1)
    stages = [("bon", lambda c, p: S.best_of_n(c, p, 4)), ("dfs", lambda c, p: S.tot_dfs(c, p))]
    r = S.adaptive_depth(c, PROBS[0], stages, tau=0.8)
    assert r.info["stages"][0] == "bon"
