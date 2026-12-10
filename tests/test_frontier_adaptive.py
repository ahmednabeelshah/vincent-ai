"""Workstream 1: adaptive reasoning controller, calibration metrics and cross-problem allocation."""
import random

import numpy as np
import pytest

from vincent.reasoning import adaptive as AD, arith as A, calibration as CAL, core as K, countdown as C, search as S

D = A.ArithDomain()


def step_truth(p, s):
    return bool(A.ArithVerifier().check_step(p, s))


def final_truth(p, s):
    return D.correct(p, s)


def probs(n, seed=0):
    rng = random.Random(seed)
    return [A.make_problem(5, rng) for _ in range(n)]


def ctx(pol, i):
    return K.Ctx(D, pol, None, None, budget=10 ** 9, seed=i, step_check=False, final_check=False)


def test_noisy_verifier_operating_point_and_determinism():
    v = AD.NoisyVerifier(step_truth, final_truth, tpr=0.9, tnr=0.7, seed=3)
    rng = random.Random(0)
    acc_t = acc_f = n_t = n_f = 0
    for i in range(3000):
        a, b = rng.randint(2, 30), rng.randint(2, 30)
        p = A.ArithProblem(f"({a}+{b})", a + b)
        good, bad = (f"{a}+{b}={a + b}",), (f"{a}+{b}={a + b + 1}",)
        acc_t += v.check_step(p, good)
        acc_f += not v.check_step(p, bad)
        n_t += 1
        n_f += 1
        assert v.check_step(p, good, 0) == v.check_step(p, good, 0)        # same view, same verdict
    assert abs(acc_t / n_t - 0.9) < 0.03 and abs(acc_f / n_f - 0.7) < 0.03
    with pytest.raises(ValueError):
        AD.NoisyVerifier(step_truth, tpr=0.4)


def test_correlated_verifier_errors_survive_extra_views():
    v = AD.NoisyVerifier(step_truth, tpr=0.95, tnr=0.95, sys_err=1.0, seed=0)
    p = A.ArithProblem("(2+3)", 5)
    assert not any(v.check_step(p, ("2+3=5",), view) for view in range(5))


@pytest.mark.parametrize("budget", [12, 24, 48])
def test_controller_respects_budget_and_is_anytime(budget):
    pol = A.NoisyArithPolicy(seed=1)
    for i, p in enumerate(probs(15, 1)):
        v = AD.NoisyVerifier(step_truth, final_truth, seed=i)
        r = AD.adaptive_reason(ctx(pol, i), p, AD.AdaptiveConfig(max_compute=budget), v)
        assert r.compute <= budget
        assert r.compute == r.gens + r.verifier_calls
        if budget >= 24:
            assert r.answer is not None           # the cheap first pass always fits
        assert 0.0 <= r.confidence <= 1.0
        assert len(r.features) == len(AD.FEATURES)


def test_resumable_advance_matches_compute_and_stops_when_confident():
    pol = A.NoisyArithPolicy(seed=2)
    p = probs(1, 2)[0]
    v = AD.NoisyVerifier(step_truth, final_truth, seed=0)
    r = AD.AdaptiveReasoner(ctx(pol, 0), p, AD.AdaptiveConfig(max_compute=60, target=0.0), v)
    r.advance(30)
    assert r.done and r.stopped == "confident" and r.compute <= 30
    r2 = AD.AdaptiveReasoner(ctx(pol, 0), p, AD.AdaptiveConfig(max_compute=60, target=2.0), v)
    r2.advance(20)
    c1 = r2.compute
    assert c1 <= 20 and not r2.done
    r2.advance(40)
    assert c1 <= r2.compute <= 60 and r2.done and r2.stopped == "budget"


def test_no_verify_mode_never_calls_verifier():
    pol = A.NoisyArithPolicy(seed=0)
    for i, p in enumerate(probs(10, 3)):
        r = AD.adaptive_reason(ctx(pol, i), p, AD.AdaptiveConfig(max_compute=30, verify=False))
        assert r.verifier_calls == 0 and r.repairs == 0


def test_verifier_rejects_systematic_misconception_and_repairs():
    """A policy that always writes a wrong value with prob .8 for one step: with a near-perfect verifier the
    controller must find the minority correct step (repair) instead of the plurality."""
    class Liar:
        def propose(self, p, steps, k, rng):
            e = D.state(p, steps)
            m = A._RED.findall(e)
            a, op, b = m[0]
            t = A._ev(int(a), op, int(b))
            return [K.Proposal(f"{a}{op}{b}={t + 1 if rng.random() < 0.8 else t}", -0.2) for _ in range(k)]

    p = A.ArithProblem("((3+4)*2)", 14)
    v = AD.NoisyVerifier(step_truth, final_truth, tpr=0.99, tnr=0.99, seed=0)
    r = AD.adaptive_reason(ctx(Liar(), 0), p, AD.AdaptiveConfig(max_compute=80, alt_tries=12, tpr=0.99, tnr=0.99), v)
    assert r.answer == "14"
    sc = S.self_consistency(ctx(Liar(), 0), p, 10)
    assert sc.answer != "14"                    # plurality voting cannot fix it


def test_trace_records_snapshots():
    pol = A.NoisyArithPolicy(seed=0)
    p = probs(1, 4)[0]
    r = AD.AdaptiveReasoner(ctx(pol, 0), p, AD.AdaptiveConfig(max_compute=40, target=2.0),
                            AD.NoisyVerifier(step_truth, final_truth, seed=0))
    r.trace = []
    r.advance()
    assert r.trace and all(len(f) == len(AD.FEATURES) for f, _, _ in r.trace)
    assert [c for _, _, c in r.trace] == sorted(c for _, _, c in r.trace)


def test_verifier_rerank_baseline_accounting():
    pol = A.NoisyArithPolicy(seed=0)
    p = probs(1, 5)[0]
    v = AD.NoisyVerifier(step_truth, final_truth, seed=0)
    r = AD.verifier_rerank(ctx(pol, 0), p, 3, v, AD.AdaptiveConfig(max_compute=40))
    assert r.compute <= 40 and r.verifier_calls > 0 and r.stopped == "fixed"


# ------------------------------------------------------------------ calibration
def test_calibration_metrics():
    assert CAL.ece([1, 1, 0, 0], [True, True, False, False]) == 0
    assert CAL.ece([0.9] * 10, [True] * 5 + [False] * 5) == pytest.approx(0.4)
    assert CAL.brier([1, 0], [True, False]) == 0
    assert CAL.aurc([0.9, 0.1], [True, False]) < CAL.aurc([0.1, 0.9], [True, False])
    assert CAL.selective_accuracy([0.9, 0.8, 0.1, 0.0], [True, True, False, False], 0.5) == 1.0


def test_feature_calibrator_improves_ece_crossfit():
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 1, 2000)
    y = rng.uniform(0, 1, 2000) < x ** 3                    # raw x is badly over-confident
    X = np.stack([x, rng.normal(size=2000)], 1)
    pred = CAL.split_fit_eval(X, y, np.arange(2000) % 50)
    assert CAL.ece(pred, y) < 0.5 * CAL.ece(x, y)
    with pytest.raises(RuntimeError):
        CAL.FeatureCalibrator().predict(X)


# ------------------------------------------------------------------ allocation
def _cd_solvers(n, seed=0):
    _, test = C.split_pool(seed=seed, n_test=n)
    dom = C.CountdownDomain()
    pol = C.SimCountdownPolicy(seed=seed)
    return [AD.GoalTestSolver(K.Ctx(dom, pol, None, C.CountdownVerifier(dom), budget=0, seed=i), p)
            for i, p in enumerate(test)]


def test_allocate_spends_exactly_the_pool_and_reuses_solved_budget():
    sv = _cd_solvers(20)
    st = AD.allocate(sv, 20 * 12, chunk=4, priority=lambda s: -s.compute)
    assert st["spent"] + st["unspent"] == 240 and st["spent"] == sum(s.compute for s in sv)
    assert st["spent"] <= 240
    unspent_if_all_done = all(s.done for s in sv)
    assert st["unspent"] == 0 or unspent_if_all_done
    # solved problems stop receiving compute
    for s in sv:
        if s.solved:
            assert s.ctx.solution is not None


def test_allocate_floor_and_cap():
    sv = _cd_solvers(10, 1)
    st = AD.allocate(sv, 1000, chunk=4, priority=lambda s: 0.0, floor=0.5)
    assert st["spent"] == 0
    sv = _cd_solvers(10, 1)
    AD.allocate(sv, 1000, chunk=4, priority=lambda s: -s.compute, per_cap=8)
    assert max(s.compute for s in sv) <= 8


def test_fit_beta_prior():
    a, b = AD.fit_beta_prior([1, 0, 3, 2, 0, 5], [5, 5, 5, 5, 5, 5])
    assert a > 0 and b > 0 and 0 < a / (a + b) < 1
    assert AD.fit_beta_prior([1], [2]) == (1.0, 1.0)
