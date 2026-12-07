"""ws_algolab: closed-form / property tests for every loss, plus fast smoke tests that each training loop really
updates weights. Deterministic, < ~20 s on one thread."""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import copy
import math

import pytest
import torch
import torch.nn.functional as F

from vincent.training import tasks
from vincent.training.algolab import continual, core, data_order, losses as L, preference, rl, stats

torch.set_num_threads(1)


def t(*x):
    return torch.tensor(x, dtype=torch.float32)


# ------------------------------------------------------------------ preference losses
def test_dpo_at_zero_margin_is_log2():
    loss, _ = L.dpo_loss(t(0.0), t(0.0), t(0.0), t(0.0), beta=0.1)
    assert float(loss) == pytest.approx(math.log(2))


@pytest.mark.parametrize("tau", [0.1, 0.5, 2.0])
def test_ipo_minimum_at_margin_one_over_two_tau(tau):
    hs = torch.linspace(-5, 15, 4001)
    vals = torch.stack([L.ipo_loss(t(float(h)), t(0.0), t(0.0), t(0.0), tau)[0] for h in hs])
    assert float(hs[vals.argmin()]) == pytest.approx(1 / (2 * tau), abs=0.01)
    assert float(vals.min()) == pytest.approx(0.0, abs=1e-4)
    assert float(L.ipo_loss(t(0.0), t(0.0), t(0.0), t(0.0), tau)[0]) == pytest.approx(1 / (4 * tau * tau))
    # gradient pushes h toward the target from both sides (unlike DPO, whose gradient never vanishes for finite h)
    for h0, sign in [(1 / (2 * tau) + 1, 1), (1 / (2 * tau) - 1, -1)]:
        h = torch.tensor([h0], requires_grad=True)
        L.ipo_loss(h, t(0.0), t(0.0), t(0.0), tau)[0].backward()
        assert sign * float(h.grad) > 0


def test_ipo_uses_reference_adjusted_margin():
    a = L.ipo_loss(t(-1.0), t(-3.0), t(-1.0), t(-3.0), 0.5)[1]
    assert float(a) == pytest.approx(0.0)


def test_orpo_log_odds_and_equal_probs():
    lp = t(-0.5, -2.0)
    p = torch.exp(lp)
    assert torch.allclose(L.log_odds(lp), torch.log(p / (1 - p)), atol=1e-5)
    loss, m = L.orpo_loss(t(-1.0), t(-1.0), torch.tensor(0.7), lam=0.3)
    assert m["l_or"] == pytest.approx(math.log(2), abs=1e-5)
    assert float(loss) == pytest.approx(0.7 + 0.3 * math.log(2), abs=1e-5)
    better, _ = L.orpo_loss(t(-0.2), t(-1.0), torch.tensor(0.7), lam=0.3)
    assert float(better) < float(loss)


def test_orpo_is_reference_free_and_finite_near_certainty():
    loss, _ = L.orpo_loss(t(-1e-9), t(-30.0), torch.tensor(0.0), lam=1.0)
    assert torch.isfinite(loss) and float(loss) >= 0


def test_kto_reduces_to_sigmoid_forms_with_zero_reference_point():
    r = t(0.7, -1.3, 2.0, -0.4)
    des = torch.tensor([True, True, False, False])
    beta = 0.5
    loss, _ = L.kto_loss(r, torch.zeros(4), des, 0.0, beta=beta)
    expect = torch.cat([torch.sigmoid(-beta * r[:2]), torch.sigmoid(beta * r[2:])]).mean()
    assert float(loss) == pytest.approx(float(expect), abs=1e-6)


def test_kto_bounds_weights_and_reference_point():
    r = torch.randn(64) * 10
    des = torch.rand(64) > 0.5
    loss, _ = L.kto_loss(r, torch.zeros(64), des, 0.3, beta=1.0, lam_d=1.0, lam_u=2.0)
    assert 0 <= float(loss) <= 2.0
    # z0: clamped at 0 and detached
    pol = torch.tensor([-1.0, -2.0], requires_grad=True)
    z = L.kto_reference_point(pol, t(0.0, 0.0))
    assert float(z) == 0.0 and not z.requires_grad
    assert float(L.kto_reference_point(t(1.0, 3.0), t(0.0, 0.0))) == pytest.approx(2.0)
    # raising z0 makes desirable items harder (higher loss) and undesirable items easier
    d = torch.tensor([True])
    assert float(L.kto_loss(t(0.0), t(0.0), d, 1.0)[0]) > float(L.kto_loss(t(0.0), t(0.0), d, 0.0)[0])
    assert float(L.kto_loss(t(0.0), t(0.0), ~d, 1.0)[0]) < float(L.kto_loss(t(0.0), t(0.0), ~d, 0.0)[0])


def test_simpo_reduces_to_reference_free_dpo_on_average_logps():
    assert float(L.simpo_loss(t(-1.0), t(-1.0), 2.0, 0.0)[0]) == pytest.approx(math.log(2))
    pc, pr = t(-0.3, -1.0), t(-2.0, -0.5)
    a = L.simpo_loss(pc, pr, 2.0, 0.0)[0]
    b = L.dpo_loss(pc, pr, torch.zeros(2), torch.zeros(2), beta=2.0)[0]
    assert float(a) == pytest.approx(float(b), abs=1e-6)
    assert float(L.simpo_loss(pc, pr, 2.0, 1.0)[0]) > float(a)     # a target margin gamma > 0 raises the loss


# ------------------------------------------------------------------ RL
def _mask():
    return t(0, 1, 1, 1, 0)[None]


def test_gae_lambda1_equals_monte_carlo_and_lambda0_equals_td():
    m = _mask()
    v = t(9.0, 0.2, 0.5, 0.7, 9.0)[None]
    r = t(0, 0, 0, 1.0, 0)[None]
    a1, ret = L.gae(r, v, m, 1.0, 1.0)
    assert torch.allclose(a1, (1.0 - v) * m)
    assert torch.allclose(ret, m * 1.0)
    a0, _ = L.gae(r, v, m, 1.0, 0.0)
    td = t(0, 0.5 - 0.2, 0.7 - 0.5, 1.0 - 0.7, 0)[None]
    assert torch.allclose(a0, td, atol=1e-6)
    ag, _ = L.gae(r, v * m, m, 0.9, 0.5)
    assert float(ag[0, 0]) == 0 and float(ag[0, 4]) == 0


def test_ppo_clipping_zeroes_gradient_on_pessimistic_side():
    m = torch.ones(1, 4)
    old = torch.zeros(1, 4)
    lp = torch.tensor([[0.5, -0.5, 0.05, 0.5]], requires_grad=True)     # ratios e^.5=1.65, e^-.5=0.61, 1.05, 1.65
    adv = torch.tensor([[1.0, -1.0, 1.0, -1.0]])
    loss, met = L.ppo_policy_loss(lp, old, adv, m, clip=0.2)
    loss.backward()
    g = lp.grad[0]
    assert float(g[0]) == 0.0 and float(g[1]) == 0.0      # clipped: rho>1+eps with A>0, rho<1-eps with A<0
    assert float(g[2]) != 0.0 and float(g[3]) != 0.0      # unclipped / pessimistic-unclipped branch keeps gradient
    assert met["clipfrac"] == pytest.approx(0.75)
    l1, _ = L.ppo_policy_loss(torch.zeros(1, 4), old, adv, m)
    assert float(l1) == pytest.approx(-float(adv.mean()))


def test_ppo_value_loss_clip():
    m = torch.ones(1, 1)
    v = torch.tensor([[2.0]], requires_grad=True)
    loss = L.ppo_value_loss(v, torch.zeros(1, 1), torch.ones(1, 1), m, clip_v=0.2)
    assert float(loss.detach()) == pytest.approx(0.5 * max(1.0, 0.8 ** 2))
    assert float(L.ppo_value_loss(torch.ones(1, 1), torch.ones(1, 1), torch.ones(1, 1), m)) == 0.0


def test_group_baselines_and_whiten():
    R = t(1, 0, 0, 1, 1, 0, 0, 0).view(2, 4)
    rloo = L.group_advantages(R, "rloo")
    assert torch.allclose(rloo.sum(1), torch.zeros(2), atol=1e-6)
    assert float(rloo[0, 0]) == pytest.approx(1 - 1 / 3)
    g = L.group_advantages(R, "grpo")
    assert torch.allclose(g.mean(1), torch.zeros(2), atol=1e-5)
    assert torch.allclose(L.reinforce_advantages(t(1, 0), 0.25), t(0.75, -0.25))
    x = torch.randn(3, 5)
    m = (torch.rand(3, 5) > 0.3).float()
    w = L.whiten(x, m)
    assert float(L.masked_mean(w, m)) == pytest.approx(0, abs=1e-5)
    assert float(L.masked_mean(w ** 2, m)) == pytest.approx(1, abs=1e-3)


def test_terminal_reward_placement():
    m = t(0, 1, 1, 0, 0, 1, 1, 1).view(2, 4)
    r = rl.terminal_rewards(t(1.0, 2.0), m)
    assert r.tolist() == [[0, 0, 1, 0], [0, 0, 0, 2]] or r.tolist() == [[0, 0, 1.0, 0], [0, 0, 0, 2.0]]


# ------------------------------------------------------------------ representation / continual
def test_info_nce_limits():
    N = 8
    e = torch.eye(N)
    perfect, met = L.info_nce(e, e, tau=0.05)
    assert float(perfect) < 1e-6 and met["retrieval_acc"] == 1.0
    same = torch.ones(N, 4)
    assert float(L.info_nce(same, same, tau=0.1)[0]) == pytest.approx(math.log(N), abs=1e-5)
    # false negatives with the same label are removed from the denominator
    lab = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3])
    assert float(L.info_nce(same, same, tau=0.1, labels=lab)[0]) == pytest.approx(math.log(N - 1), abs=1e-5)


def test_ewc_penalty_zero_at_anchor_and_gradient():
    p = torch.tensor([1.0, 2.0], requires_grad=True)
    a, f = t(1.0, 2.0), t(3.0, 0.5)
    assert float(L.ewc_penalty([p], [a], [f], 10.0)) == 0.0
    q = torch.tensor([2.0, 0.0], requires_grad=True)
    pen = L.ewc_penalty([q], [a], [f], 10.0)
    assert float(pen) == pytest.approx(0.5 * 10 * (3 * 1 + 0.5 * 4))
    pen.backward()
    assert torch.allclose(q.grad, 10 * f * (q.detach() - a))


def test_fisher_nonnegative_and_forgetting_metrics():
    m = core.fresh(0)
    Fd = continual.diag_fisher(m, tasks.make("+", 4, 0), n=4)
    assert all(bool((f >= 0).all()) for f in Fd) and sum(float(f.sum()) for f in Fd) > 0
    R = [[0.9, 0.0, 0.0], [0.5, 0.8, 0.0], [0.3, 0.4, 0.7]]
    mt = continual.forgetting_metrics(R)
    assert mt["bwt"] == pytest.approx(((0.3 - 0.9) + (0.4 - 0.8)) / 2)
    assert mt["avg_acc"] == pytest.approx((0.3 + 0.4 + 0.7) / 3)
    assert mt["max_forgetting"] == pytest.approx(0.6)


# ------------------------------------------------------------------ data order / stats
def test_difficulty_and_curriculum_order():
    assert data_order.difficulty("12+7=") == 12 and data_order.difficulty("3*25=") == 25 and data_order.difficulty("30-4=") == 30


def test_acquisition_scores_shapes_and_determinism():
    m = core.fresh(0)
    ps = [p for p, _ in tasks.make("+", 6, 1)]
    for k in data_order.ACQUISITIONS:
        s1 = data_order.acquisition_scores(m, ps, k, seed=3)
        assert len(s1) == 6 and all(math.isfinite(x) for x in s1)
        assert s1 == data_order.acquisition_scores(m, ps, k, seed=3)
    assert all(x >= 0 for x in data_order.acquisition_scores(m, ps, "entropy"))


def test_stats_compare_and_ece():
    c = stats.compare([0.5, 0.6, 0.7], [0.4, 0.5, 0.6])
    assert c["diff"] == pytest.approx(0.1) and c["significant"]
    c2 = stats.compare([0.5, 0.2, 0.7], [0.4, 0.5, 0.6])
    assert not c2["significant"]
    assert stats.ece([1.0, 1.0], [True, True]) == 0.0
    assert stats.ece([0.9, 0.9], [False, False]) == pytest.approx(0.9)
    assert stats.mean_std([1, 2, 3]) == {"mean": 2.0, "std": 1.0, "n": 3}


# ------------------------------------------------------------------ smoke: real weight updates
def _moved(a, b):
    return sum(float((p - q).abs().sum()) for p, q in zip(a.parameters(), b.parameters()))


@pytest.fixture(scope="module")
def base():
    m = core.fresh(0)
    core.sft_on(m, tasks.make("+", 300, 0), steps=30, lr=3e-3, bs=32)
    return m


@pytest.mark.parametrize("method", preference.METHODS)
def test_preference_methods_update_weights(base, method):
    pairs = [(p, a, str(int(a) + 1)) for p, a in tasks.make("+", 16, 5)]
    m = preference.train_preference(method, base, pairs, steps=3, bs=8)
    assert _moved(m, base) > 0
    sh = preference.logp_shift(m, base, pairs[:4])
    assert all(math.isfinite(v) for v in sh.values())


def test_build_pairs_are_verified(base):
    pairs = preference.build_pairs(base, tasks.make("+", 20, 7), n=3)
    for p, c, r in pairs:
        assert not tasks.correct(p, r)


@pytest.mark.parametrize("method", rl.METHODS)
def test_rl_methods_update_weights(base, method):
    m, log = rl.train_rl(method, base, tasks.make("+", 64, 3), iters=2, P=2, G=4, epochs=1,
                         reward_fn=lambda p, c: float(len(c) % 2))     # dense toy reward: groups are never constant
    assert _moved(m, base) > 0 and len(log) == 2
    if method == "ppo":
        assert "value_loss" in log[-1]


def test_continual_and_active_smoke(base):
    st = [tasks.make(o, 40, 1, hi=9) for o in "+-"]
    te = [tasks.make(o, 10, 2, hi=9) for o in "+-"]
    for meth in continual.METHODS:
        out = continual.run_sequence(meth, base, st, te, steps=2, bs=8, buffer=8)
        assert len(out["R"]) == 2 and len(out["R"][0]) == 2
    m = copy.deepcopy(base)
    res = data_order.active_learning(m, tasks.make("+", 50, 4), "entropy", init=10, per_round=5, rounds=1,
                                     steps_per_round=2, bs=8, eval_fn=lambda mm: core.evaluate(mm, tasks.make("+", 5, 9))["acc"])
    assert len(res["labelled"]) == 15 and len(res["curve"]) == 2
    m2 = copy.deepcopy(base)
    data_order.train_order(m2, tasks.make("+", 64, 4), "curriculum", steps=3, bs=8)
    assert _moved(m2, base) > 0
