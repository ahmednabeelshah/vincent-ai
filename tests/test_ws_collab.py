"""Fast deterministic tests for vincent.research.collab (ws_collab)."""
import os
import random

os.environ.setdefault("OMP_NUM_THREADS", "1")
import torch  # noqa: E402

torch.set_num_threads(1)

from vincent.research.collab import common as C, correction, gradients as G, online as O, specialists as S, stats  # noqa: E402
from vincent.training import tasks  # noqa: E402
from vincent.training.tinylm import collate  # noqa: E402

TINY = dict(d=32, layers=2, heads=2, ff=64, max_len=16)


def _batch():
    tr, _ = C.split("+", 9, 16, 0, n_test=20)
    return collate(tr)


def test_split_disjoint_and_deterministic():
    tr, te = C.split("+", 20, 100, 1)
    tr2, te2 = C.split("+", 20, 100, 1)
    assert tr == tr2 and te == te2 and len(te) == 200
    assert not {p for p, _ in tr} & {p for p, _ in te}
    assert all(tasks.correct(p, a) for p, a in tr)
    tr3, te3 = C.split("+", 20, 100, 2)
    assert te3 == te and tr3 != tr


def test_kl_and_ensemble():
    z = torch.randn(2, 3, 5)
    assert torch.allclose(C.kl_tokens(z, z), torch.zeros(2, 3), atol=1e-6)
    assert (C.kl_tokens(z, torch.randn(2, 3, 5)) >= -1e-6).all()
    a, b = C.fresh(0, **TINY), C.fresh(1, **TINY)
    ids, _ = _batch()
    e = C.Ensemble([a, b])(ids)
    assert torch.allclose(e.exp().sum(-1), torch.ones(e.shape[:2]), atol=1e-5)
    solo = C.Ensemble([a])(ids)
    assert torch.allclose(solo, torch.log_softmax(a(ids), -1), atol=1e-5)


def test_kdcl_teacher_minlogit_properties():
    Z = [torch.randn(2, 3, 6) for _ in range(3)]
    gold = torch.randint(0, 6, (2, 3))
    t = O.kdcl_teacher(Z, gold, "minlogit")
    assert torch.allclose(t.gather(-1, gold[..., None]).squeeze(-1), torch.zeros(2, 3))
    for z in Z:     # ensemble is at least as confident in gold as every member (margins are minimal)
        zc = z - z.gather(-1, gold[..., None])
        assert (t <= zc + 1e-6).all()
    assert torch.allclose(O.kdcl_teacher(Z, gold, "naive"), torch.stack(Z).mean(0))


def test_online_losses_backprop_to_all_peers():
    ms = [C.fresh(i, **TINY) for i in range(2)]
    ids, mask = _batch()
    for loss in (O.dml_asym_loss(ms, ids, mask, progress=0.5), O.kdcl_loss(ms, ids, mask), O.dml_loss(ms, ids, mask)):
        for m in ms:
            m.zero_grad()
        loss.backward()
        assert all(any(p.grad is not None and p.grad.abs().sum() > 0 for p in m.parameters()) for m in ms)
    # asymmetric weights: identical peers -> KL = 0 -> loss = sum CE
    a = C.fresh(3, **TINY)
    b = C.fresh(3, **TINY)
    l1 = O.dml_asym_loss([a, b], ids, mask)
    ce = C.masked_mean(C.ce_tokens(a(ids)[:, :-1], ids, mask), mask[:, 1:])
    assert torch.allclose(l1, 2 * ce, atol=1e-5)


def test_one_model_export_matches_branch():
    one = O.ONEModel(C.fresh(0, **TINY), m=3, split=1, seed=0)
    ids, mask = _batch()
    outs, ens = one(ids)
    assert len(outs) == 3 and ens.shape == outs[0].shape
    for i in range(3):
        with torch.no_grad():
            assert torch.allclose(one.export_branch(i)(ids), outs[i], atol=1e-5)
    loss = O.one_loss(one, ids, mask)
    loss.backward()
    assert one.gate.weight.grad.abs().sum() > 0


def test_bidirectional_beta_controls_teacher_gradient():
    ids, mask = _batch()
    for beta, expect_same in ((0.0, True), (0.5, False)):
        L, Sm = C.fresh(0, **TINY), C.fresh(1, **TINY)
        L2 = C.fresh(0, **TINY)
        O.bidirectional_loss(L, Sm, ids, mask, beta=beta)[0].backward()
        C.masked_mean(C.ce_tokens(L2(ids)[:, :-1], ids, mask), mask[:, 1:]).backward()
        same = all(torch.allclose(p.grad, q.grad, atol=1e-6) for p, q in zip(L.parameters(), L2.parameters()))
        assert same == expect_same


def test_trunk_averager():
    ms = [C.fresh(i, **TINY) for i in range(3)]
    avg = S.TrunkAverager(ms, period=2)
    assert all(not n.startswith(("nf.", "head.")) for n in avg.names) and "emb.weight" in avg.names
    heads = [m.head.weight.clone() for m in ms]
    assert avg.divergence() > 0
    avg.maybe(0)
    assert avg.rounds == 0
    avg.maybe(1)
    assert avg.rounds == 1 and avg.divergence() < 1e-5
    assert all(torch.equal(h, m.head.weight) for h, m in zip(heads, ms))


def test_pcgrad_and_mask():
    g1, g2 = torch.tensor([1.0, 0.0]), torch.tensor([-1.0, 1.0])
    out = G.pcgrad([g1, g2], random.Random(0))
    # each projected gradient is orthogonal to the other's original gradient
    p1 = g1 - torch.dot(g1, g2) / g2.pow(2).sum() * g2
    p2 = g2 - torch.dot(g2, g1) / g1.pow(2).sum() * g1
    assert torch.allclose(out, (p1 + p2) / 2)
    assert torch.allclose(G.pcgrad([g1, g1 * 2], random.Random(0)), G.combine_mean([g1, g1 * 2]))
    m = G.and_mask([torch.tensor([1.0, 1.0, -1.0]), torch.tensor([2.0, -1.0, -3.0])])
    assert torch.allclose(m, torch.tensor([1.5, 0.0, -2.0]))
    assert G.conflict_rate([g1, g2]) == 1.0


def test_combined_step_trains():
    m = C.fresh(0, **TINY)
    data = {op: C.split(op, 9, 60, 0, n_test=20)[0] for op in "+-"}
    bfs = {op: C.sampler(d, 8, 0) for op, d in data.items()}
    params = [p for p in m.parameters()]

    def losses(s):
        out = []
        for op in "+-":
            ids, mask = bfs[op](s)
            out.append(C.masked_mean(C.ce_tokens(m(ids)[:, :-1], ids, mask), mask[:, 1:]))
        return out
    before = sum(float(l) for l in losses(999))
    C.fit(params, G.combined_step(params, losses, "pcgrad"), steps=30, lr=3e-3, manual_grads=True)
    assert sum(float(l) for l in losses(999)) < before


def test_kd_generalist_and_routed_batches():
    ts = [C.fresh(i, **TINY) for i in range(2)]
    st = C.fresh(5, **TINY)
    bfs = {op: C.sampler(C.split(op, 9, 30, 0, n_test=20)[0], 4, 0) for op in "+-"}
    ids, mask = S.routed_batches(bfs, "+-")(0)
    assert ids.shape[0] == 8
    loss = S.kd_generalist_loss(ts, st, ids, mask)
    loss.backward()
    assert all(p.grad is None for t in ts for p in t.parameters())


def test_correction_rounds_verifier_precision():
    peers = [C.fresh(i, **TINY) for i in range(2)]
    labeled, test = C.split("+", 5, 20, 0, n_test=10)
    pool = [p for p, _ in C.split("+", 5, 6, 1, n_test=10)[0]]
    acc, st = correction.accept(peers, pool, "verifier", n=2)
    assert st["precision"] == 1.0 or st["accepted"] == 0
    acc2, st2 = correction.accept(peers, pool, "consensus", n=2)
    assert 0 <= st2["precision"] <= 1

    def ft(m, data, seed):
        C.fit(list(m.parameters()), C.sft_step([m], [C.sampler(data, 8, seed)]), steps=3)
    res = correction.run_rounds(peers, labeled, pool, test, ft, C.item_correct, "verifier", True, rounds=2, n=2)
    assert [h["round"] for h in res["rounds"]] == [0, 1, 2]
    assert all(len(h["items"]) == len(test) for h in res["rounds"])


def test_stats_compare():
    a = [[1, 1, 1, 0]] * 3
    b = [[0, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 0]]
    r = stats.compare(a, b, iters=500)
    assert r["delta"] > 0 and r["verdict"] == "better"
    r2 = stats.compare(a, a, iters=200)
    assert r2["verdict"] == "not significant" and r2["welch_p"] == 1.0
