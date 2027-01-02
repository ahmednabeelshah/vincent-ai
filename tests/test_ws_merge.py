"""ws_merge: leak-free splits, fast-metric agreement with real generation, LoRA delta algebra, Fisher merge, RegMean
(closed-form optimality), coefficient search guarantees, and an end-to-end tiny merge. CPU, single thread, < ~20 s."""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import copy

import pytest
import torch
import torch.nn as nn

from vincent.training import lora, merge, tasks
from vincent.training.merge_lab import data as D
from vincent.training.merge_lab import methods as M
from vincent.training.merge_lab import training as T
from vincent.training.tinylm import TinyConfig, TinyLM, collate

torch.set_num_threads(1)
CFG = TinyConfig(d=24, layers=1, heads=2, ff=48, max_len=32)


def _model(seed=0):
    return TinyLM(CFG, seed=seed)


# ------------------------------------------------------------------ splits and fast metric
def test_splits_are_disjoint_op_independent_and_cover_everything():
    sp = {op: D.op_splits(op, 30) for op in D.OPS}
    for op, s in sp.items():
        tr, dv, te = ({p for p, _ in x} for x in (s.train, s.dev, s.test))
        assert not (tr & dv) and not (tr & te) and not (dv & te)
        assert len(tr) + len(dv) + len(te) == 31 * 31
        assert 0.10 < len(te) / 961 < 0.26 and 0.06 < len(dv) / 961 < 0.20
    operands = lambda xs: {p[:-1].replace("+", " ").replace("-", " ").replace("*", " ") for p, _ in xs}  # noqa: E731
    assert operands(sp["+"].test) == operands(sp["-"].test) == operands(sp["*"].test)      # same (a,b) split for every op
    assert D.split_of(3, 4) == D.split_of(3, 4)


def test_subset_is_deterministic_and_bounded():
    pairs = D.op_splits("+").train
    assert D.subset(pairs, 10, 1) == D.subset(pairs, 10, 1) and D.subset(pairs, 10, 1) != D.subset(pairs, 10, 2)
    assert len(D.subset(pairs, 10 ** 6, 0)) == len(pairs) and len(set(D.subset(pairs, 50, 0))) == 50


def test_teacher_forced_accuracy_equals_greedy_generation_exact_match():
    m = _model()
    train = D.op_splits("+").train
    T.train(m, train, steps=60, lr=3e-3, bs=32)
    test = D.subset(D.op_splits("+").test, 60, 0)
    tf_acc, nll = D.teacher_forced(m, test)
    assert tf_acc == pytest.approx(D.gen_accuracy(m, test))
    assert nll > 0 and D.teacher_forced(m, []) == (0.0, 0.0)
    assert D.eval_tasks(m, {"a": test})["a"] == pytest.approx(tf_acc)


# ------------------------------------------------------------------ training helpers / LoRA algebra
def test_train_is_deterministic_and_reduces_loss():
    data = D.subset(D.op_splits("+").train, 200, 0)
    a, b = _model(), _model()
    ha = T.train(a, data, steps=20, lr=3e-3, bs=16, seed=3)
    hb = T.train(b, data, steps=20, lr=3e-3, bs=16, seed=3)
    assert ha == hb and ha[-1] < ha[0]
    assert all(torch.equal(x, y) for x, y in zip(a.state_dict().values(), b.state_dict().values()))


def test_lora_deltas_applied_to_base_equal_the_lora_model_function():
    base = _model()
    m, ad = T.lora_finetune(base, D.subset(D.op_splits("+").train, 100, 0), steps=15, lr=3e-3, r=4, alpha=8.0, bs=16)
    deltas = T.lora_deltas(ad, T.lora_scale(4, 8.0))
    assert deltas and all(k.endswith(".weight") for k in deltas)
    merged = T.model_from(T.apply_deltas(T.state(base), deltas), CFG)
    ids, _ = collate(D.op_splits("+").test[:8])
    m.eval()
    with torch.no_grad():
        assert torch.allclose(m(ids), merged(ids), atol=1e-4)
    assert T.apply_deltas(T.state(base), deltas, 0.0).keys() == T.state(base).keys()


# ------------------------------------------------------------------ Fisher merging
def _sd(*vals):
    return {"w": torch.tensor(vals, dtype=torch.float32)}


def test_fisher_merge_equal_fishers_is_weighted_average_and_one_hot_picks_owner():
    a, b = _sd(1.0, 2.0, 3.0), _sd(3.0, 6.0, 9.0)
    ones = {"w": torch.ones(3)}
    assert torch.allclose(M.fisher_merge([a, b], [ones, ones])["w"], _sd(2.0, 4.0, 6.0)["w"])
    assert torch.allclose(M.fisher_merge([a, b], [ones, ones], weights=[3, 1])["w"], (3 * a["w"] + b["w"]) / 4)
    fa, fb = {"w": torch.tensor([1.0, 0.0, 1.0])}, {"w": torch.tensor([0.0, 1.0, 1.0])}
    got = M.fisher_merge([a, b], [fa, fb])["w"]
    assert got[0] == 1.0 and got[1] == 6.0 and got[2] == pytest.approx(6.0)             # entry 2: equal Fisher -> mean


def test_fisher_merge_is_finite_when_all_fishers_are_zero_and_keeps_int_buffers():
    a, b = {"w": torch.tensor([1.0, 2.0]), "n": torch.tensor([7])}, {"w": torch.tensor([3.0, 4.0]), "n": torch.tensor([7])}
    z = {"w": torch.zeros(2), "n": torch.zeros(1)}
    out = M.fisher_merge([a, b], [z, z])
    assert torch.allclose(out["w"], torch.tensor([2.0, 3.0])) and out["n"].tolist() == [7]


def test_fisher_diag_is_nonnegative_and_covers_the_state_dict():
    m = _model()
    f = M.fisher_diag(m, D.op_splits("+").train, n=6)
    assert set(f) == set(m.state_dict())
    assert all(bool((v >= 0).all()) for v in f.values()) and sum(float(v.sum()) for v in f.values()) > 0


def test_fisher_merge_incompatible_models_raise():
    with pytest.raises(ValueError):
        M.fisher_merge([{"w": torch.ones(2)}, {"w": torch.ones(3)}], [{"w": torch.ones(2)}, {"w": torch.ones(3)}])


# ------------------------------------------------------------------ RegMean
def test_gram_matches_manual_input_outer_products_and_ignores_padding():
    m = _model()
    pairs = D.op_splits("+").train[:5]
    grams = M.collect_grams(m, pairs, bs=2)
    names = {n for n, mod in m.named_modules() if isinstance(mod, nn.Linear)}
    assert set(grams) == names
    # reference for the first linear layer: q of block 0 sees x = block-0 pre-attention norm output
    store = []
    h = m.blocks[0].q.register_forward_hook(lambda mod, i, o: store.append(i[0].detach().double()))
    ref = torch.zeros(CFG.d, CFG.d, dtype=torch.double)
    for i in range(0, 5, 2):
        ids, _ = collate(pairs[i:i + 2])
        store.clear()
        m.eval()
        with torch.no_grad():
            m(ids)
        x = store[0][ids != 0]
        ref += x.t() @ x
    h.remove()
    assert torch.allclose(grams["blocks.0.q"], ref, atol=1e-8)
    g = grams["blocks.0.q"]
    assert torch.allclose(g, g.t()) and float(torch.linalg.eigvalsh(g).min()) > -1e-8


def test_regmean_optimality_identity_and_alpha_limits():
    torch.manual_seed(0)
    din, dout, n = 6, 4, 3
    Ws = [torch.randn(dout, din) for _ in range(n)]
    Xs = [torch.randn(50, din) * (i + 1) for i in range(n)]
    grams = [{"lin": (X.t() @ X).double()} for X in Xs]
    sds = [{"lin.weight": W, "lin.bias": torch.randn(dout)} for W in Ws]
    out = M.regmean(sds, grams, alpha=1.0, ridge=0.0)
    W = out["lin.weight"].double().t()                                   # in x out
    # normal equations: sum_i G_i (W* - W_i) = 0
    resid = sum(g["lin"] @ (W - s["lin.weight"].double().t()) for g, s in zip(grams, sds))
    assert float(resid.abs().max()) < 1e-3
    obj = lambda Wm: sum(float(((X.double() @ (Wm - s["lin.weight"].double().t())) ** 2).sum()) for X, s in zip(Xs, sds))  # noqa: E731
    avg = sum(s["lin.weight"].double().t() for s in sds) / n
    assert obj(W) < obj(avg)
    assert torch.allclose(out["lin.bias"], sum(s["lin.bias"] for s in sds) / n)          # biases are averaged
    # identical Grams -> plain average, for any alpha
    same = [{"lin": torch.eye(din, dtype=torch.double)} for _ in range(n)]
    for a in (0.0, 0.5, 1.0):
        assert torch.allclose(M.regmean(sds, same, alpha=a)["lin.weight"], sum(s["lin.weight"] for s in sds) / n, atol=1e-4)
    # alpha = 0 keeps only the diagonal: per-input-feature weighted average
    d0 = M.regmean(sds, grams, alpha=0.0, ridge=0.0)["lin.weight"].double().t()
    diag = [torch.diag(torch.diag(g["lin"])) for g in grams]
    expect = torch.linalg.solve(sum(diag), sum(dg @ s["lin.weight"].double().t() for dg, s in zip(diag, sds)))
    assert torch.allclose(d0, expect, atol=1e-4)


def test_regmean_on_models_returns_loadable_finite_state_dict():
    base = _model()
    specs = [T.finetune(base, D.subset(D.op_splits(o).train, 80, 0), steps=5, lr=3e-3, bs=16) for o in "+-"]
    grams = [M.collect_grams(s, D.subset(D.op_splits(o).train, 40, 1), bs=20) for s, o in zip(specs, "+-")]
    sd = M.regmean([T.state(s) for s in specs], grams, alpha=0.9)
    assert sd.keys() == base.state_dict().keys() and all(bool(torch.isfinite(v).all()) for v in sd.values())
    T.model_from(sd, CFG)


# ------------------------------------------------------------------ coefficient search
def test_weighted_task_arithmetic_special_cases():
    base = {"w": torch.zeros(3), "i": torch.tensor([1])}
    ms = [{"w": torch.ones(3), "i": torch.tensor([1])}, {"w": 3 * torch.ones(3), "i": torch.tensor([1])}]
    assert torch.allclose(M.weighted_task_arithmetic(base, ms, [1, 1])["w"], 4 * torch.ones(3))
    assert torch.allclose(M.weighted_task_arithmetic(base, ms, [0.5, 0.0])["w"], 0.5 * torch.ones(3))
    ref = merge.task_arithmetic(base, ms, lam=0.7)["w"]
    assert torch.allclose(M.weighted_task_arithmetic(base, ms, [0.7, 0.7])["w"], ref)


def test_coefficient_search_never_worse_than_uniform_deterministic_and_finds_optimum():
    base = {"w": torch.zeros(2)}
    ms = [{"w": torch.tensor([1.0, 0.0])}, {"w": torch.tensor([0.0, 1.0])}]
    target = torch.tensor([0.3, 1.2])                                      # optimum coefficients are exactly (0.3, 1.2)
    score = lambda sd: -float(((sd["w"] - target) ** 2).sum())  # noqa: E731
    c, s, hist = M.coefficient_search(base, ms, score, budget=60, seed=1)
    uni_best = max(sc for cc, sc in hist[:4])
    assert s >= uni_best and s == max(sc for _, sc in hist)
    assert abs(c[0] - 0.3) < 0.1 and abs(c[1] - 1.2) < 0.1
    c2, s2, _ = M.coefficient_search(base, ms, score, budget=60, seed=1)
    assert c2 == c and s2 == s
    assert len(hist) == 4 + 60 + 30


# ------------------------------------------------------------------ end to end
def test_all_merges_produce_compatible_finite_models_on_real_specialists():
    base = _model()
    ops = "+-"
    specs = [T.finetune(base, D.subset(D.op_splits(o).train, 80, 0), steps=6, lr=3e-3, bs=16) for o in ops]
    sds = [T.state(s) for s in specs]
    b = T.state(base)
    fis = [M.fisher_diag(s, D.subset(D.op_splits(o).train, 20, 0), n=8) for s, o in zip(specs, ops)]
    cands = {"avg": merge.task_arithmetic(b, sds, 0.5), "ties": merge.ties(b, sds, 0.5), "dare": merge.dare(b, sds, 0.3),
             "slerp": merge.slerp(sds[0], sds[1]), "fisher": M.fisher_merge(sds, fis)}
    sets = {o: D.subset(D.op_splits(o).dev, 30, 0) for o in ops}
    c, s, _ = M.coefficient_search(b, sds, lambda sd: sum(D.eval_tasks(T.model_from(sd, CFG), sets).values()) / 2, budget=3, seed=0)
    cands["search"] = M.weighted_task_arithmetic(b, sds, c)
    for name, sd in cands.items():
        assert sd.keys() == b.keys() and all(bool(torch.isfinite(v).all()) for v in sd.values()), name
        acc = D.eval_tasks(T.model_from(sd, CFG), sets)
        assert set(acc) == set(ops)
