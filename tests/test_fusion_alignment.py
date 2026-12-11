from tests.gptoss_stack import require_gptoss_stack

require_gptoss_stack()

import itertools

import numpy as np
import pytest
import torch

from vincent.fusion.adapters import FusionMember
from vincent.fusion.alignment import (align_models, fit_linear, fit_mlp, linear_cka, linear_predictability,
                                      monotone_layer_matching, paired_states)
from vincent.fusion.modules import BridgeSpec, FusedModel, FusionSpec, TransplantSpec
from vincent.fusion.tasks import char_tokenizer, chunk_tokenizer, make_tiny_gptoss, make_tiny_qwen3, task_split


def test_cka_invariances():
    g = torch.Generator().manual_seed(0)
    x = torch.randn(400, 16, generator=g)
    q, _ = torch.linalg.qr(torch.randn(16, 16, generator=g))
    assert linear_cka(x, 3.0 * x @ q) == pytest.approx(1.0, abs=1e-6)
    assert linear_cka(x, torch.randn(400, 24, generator=g)) < 0.2


def test_linear_fit_recovers_map_and_r2():
    g = torch.Generator().manual_seed(1)
    x = torch.randn(500, 12, generator=g)
    w = torch.randn(7, 12, generator=g)
    b = torch.randn(7, generator=g)
    y = x @ w.T + b
    w_hat, b_hat = fit_linear(x, y, ridge=1e-8)
    torch.testing.assert_close(w_hat, w, atol=1e-3, rtol=0)
    torch.testing.assert_close(b_hat, b, atol=1e-3, rtol=0)
    assert linear_predictability(x, y, ridge=1e-8) > 0.999
    assert linear_predictability(x, torch.randn(500, 7, generator=g)) < 0.05


def test_mlp_projection_beats_linear_on_nonlinear_map():
    g = torch.Generator().manual_seed(2)
    x = torch.randn(800, 6, generator=g)
    y = torch.tanh(2 * x[:, :3]) * x[:, 3:]
    lin = linear_predictability(x, y)
    _, _, te = fit_mlp(x, y, hidden=64, steps=300)
    assert te > lin + 0.2


def test_monotone_matching_matches_brute_force():
    rng = np.random.default_rng(0)
    for _ in range(20):
        R, D = rng.integers(1, 5), rng.integers(1, 6)
        s = rng.normal(size=(R, D))
        path, total = monotone_layer_matching(s)
        best = max((sum(s[i, f[i]] for i in range(R)), f)
                   for f in itertools.product(range(D), repeat=R) if all(f[i] <= f[i + 1] for i in range(R - 1)))
        assert total == pytest.approx(best[0])
        assert all(path[i] <= path[i + 1] for i in range(R - 1))
        assert sum(s[i, path[i]] for i in range(R)) == pytest.approx(best[0])


def test_align_models_end_to_end_and_projection_init():
    ta, tb = char_tokenizer(), chunk_tokenizer()
    dense = FusionMember("dense", make_tiny_qwen3(len(ta), hidden=48, layers=3, seed=0).eval(), ta)
    moe = FusionMember("moe", make_tiny_gptoss(len(tb), hidden=32, layers=2, experts=4, seed=1).eval(), tb)
    sp = task_split(0)
    texts = sp["add"]["train"][:40] + sp["rev"]["train"][:40]
    xr, xd = paired_states(moe, dense, texts)
    assert len(xr) == 3 and len(xd) == 4 and xr[0].shape[0] == xd[0].shape[0] > 0
    assert xr[1].shape[1] == 32 and xd[1].shape[1] == 48
    al = align_models(moe, dense, texts, mlp_steps=20)
    assert al.cka.shape == (2, 3) and len(al.matching) == 2
    assert al.matching[0] <= al.matching[1]
    assert al.projections[0]["donor_norm_to_recv"][0].shape == (32, 48)
    spec = FusionSpec("moe", bridges=[BridgeSpec(i, "dense", j) for i, j in enumerate(al.matching)],
                      transplants=[TransplantSpec(1, "dense", [al.matching[1]])])
    fused = FusedModel({"dense": dense, "moe": moe}, spec).eval()
    used = fused.init_from_alignment(al)
    assert set(used) == {"bridge0", "bridge1", "transplant0"}
    w, b = al.projections[0]["donor_norm_to_recv"]
    assert torch.equal(fused.bridges["0"].proj.weight, w)
    inp = fused.encode(texts[:6])
    with torch.no_grad():        # alignment-initialised projections still leave the function unchanged
        assert torch.equal(fused(inp), moe.model(inp.recv_ids).logits)
    d = al.to_dict()
    assert d["n_paired_positions"] == al.n_pairs and len(d["cka"]) == 2
