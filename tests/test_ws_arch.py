"""Tests for vincent.research.arch: layer math (RoPE, GQA, SWA, GLA, MoE), causality of every preset, and the
adaptive-compute models (Mixture-of-Depths, looped ACT, latent reasoning)."""
import math
import sys
from dataclasses import replace
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vincent.research.arch import layers as L  # noqa: E402
from vincent.research.arch import models as M  # noqa: E402
from vincent.training import algos  # noqa: E402
from vincent.training.tinylm import TOK, collate  # noqa: E402

torch.set_num_threads(2)
SMALL = L.ArchConfig(d=32, layers=2, heads=4, kv_heads=2, ff=48, max_len=24)
EQ = TOK.encode("=")[0]


def rand_ids(B=2, T=12, seed=0, exclude_eq=True):
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(5, 60, (B, T), generator=g)
    if exclude_eq:
        ids[ids == EQ] = EQ + 1
    return ids


# ---------------------------------------------------------------- RoPE / RMSNorm
def test_rope_preserves_norm_and_is_relative():
    torch.manual_seed(0)
    q, k = torch.randn(1, 1, 1, 16), torch.randn(1, 1, 1, 16)
    def score(pq, pk):
        rq = L.rope(q, torch.tensor([[pq]]), 10000.0)
        rk = L.rope(k, torch.tensor([[pk]]), 10000.0)
        return float((rq * rk).sum())
    assert float(L.rope(q, torch.tensor([[7]]), 10000.0).norm()) == pytest.approx(float(q.norm()), rel=1e-5)
    assert score(5, 2) == pytest.approx(score(105, 102), abs=1e-3)       # same offset 3 -> same score
    assert abs(score(5, 2) - score(5, 3)) > 1e-4                         # different offset -> different score


def test_rmsnorm_unit_rms():
    x = torch.randn(3, 5, 8) * 7
    y = L.RMSNorm(8)(x)
    assert torch.allclose(y.pow(2).mean(-1), torch.ones(3, 5), atol=1e-3)


# ---------------------------------------------------------------- attention variants
def test_gqa_shrinks_kv_projections():
    a = L.Attention(SMALL)
    assert a.q.out_features == 4 * SMALL.hd and a.k.out_features == 2 * SMALL.hd == a.v.out_features
    with pytest.raises(AssertionError):
        L.ArchConfig(d=32, heads=4, kv_heads=3).hd  # noqa: B018


def test_attention_is_causal_and_window_limits_receptive_field():
    torch.manual_seed(1)
    x = torch.randn(1, 10, 32)
    pos = torch.arange(10)[None]
    full = L.Attention(SMALL).eval()
    y = full(x, pos)
    x2 = x.clone(); x2[0, 6] += 5.0
    y2 = full(x2, pos)
    assert torch.allclose(y[0, :6], y2[0, :6], atol=1e-6) and not torch.allclose(y[0, 6:], y2[0, 6:])
    win = L.Attention(SMALL, window=3).eval()
    w1 = win(x, pos)
    x3 = x.clone(); x3[0, 2] += 5.0               # position 2 is outside the window (t-3, t] for t >= 5
    w3 = win(x3, pos)
    assert torch.allclose(w1[0, 5:], w3[0, 5:], atol=1e-6) and not torch.allclose(w1[0, 2:5], w3[0, 2:5])


def test_key_mask_hides_positions_but_query_sees_itself():
    torch.manual_seed(2)
    a = L.Attention(SMALL).eval()
    x = torch.randn(1, 8, 32)
    pos = torch.arange(8)[None]
    km = torch.ones(1, 8, dtype=torch.bool); km[0, 3] = False
    y = a(x, pos, key_mask=km)
    x2 = x.clone(); x2[0, 3] += 5.0
    y2 = a(x2, pos, key_mask=km)
    assert torch.allclose(y[0, 4:], y2[0, 4:], atol=1e-6)        # later queries cannot see the masked key
    assert not torch.allclose(y[0, 3], y2[0, 3])                 # but the masked position still sees itself
    assert torch.isfinite(y).all()


def test_gla_parallel_form_equals_recurrence():
    torch.manual_seed(3)
    g = L.GatedLinearAttention(SMALL).eval()
    x = torch.randn(2, 9, 32)
    assert torch.allclose(g(x), g.recurrent(x), atol=1e-5)


def test_gla_decay_in_unit_interval_and_causal():
    torch.manual_seed(4)
    g = L.GatedLinearAttention(SMALL).eval()
    x = torch.randn(1, 8, 32)
    _, _, _, loga = g._proj(x)
    assert (loga < 0).all() and (loga.exp() < 1).all() and (loga.exp() > 0).all()
    y = g(x)
    x2 = x.clone(); x2[0, 5] += 3.0
    assert torch.allclose(y[0, :5], g(x2)[0, :5], atol=1e-6)


# ---------------------------------------------------------------- MoE
def test_moe_aux_loss_closed_form_with_uniform_router():
    torch.manual_seed(5)
    c = replace(SMALL, n_experts=4, top_k=1, expert_ff=16, shared_ff=0)
    moe = L.MoEFFN(c)
    torch.nn.init.zeros_(moe.router.weight)              # uniform probs: balance = E * sum f_e/E = 1, lse = ln E
    moe(torch.randn(2, 6, 32))
    want = c.balance_coef * 1.0 + c.zloss_coef * math.log(4) ** 2
    assert float(moe.aux) == pytest.approx(want, rel=1e-5)
    assert float(moe.load.sum()) == pytest.approx(1.0)


def test_moe_top_k_weights_sum_to_one_and_shared_expert_adds():
    torch.manual_seed(6)
    c = replace(SMALL, n_experts=4, top_k=2, expert_ff=16, shared_ff=16)
    moe = L.MoEFFN(c)
    x = torch.randn(1, 5, 32)
    y = moe(x)
    assert y.shape == x.shape and torch.isfinite(y).all()
    moe.shared = None
    assert not torch.allclose(y, moe(x))                  # the always-on shared expert contributes


# ---------------------------------------------------------------- presets
@pytest.mark.parametrize("name", list(M.PRESETS))
def test_preset_forward_shape_and_finite(name):
    m = M.build(name, 0)
    out = m(rand_ids())
    assert out.shape == (2, 12, TOK.vocab_size) and torch.isfinite(out).all()


@pytest.mark.parametrize("name", [n for n in M.PRESETS if n != "tinylm_ref" and not n.startswith("latent")])
def test_preset_is_causal_in_eval(name):
    m = M.build(name, 1).eval()
    ids = rand_ids(seed=3)
    ids2 = ids.clone(); ids2[:, 7] = (ids2[:, 7] % 50) + 6
    with torch.no_grad():
        a, b = m(ids), m(ids2)
    assert torch.allclose(a[:, :7], b[:, :7], atol=1e-5), name
    assert not torch.allclose(a[:, 7:], b[:, 7:])


@pytest.mark.parametrize("name", ["latent_coconut", "latent_pause"])
def test_latent_models_are_causal_around_the_think_token(name):
    m = M.build(name, 1).eval()
    ids = rand_ids(seed=4)
    ids[:, 5] = EQ
    with torch.no_grad():
        base = m(ids)
        after = ids.clone(); after[:, 9] = (after[:, 9] % 50) + 6
        assert torch.allclose(base[:, :9], m(after)[:, :9], atol=1e-5)
        before = ids.clone(); before[:, 3] = (before[:, 3] % 50) + 6
        assert torch.allclose(base[:, :3], m(before)[:, :3], atol=1e-5)


def test_param_budget_ordering():
    n = {k: M.n_params(M.build(k)) for k in M.PRESETS}
    assert n["albert_shared"] < n["dense"] < n["moe"]       # ALBERT sharing saves params, experts add them
    assert n["latent_pause"] == n["dense"] + SMALL_PAUSE_PARAMS()


def SMALL_PAUSE_PARAMS():
    c = M.BASE
    return c.n_latent * c.d


def test_hybrid_pattern_cycles_and_albert_shares_blocks():
    h = M.build("hybrid")
    assert [b.kind for b in h.blocks] == ["gla", "swa", "attn"]
    a = M.build("albert_shared")
    assert len(a.blocks) == 1 and a.cfg.layers == 3 and a.emb_proj is not None
    assert a.logits(torch.randn(1, 2, a.cfg.d)).shape[-1] == TOK.vocab_size    # tied factorized head


def test_every_preset_trains_through_repo_sft_loss():
    pairs = [("1+2=", "3"), ("2+2=", "4"), ("3+1=", "4"), ("0+5=", "5")] * 2
    ids, mask = collate(pairs)
    for name in M.PRESETS:
        m = M.build(name, 0)
        opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
        first = None
        for step in range(25):
            loss, info = algos.sft_loss(m, ids, mask)
            first = info["ce"] if first is None else first
            opt.zero_grad(); loss.backward(); opt.step()
        assert info["ce"] < first, f"{name}: ce {first:.3f} -> {info['ce']:.3f}"


# ---------------------------------------------------------------- Mixture-of-Depths
def test_mod_selects_capacity_fraction_in_training_and_causally_in_eval():
    m = M.build("mod", 0)
    m.train()
    m(rand_ids(B=3, T=12))
    s = m.stats()
    assert s["routed_frac"] == pytest.approx(0.5)                       # ceil(0.5 * 12) / 12 per routed block
    assert 0.0 <= s["router_causal_agreement"] <= 1.0
    assert float(m.aux_loss) > 0
    assert m.compute_scale() == {f"blocks.{i}": 0.5 for i in m.routed}
    m.eval()
    with torch.no_grad():
        m(rand_ids(B=3, T=12))
    assert "router_causal_agreement" not in m.stats()                   # eval uses the causal rule r > 0
    for bias, want in ((-50.0, 0.0), (50.0, 1.0)):                       # the eval rule is exactly the sign of r
        for r in m.routers.values():
            torch.nn.init.zeros_(r.weight); torch.nn.init.constant_(r.bias, bias)
        with torch.no_grad():
            m(rand_ids(B=3, T=12))
        assert m.stats()["routed_frac"] == want


# ---------------------------------------------------------------- looped ACT
def test_act_ponder_cost_is_exact_with_one_loop():
    c = replace(M.BASE, max_loops=1)
    m = M.LoopedACTLM(c, 0)
    m(rand_ids())
    assert float(m.aux_loss) == pytest.approx(c.ponder_coef * 2.0)      # N_t = 1 and remainder R_t = 1 for every token


def test_act_early_halting_matches_single_loop_model():
    one = M.LoopedACTLM(replace(M.BASE, max_loops=1), 0).eval()
    many = M.LoopedACTLM(replace(M.BASE, max_loops=4, halt_bias=10.0), 0).eval()   # sigmoid(10) > 1 - eps: halts at once
    ids = rand_ids()
    with torch.no_grad():
        assert torch.allclose(one(ids), many(ids), atol=1e-5)
    assert many.stats()["avg_loops"] == pytest.approx(1.0) and many.compute_scale() == {"core": 1.0}


def test_act_default_uses_more_loops_than_early_halting():
    m = M.build("looped_act", 0).eval()
    with torch.no_grad():
        m(rand_ids())
    s = m.stats()
    assert 1.0 < s["avg_loops"] <= s["max_loops"] and s["executed_loops"] <= s["max_loops"]


# ---------------------------------------------------------------- latent reasoning
def test_latent_prefix_matches_plain_decoder_and_logits_stay_aligned():
    lat = M.build("latent_pause", 0).eval()
    plain = M.DecoderLM(lat.cfg, 0).eval()
    plain.load_state_dict(lat.state_dict(), strict=False)
    ids = rand_ids(T=12, seed=5)
    ids[:, 6] = EQ
    with torch.no_grad():
        a, b = lat(ids), plain(ids)
    assert a.shape == b.shape == (2, 12, TOK.vocab_size)
    assert torch.allclose(a[:, :6], b[:, :6], atol=1e-5)               # tokens before '=' never see the latents
    assert not torch.allclose(a[:, 6], b[:, 6])                        # the '=' position reads from the last latent slot


def test_coconut_uses_n_plus_one_passes_and_pause_uses_one():
    ids = rand_ids()
    co, pa = M.build("latent_coconut"), M.build("latent_pause")
    co(ids); pa(ids)
    assert co.stats()["passes"] == co.cfg.n_latent + 1 and pa.stats()["passes"] == 1
    assert co.compute_scale() == {"": pytest.approx(1 / 4)} and pa.compute_scale() == {}
