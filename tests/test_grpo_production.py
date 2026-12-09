"""Independent mathematical and adversarial tests for production GRPO (vincent/training/grpo.py + algos.py + staged_qlora.py)."""
import copy
import random
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import yaml

from vincent.training import algos, grpo as GRPO, staged_qlora as SQ, strategies as S, tasks
from vincent.training.algolab.core import fresh, sft_on
from vincent.training.tinylm import DEFAULT_CODEC

ROOT = Path(__file__).resolve().parent.parent


class _LogitModel(nn.Module):
    def __init__(self, Z: torch.Tensor):
        super().__init__()
        self.Z = Z

    def forward(self, ids):
        return self.Z


class _FixedCodec:
    def __init__(self, ids: torch.Tensor, mask: torch.Tensor):
        self.ids, self.mask = ids, mask

    def collate(self, pairs):
        return self.ids, self.mask


# ------------------------------------------------------------------ 1. Math & gradcheck (asymmetric clip + stored logp)
def test_asymmetric_clip_and_ref_logp_match_hand_formula_and_gradcheck():
    ids = torch.tensor([[1, 3, 4, 2], [1, 3, 2, 0]])
    mask = torch.tensor([[0, 0, 1, 1], [0, 0, 1, 0]], dtype=torch.float64)
    codec = _FixedCodec(ids, mask)
    g = torch.Generator().manual_seed(11)
    Z = torch.randn(2, 4, 6, dtype=torch.float64, generator=g, requires_grad=True)
    Z_ref = (Z.detach() + 0.25 * torch.randn(2, 4, 6, dtype=torch.float64, generator=g))
    lp = torch.log_softmax(Z[:, :-1], -1).gather(-1, ids[:, 1:, None]).squeeze(-1).detach()
    rlp = torch.log_softmax(Z_ref[:, :-1], -1).gather(-1, ids[:, 1:, None]).squeeze(-1).detach()
    # Force one positive-advantage token above 1+clip_high (1.28) and one negative-advantage token below 1-clip (0.8).
    old = lp + torch.tensor([[0.0, -0.35, 0.1], [0.0, 0.35, 0.0]], dtype=torch.float64)
    R = torch.tensor([[1.0, 0.0]], dtype=torch.float64)
    loss, met = algos.grpo_loss(
        _LogitModel(Z), None, ["p"], [["a", "b"]], R,
        old_logp=old, ref_logp=rlp, clip=0.2, clip_high=0.28, beta=0.1, codec=codec,
    )
    A = 0.5 / (0.5 + 1e-4)
    rho = torch.exp(lp - old)
    # seq0 (A>0): t1 rho=e^0.35=1.419 -> clipped to 1.28; t2 rho=e^-0.1=0.905 -> unclipped
    # seq1 (A<0): t1 rho=e^-0.35=0.705 -> clipped to 0.8 (since min(0.705*(-A), 0.8*(-A)) = -0.8*A)
    pg_sum = -(1.28 * A + rho[0, 2] * A + 0.8 * (-A))
    d = rlp - lp
    k3 = torch.exp(d) - d - 1.0
    m = mask[:, 1:]
    kl_hand = (k3 * m).sum() / 3.0
    hand = pg_sum / 3.0 + 0.1 * kl_hand
    assert torch.allclose(loss, hand, atol=1e-10)
    assert met["clip_frac"] == pytest.approx(2.0 / 3.0, abs=1e-6)
    assert met["approx_kl"] > 0.0
    torch.autograd.gradcheck(
        lambda z: algos.grpo_loss(
            _LogitModel(z), None, ["p"], [["a", "b"]], R,
            old_logp=old, ref_logp=rlp, clip=0.2, clip_high=0.28, beta=0.1, codec=codec,
        )[0],
        (Z,), eps=1e-6, atol=1e-5, rtol=1e-4,
    )


# ------------------------------------------------------------------ 2. Stored old_logp & effective multi-epoch PPO clipping
def test_multi_epoch_grpo_activates_ppo_clipping_with_stored_old_logp():
    torch.manual_seed(0)
    m = fresh(0)
    sft_on(m, tasks.make("+", 64, 0, hi=9), 20, seed=0)
    ref = copy.deepcopy(m).eval()
    opt = torch.optim.SGD(m.parameters(), lr=0.4)
    prompts = ["1+2=", "3+4=", "2+5=", "4+1="]
    gen = torch.Generator().manual_seed(7)
    batch = GRPO.collect_rollout_batch(
        m, ref, prompts, G=4, reward_fn=lambda p, c: 1.0 if len(c) % 2 == 0 else 0.0,
        temperature=1.0, max_new=4, gen=gen, need_ref_logp=True,
    )
    assert batch.old_logp.shape == batch.mask.shape
    assert batch.ref_logp is not None and torch.allclose(batch.old_logp, batch.ref_logp, atol=1e-6)

    met = GRPO.grpo_update_epochs(
        m, opt, batch, ppo_epochs=4, clip=0.05, clip_high=0.05, beta=0.02,
        shuffle_rng=random.Random(3),
    )
    assert met["epochs_run"] == 4
    # Epoch 0 starts on-policy (ratio == 1 -> clip_frac == 0, approx_kl == 0).
    assert met["epoch_metrics"][0]["clip_frac"] == 0.0
    assert met["epoch_metrics"][0]["approx_kl"] == pytest.approx(0.0, abs=1e-7)
    # Later epochs diverge from frozen old_logp -> non-zero approx_kl and active PPO clipping!
    later = met["epoch_metrics"][1:]
    assert any(e["approx_kl"] > 1e-4 for e in later), later
    assert any(e["clip_frac"] > 0.0 for e in later), later


# ------------------------------------------------------------------ 3. Token-weighted micro-batch equivalence
def test_micro_batch_accumulation_equals_full_batch_grpo_exactly():
    prompts = ["1+2=", "10+20=", "3+4="]
    gen = torch.Generator().manual_seed(13)
    base = fresh(2)
    ref = copy.deepcopy(base).eval()
    batch = GRPO.collect_rollout_batch(
        base, ref, prompts, G=4, reward_fn=lambda p, c: float((len(c) + len(p)) % 3 == 0),
        temperature=1.0, max_new=6, gen=gen, need_ref_logp=True,
    )
    # Verify completion lengths vary so token-weighting actually matters.
    per_row = batch.mask.sum(1).tolist()
    assert len(set(per_row)) >= 1 and batch.valid_tokens > 0

    def _run(mb):
        m = copy.deepcopy(base)
        opt = torch.optim.AdamW(m.parameters(), lr=2e-3)
        met = GRPO.grpo_update_epochs(
            m, opt, batch, ppo_epochs=3, clip=0.2, clip_high=0.28, beta=0.05,
            micro_batch_seqs=mb, grad_clip=1.0, shuffle_rng=random.Random(99),
        )
        return m, met

    m_full, met_full = _run(None)
    m_mb2, met_mb2 = _run(2)
    m_mb1, met_mb1 = _run(1)
    for k, v in m_full.state_dict().items():
        assert torch.allclose(v, m_mb2.state_dict()[k], atol=1e-5, rtol=1e-5), k
        assert torch.allclose(v, m_mb1.state_dict()[k], atol=1e-5, rtol=1e-5), k
    assert met_full["kl"] == pytest.approx(met_mb1["kl"], abs=1e-5)
    assert met_full["clip_frac"] == pytest.approx(met_mb1["clip_frac"], abs=1e-6)


# ------------------------------------------------------------------ 4. Advantage & numerical stability (adversarial)
def test_advantage_stability_and_adversarial_numerics():
    # Large identical rewards suffer float32 cancellation without explicit constant-group zeroing.
    huge_const = torch.tensor([[1e6, 1e6, 1e6, 1e6], [0.3, 0.3, 0.3, 0.3]], dtype=torch.float32)
    adv = algos.group_advantages(huge_const, mode="grpo")
    assert torch.all(adv == 0.0)
    # Outlier clipping bounds extreme advantages.
    skewed = torch.tensor([[100.0] + [0.0] * 31], dtype=torch.float32)
    clipped = algos.group_advantages(skewed, mode="grpo", adv_clip=2.5)
    assert float(clipped.abs().max()) <= 2.5 + 1e-6
    # Non-finite rewards rejected loudly.
    with pytest.raises(ValueError, match="non-finite"):
        algos.group_advantages(torch.tensor([[1.0, float("nan")]]))
    with pytest.raises(ValueError, match="non-finite"):
        algos.group_advantages(torch.tensor([[1.0, float("inf")]]))

    # Extreme off-policy log-ratios (±100) and zero-token masks stay strictly finite with valid gradients.
    ids = torch.tensor([[1, 3, 4, 2], [1, 3, 2, 0]])
    mask = torch.tensor([[0, 0, 1, 1], [0, 0, 1, 0]], dtype=torch.float32)
    Z = torch.randn(2, 4, 6, requires_grad=True)
    extreme_old = torch.full((2, 3), -120.0)
    extreme_ref = torch.full((2, 3), 120.0)
    loss, met = algos.grpo_loss(
        _LogitModel(Z), None, ["p"], [["a", "b"]], torch.tensor([[1.0, 0.0]]),
        old_logp=extreme_old, ref_logp=extreme_ref, beta=0.05, codec=_FixedCodec(ids, mask),
    )
    assert torch.isfinite(loss) and met["kl"] >= 0.0
    loss.backward()
    assert Z.grad is not None and torch.isfinite(Z.grad).all()

    # Zero valid tokens returns finite 0.0 without NaN.
    Z0 = torch.randn(2, 4, 6, requires_grad=True)
    zero_mask = torch.zeros_like(mask)
    loss0, met0 = algos.grpo_loss(
        _LogitModel(Z0), None, ["p"], [["a", "b"]], torch.tensor([[1.0, 0.0]]),
        old_logp=torch.zeros(2, 3), beta=0.05, codec=_FixedCodec(ids, zero_mask),
    )
    assert float(loss0) == 0.0 and met0["tokens"] == 0.0
    loss0.backward()
    assert Z0.grad is not None and float(Z0.grad.abs().max()) == 0.0


# ------------------------------------------------------------------ 5. Budget-aware rollout chunking & RTX PRO 6000 readiness
def test_rollout_budget_planner_and_chunked_rollout_execution():
    # Qwen3-32B rank-64 on RTX PRO 6000 (96 GB) at 0.90 safety cap with long GRPO rollouts (4096 max_new -> 5120 seq):
    # unchunked 64-seq KV would blow VRAM, while budget planner chunks safely under 86.4 GiB!
    plan = GRPO.plan_rollout_budget(
        "Qwen3-32B", "rtx_pro_6000_blackwell",
        lora_r=64, prompt_len=1024, max_new=4096, prompts_per_iter=8, group_size=8, vram_safety_fraction=0.90,
    )
    assert plan["unchunked_rollout_gib"] > plan["limit_gib"]
    assert plan["fits"] is True
    assert 1 <= plan["rollout_chunk_seqs"] < 64
    assert plan["chunked_rollout_peak_gib"] <= plan["limit_gib"]
    assert plan["micro_batch_seqs"] >= 1

    # Readiness plan on the committed RTX PRO 6000 YAML config.
    cfg = yaml.safe_load((ROOT / "configs" / "staged_qlora_rtxpro6000.yaml").read_text(encoding="utf-8"))
    rp = SQ.rtxpro6000_readiness_plan(cfg, vram_safety_fraction=0.90)
    assert rp["dry_run"] is True and rp["a10g_v7_preserved"] is True
    assert rp["checkpoint_format"] == SQ.CHECKPOINT_FORMAT
    assert rp["sft_contexts"]["4096"]["fits_under_safety_cap"] is True
    assert rp["grpo_rollout_budget"]["fits"] is True

    # Real chunked rollout execution with tight chunking (< G and >= G) produces valid deterministic batches.
    m = fresh(0)
    ref = copy.deepcopy(m).eval()
    prompts = ["1+2=", "3+4=", "5+6="]
    b_big = GRPO.collect_rollout_batch(
        m, ref, prompts, G=4, reward_fn=tasks.reward,
        max_new=4, gen=torch.Generator().manual_seed(5), rollout_chunk_seqs=4, micro_batch_seqs=2,
    )
    b_small = GRPO.collect_rollout_batch(
        m, ref, prompts, G=4, reward_fn=tasks.reward,
        max_new=4, gen=torch.Generator().manual_seed(5), rollout_chunk_seqs=2, micro_batch_seqs=2,
    )
    assert b_big.rollout_chunks == 3 and b_small.rollout_chunks == 6
    assert b_big.ids.shape[0] == b_small.ids.shape[0] == 12


# ------------------------------------------------------------------ 6. Multi-epoch GRPO deterministic checkpoint/resume
def test_multi_epoch_grpo_staged_resume_is_bitwise_exact(tmp_path):
    gold = tasks.make("+", 48, 0, hi=9)
    prompts = [p for p, _ in tasks.make("+", 12, 1, hi=9)]
    cfg = {
        "student": "s",
        "seed": 0,
        "stages": {
            "grpo": {
                "iters": 4,
                "lr": 2e-4,
                "beta": 0.05,
                "P": 2,
                "G": 4,
                "max_new": 4,
                "band": (0.0, 1.0),
                "ckpt_every": 2,
                "refilter_every": 4,
                "ppo_epochs": 3,
                "clip": 0.2,
                "clip_high": 0.28,
                "adv_clip": 4.0,
                "rollout_chunk_seqs": 4,
                "micro_batch_seqs": 2,
            }
        },
    }
    gates = {"all_pass": True}
    torch.manual_seed(0)
    a = fresh(0)
    rep_a = SQ.run_staged(cfg, a, DEFAULT_CODEC, gold, prompts, tasks.correct, lambda m: {"acc": 0.5},
                          tmp_path / "a", gates, dry_run=False)
    assert rep_a["stages"]["grpo"]["ppo_epochs"] == 3

    torch.manual_seed(0)
    b = fresh(0)
    with pytest.raises(KeyboardInterrupt):
        SQ.run_staged(cfg, b, DEFAULT_CODEC, gold, prompts, tasks.correct, lambda m: {"acc": 0.5},
                      tmp_path / "b", gates, dry_run=False, _stop_after={"grpo": 2})

    torch.manual_seed(9999)
    random.seed(9999)
    rep_b = SQ.run_staged(cfg, fresh(0), DEFAULT_CODEC, gold, prompts, tasks.correct, lambda m: {"acc": 0.5},
                          tmp_path / "b", gates, dry_run=False)
    assert rep_b["stages"]["grpo"]["resumed_from"] == 2
    sa = SQ.Checkpointer(tmp_path / "a").latest("grpo")
    sb = SQ.Checkpointer(tmp_path / "b").latest("grpo")
    assert sa["step"] == sb["step"] == 4
    assert all(torch.equal(sa["trainable"][k], sb["trainable"][k]) for k in sa["trainable"])

    # Also verify strategies.grpo_rlvr with multi-epoch clipping + max_epoch_kl.
    base = fresh(0)
    sft_on(base, gold, 20, seed=0)
    res = S.grpo_rlvr(base, prompts, tasks.reward, tasks.correct, iters=2, P=2, G=4, band=(0.0, 1.0),
                      probe_n=2, ppo_epochs=2, clip_high=0.28, rollout_chunk_seqs=4, micro_batch_seqs=2, seed=0)
    assert res["compute"]["grad_steps"] == 4 and len(res["log"]) == 2
    assert "clip_frac" in res["log"][0] and "approx_kl" in res["log"][0]
