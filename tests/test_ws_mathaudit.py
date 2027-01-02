"""ws_mathaudit: independent mathematical correctness checks (gradchecks, reference implementations, invariants,
statistical coverage). Fast (< ~15 s single-thread). See docs/research/ws_mathaudit.md."""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import copy
import math
import random

import numpy as np
import pytest
import scipy.optimize as so
import scipy.stats as st
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(1)

from vincent.datafactory import scoring
from vincent.datafactory.dedupe import MinHasher
from vincent.engine.reasoning import Calibrator, beta_gt_half
from vincent.engine.router import NeuralRouter, softmax
from vincent.evalab.runner import expert_utilization, paired_bootstrap, wilson
from vincent.training import algos, hpo, lora, merge
from vincent.training.estimator import SPECS, TrainPlan, estimate_memory, lora_params
from vincent.training.tinylm import TinyConfig, TinyLM, collate, generate, seq_logprob, token_logprobs
from vincent.training.trainer import Trainer, TrainerConfig, lr_at

D64 = torch.float64


class LogitModel(nn.Module):
    """model(ids) -> a free float64 logits tensor: lets gradcheck differentiate the losses w.r.t. the logits."""

    def __init__(self, Z):
        super().__init__()
        self.Z = Z                         # plain tensor (not a Parameter) so autograd sees the caller's graph

    def forward(self, ids):
        return self.Z


class FixedCodec:
    def __init__(self, ids, mask):
        self.ids, self.mask = ids, mask

    def collate(self, pairs):
        return self.ids, self.mask


def _gc(fn, *xs):
    return torch.autograd.gradcheck(fn, xs, eps=1e-6, atol=1e-5, rtol=1e-4)


def _ids_mask(B=2, T=5, V=7, seed=0):
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, V, (B, T), generator=g)
    mask = torch.zeros(B, T)
    mask[0, 2:] = 1
    mask[1, 3:4] = 1                       # row 1: short completion followed by padding
    return ids, mask


# ------------------------------------------------------------------ SFT / KD / DML
def test_sft_reference_gradcheck_and_padding_invariance():
    ids, mask = _ids_mask()
    Z = torch.randn(2, 5, 7, dtype=D64, requires_grad=True)
    loss, _ = algos.sft_loss(LogitModel(Z), ids, mask)
    lp = torch.log_softmax(Z[:, :-1], -1).gather(-1, ids[:, 1:, None]).squeeze(-1)
    ref = -(lp * mask[:, 1:]).sum() / mask[:, 1:].sum()
    assert loss.dtype == D64 and torch.allclose(loss, ref, atol=1e-12)
    _gc(lambda z: algos.sft_loss(LogitModel(z), ids, mask)[0], Z)
    # padding (mask=0) tokens/logits cannot change the loss
    Z2, ids2 = Z.detach().clone(), ids.clone()
    Z2[1, 4] += 100.0
    ids2[1, 4] = 3
    assert torch.allclose(algos.sft_loss(LogitModel(Z2), ids2, mask)[0], loss, atol=1e-12)


def test_kd_matches_explicit_kl_and_gradcheck():
    g = torch.Generator().manual_seed(1)
    s = torch.randn(2, 4, 6, dtype=D64, generator=g, requires_grad=True)
    t = [torch.randn(2, 4, 6, dtype=D64, generator=g) for _ in range(3)]
    mask = torch.tensor([[1, 1, 1, 0], [0, 1, 1, 1]], dtype=D64)
    gold = torch.randint(0, 6, (2, 4), generator=g)
    T = 2.0
    for mode in ("static", "entropy", "ce"):
        w = algos.teacher_weights(t, gold, mode, 0.7, [0.2, 0.3, 0.5] if mode == "static" else None)
        assert torch.allclose(w.sum(0), torch.ones(2, 4, dtype=w.dtype))
        P = sum(w[i][..., None] * F.softmax(z / T, -1) for i, z in enumerate(t))
        kl = F.kl_div(F.log_softmax(s / T, -1), P, reduction="none").sum(-1)        # KL(P || q)
        ref = T * T * (kl * mask).sum() / mask.sum()
        out = algos.multi_teacher_kd_loss(s, t, mask, gold, T=T, mode=mode, tau=0.7, static=[0.2, 0.3, 0.5])
        assert torch.allclose(out, ref.to(out.dtype), atol=1e-10), mode
    # entropy weights favour the confident teacher
    sharp, flat = torch.tensor([[[10.0, 0, 0]]]), torch.zeros(1, 1, 3)
    w = algos.teacher_weights([sharp, flat], None, "entropy", 1.0, None)
    assert w[0, 0, 0] > w[1, 0, 0]
    _gc(lambda x: algos.multi_teacher_kd_loss(x, t, mask, gold, T=T, mode="ce", ce_weight=0.5), s)
    # stability: huge logits stay finite
    assert torch.isfinite(algos.multi_teacher_kd_loss(s.detach() * 1e4, [z * 1e4 for z in t], mask, gold, T=1.0))


def test_dml_reference_gradcheck_and_detach():
    ids, mask = _ids_mask(seed=2)
    Z1, Z2 = (torch.randn(2, 5, 7, dtype=D64, requires_grad=True) for _ in range(2))
    alpha = 0.7
    total, _ = algos.dml_loss([LogitModel(Z1), LogitModel(Z2)], ids, mask, alpha=alpha)
    m = mask[:, 1:]

    def ce(z):
        return (F.cross_entropy(z[:, :-1].reshape(-1, 7), ids[:, 1:].reshape(-1), reduction="none").view_as(m) * m).sum() / m.sum()

    def kl(p_from, q):   # KL(softmax(p_from).detach || softmax(q))
        P = F.softmax(p_from[:, :-1].detach(), -1)
        return ((P * (P.log() - F.log_softmax(q[:, :-1], -1))).sum(-1) * m).sum() / m.sum()
    ref = ce(Z1) + alpha * kl(Z2, Z1) + ce(Z2) + alpha * kl(Z1, Z2)
    assert torch.allclose(total, ref, atol=1e-10)
    # gradient of the total w.r.t. peer 1 comes only from peer 1's own terms (peer 2's distribution is detached)
    g_tot = torch.autograd.grad(total, Z1)[0]
    g_own = torch.autograd.grad(ce(Z1) + alpha * kl(Z2, Z1), Z1)[0]
    assert torch.allclose(g_tot, g_own, atol=1e-12)
    # NB: a joint gradcheck of `total` must FAIL by design (each peer's target is a stop-gradient), so the per-peer
    # objective is checked instead: code gradient above == autograd of the explicit per-peer formula, which itself is
    # gradchecked here.
    _gc(lambda a: ce(a) + alpha * kl(Z2, a), Z1)


# ------------------------------------------------------------------ DPO
def test_dpo_formula_gradcheck_stability():
    g = torch.Generator().manual_seed(3)
    pc, pr, rc, rr = (torch.randn(5, dtype=D64, generator=g, requires_grad=True) for _ in range(4))
    beta, eps = 0.3, 0.1
    loss, margin = algos.dpo_loss(pc, pr, rc, rr, beta, eps)
    m = beta * ((pc - rc) - (pr - rr))
    ref = (-(1 - eps) * torch.log(torch.sigmoid(m)) - eps * torch.log(torch.sigmoid(-m))).mean()
    assert torch.allclose(loss, ref) and torch.allclose(margin, m.detach())
    # analytic gradient (eps=0): dL/dpc = -beta * sigmoid(-m) / B
    l0, _ = algos.dpo_loss(pc, pr, rc, rr, beta)
    gpc = torch.autograd.grad(l0, pc)[0]
    assert torch.allclose(gpc, -beta * torch.sigmoid(-m.detach()) / 5)
    _gc(lambda a, b: algos.dpo_loss(a, b, rc.detach(), rr.detach(), beta, eps)[0], pc, pr)
    # stability: |margin| = 1e4 -> finite (logsigmoid, not log(sigmoid))
    big = torch.tensor([1e5, -1e5], dtype=torch.float32)
    l, _ = algos.dpo_loss(big, -big, torch.zeros(2), torch.zeros(2), beta=0.1)
    assert torch.isfinite(l) and abs(float(l) - 1e4) < 1e-2          # margins +-2e4 -> losses 0 and 2e4
    lh, _ = algos.dpo_loss(*(x.half() for x in (pc.detach(), pr.detach(), rc.detach(), rr.detach())), beta)
    assert abs(float(lh) - float(l0)) < 5e-3


def test_dpo_step_uses_summed_logprobs_and_detached_reference():
    model, ref = TinyLM(TinyConfig(d=16, layers=1, heads=2, ff=32), seed=0), TinyLM(TinyConfig(d=16, layers=1, heads=2, ff=32), seed=1)
    batch = [("1+2=", "3", "4"), ("10+5=", "15", "16")]
    loss, mets = algos.dpo_step_loss(model, ref, batch, beta=0.2)
    loss.backward()
    assert all(p.grad is None for p in ref.parameters())
    ids, mk = collate([(p, c) for p, c, _ in batch])
    tl = token_logprobs(model, ids)
    assert torch.allclose(seq_logprob(model, ids, mk), (tl * mk[:, 1:]).sum(-1))
    ids_r, mk_r = collate([(p, r) for p, _, r in batch])
    with torch.no_grad():
        m = 0.2 * ((seq_logprob(model, ids, mk) - seq_logprob(ref, ids, mk)) - (seq_logprob(model, ids_r, mk_r) - seq_logprob(ref, ids_r, mk_r)))
    assert abs(float(loss) - float(-F.logsigmoid(m).mean())) < 1e-5


# ------------------------------------------------------------------ GRPO
def test_group_advantages():
    r = torch.tensor([[1.0, 0.0, 0.0, 1.0], [2.0, 2.0, 2.0, 2.0]])
    a = algos.group_advantages(r)
    assert torch.allclose(a[0], torch.tensor([0.5, -0.5, -0.5, 0.5]) / (0.5 + 1e-4))    # population std = 0.5 and torch.all(a[1] == 0)
    rl = algos.group_advantages(r, "rloo")
    assert torch.allclose(rl[0, 0], torch.tensor(1 - 1 / 3)) and torch.allclose(rl, r.shape[1] / (r.shape[1] - 1) * algos.group_advantages(r, "dr_grpo"))


def test_grpo_hand_example_token_normalisation_and_gradcheck():
    # one prompt, G=2 completions of different length; T=4 -> 3 target positions
    ids = torch.tensor([[1, 3, 4, 2], [1, 3, 2, 0]])
    mask = torch.tensor([[0, 0, 1, 1], [0, 0, 1, 0.]])                 # seq0: 2 completion tokens, seq1: 1 (+ pad)
    codec = FixedCodec(ids, mask)
    g = torch.Generator().manual_seed(4)
    Z = torch.randn(2, 4, 6, dtype=D64, generator=g, requires_grad=True)
    lp = torch.log_softmax(Z[:, :-1], -1).gather(-1, ids[:, 1:, None]).squeeze(-1).detach()
    old = lp + torch.tensor([[0.0, 0.5, -0.4], [0.0, -0.3, 0.0]], dtype=D64)   # ratios exp(-0.5)=.61 (clipped), exp(.4)
    R = torch.tensor([[1.0, 0.0]])
    loss, _ = algos.grpo_loss(LogitModel(Z), None, ["p"], [["a", "b"]], R, old_logp=old, clip=0.2, beta=0.0, codec=codec)
    A = 0.5 / (0.5 + 1e-4)                                          # advantages +A, -A (mean .5, population std .5)
    rho = torch.exp(lp - old)
    # hand PPO-clip, token level:  seq0 (A>0): t1 rho=e^-.5 -> min(rho A, .8A)=rho A ; t2 rho=e^.4=1.49 -> min(1.49A, 1.2A)=1.2A
    #                               seq1 (A<0): t1 rho=e^.3=1.35 -> min(-1.35A, -1.2A) = -1.35A
    hand = -(rho[0, 1] * A + 1.2 * A + (-rho[1, 1] * A)) / 3          # token-level mean over 3 completion tokens
    assert torch.allclose(loss, hand, atol=1e-6)
    per_seq = -((rho[0, 1] * A + 1.2 * A) / 2 + (-rho[1, 1] * A) / 1) / 2
    assert not torch.allclose(loss, per_seq, atol=1e-3)            # documents: NOT the per-sequence normalisation
    # on-policy (old=None): ratio=1 -> gradient = -A * grad log p / N_tokens (vanilla policy gradient)
    l1, _ = algos.grpo_loss(LogitModel(Z), None, ["p"], [["a", "b"]], R, beta=0.0, codec=codec)
    lpZ = torch.log_softmax(Z[:, :-1], -1).gather(-1, ids[:, 1:, None]).squeeze(-1)
    pg = -(torch.tensor([[A], [-A]], dtype=D64) * lpZ * mask[:, 1:]).sum() / 3
    assert torch.allclose(torch.autograd.grad(l1, Z)[0], torch.autograd.grad(pg, Z)[0], atol=1e-10)
    # k3 KL: 0 when ref == policy, > 0 otherwise
    _, m0 = algos.grpo_loss(LogitModel(Z), LogitModel(Z.detach().clone()), ["p"], [["a", "b"]], R, codec=codec)
    _, m1 = algos.grpo_loss(LogitModel(Z), LogitModel(Z.detach() + torch.randn(2, 4, 6, dtype=D64, generator=g)), ["p"], [["a", "b"]], R, codec=codec)
    assert abs(m0["kl"]) < 1e-12 and m1["kl"] > 0
    refm = LogitModel(Z.detach() + 0.3)
    _gc(lambda z: algos.grpo_loss(LogitModel(z), refm, ["p"], [["a", "b"]], R, old_logp=old, codec=codec)[0], Z)


# ------------------------------------------------------------------ TinyLM invariants
@pytest.mark.parametrize("n_experts", [0, 4])
def test_causal_mask_padding_and_alignment(n_experts):
    m = TinyLM(TinyConfig(d=32, layers=2, heads=4, ff=64, n_experts=n_experts, top_k=2), seed=0).eval()
    g = torch.Generator().manual_seed(5)
    ids = torch.randint(3, 50, (1, 10), generator=g)
    ids2 = ids.clone()
    ids2[0, 6:] = torch.randint(3, 50, (4,), generator=g)
    with torch.no_grad():
        a, b = m(ids), m(ids2)
    assert torch.allclose(a[:, :6], b[:, :6], atol=1e-5) and not torch.allclose(a[:, 6:], b[:, 6:])
    # token_logprobs[t] = log p(ids[t+1] | ids[:t+1]) computed on the prefix alone
    with torch.no_grad():
        tl = token_logprobs(m, ids)
        for t in (0, 4, 8):
            pre = torch.log_softmax(m(ids[:, :t + 1])[0, -1], -1)[ids[0, t + 1]]
            assert abs(float(pre) - float(tl[0, t])) < 1e-5
    # right padding of a short row (batched with a long one) leaves its seq_logprob unchanged
    pairs = [("1+2=", "3"), ("123+456=", "579 and more")]
    with torch.no_grad():
        ids_b, mk_b = collate(pairs)
        ids_1, mk_1 = collate(pairs[:1])
        assert abs(float(seq_logprob(m, ids_b, mk_b)[0]) - float(seq_logprob(m, ids_1, mk_1)[0])) < 1e-5
        loss_b, mb = algos.sft_loss(m, ids_b[:1], mk_b[:1])
        loss_1, m1 = algos.sft_loss(m, ids_1, mk_1)
        assert abs(mb["ce"] - m1["ce"]) < 1e-5
        # FINDING (documented, not fixed): the MoE load-balancing aux loss is averaged over ALL positions, pads included,
        # so for MoE the total loss (CE + aux_coef*aux) depends on padding; the CE part does not.
        assert (abs(float(loss_b) - float(loss_1)) > 1e-6) == bool(n_experts)


def test_moe_gating_and_aux_loss():
    c = TinyConfig(d=16, layers=1, heads=2, ff=32, n_experts=3, top_k=3)
    blk = TinyLM(c, seed=0).blocks[0].moe
    x = torch.randn(2, 5, 16)
    out = blk(x)
    h = x.reshape(-1, 16)
    p = F.softmax(blk.router(h), -1)
    dense = sum(p[:, e:e + 1] * blk.down[e](F.gelu(blk.up[e](h))) for e in range(3))
    assert torch.allclose(out.reshape(-1, 16), dense, atol=1e-5)      # top_k = E -> exact softmax mixture
    f = F.one_hot(p.argmax(-1), 3).float().mean(0)
    assert torch.allclose(blk.aux, 3 * (f * p.mean(0)).sum())
    nn.init.zeros_(blk.router.weight)                                  # uniform router -> aux = 1 (its minimum)
    blk(x)
    assert abs(float(blk.aux) - 1.0) < 1e-6


def test_generate_batched_equals_single_and_respects_max_len():
    m = TinyLM(TinyConfig(d=32, layers=1, heads=2, ff=64, max_len=24), seed=0)
    ps = ["1+2=", "123+456="]
    assert generate(m, ps, 6) == [generate(m, [p], 6)[0] for p in ps]
    out = generate(m, ["1234567890+12345="], max_new=20)           # 1+17 prompt tokens + 20 > max_len 24
    assert len(out[0][0]) <= 24 - 18 + 1


# ------------------------------------------------------------------ LoRA / NF4
def test_lora_init_merge_equivalence_and_trainable_set():
    base = nn.Sequential(nn.Linear(8, 6))
    x = torch.randn(4, 8)
    y0 = base(x)
    m = copy.deepcopy(base)
    lora.apply_lora(m, targets=("0",), r=2, alpha=6)
    layer = m[0]
    assert torch.allclose(m(x), y0)                                   # B=0 -> identical function at init
    nn.init.normal_(layer.B)
    assert {n for n, p in m.named_parameters() if p.requires_grad} == {"0.A", "0.B"}
    y1 = m(x)
    assert torch.allclose(y1, y0 + x @ (3.0 * layer.B @ layer.A).t(), atol=1e-6)   # scale = alpha/r = 3
    layer.merge()
    assert torch.allclose(m(x), y1, atol=1e-5)
    q = copy.deepcopy(base)
    lora.apply_lora(q, targets=("0",), r=2, alpha=6, quantize=True)
    nn.init.normal_(q[0].B)
    yq = q(x)
    q[0].merge()                                                       # documented no-op for quantized layers
    assert not q[0].merged and torch.allclose(q(x), yq)


def _nf4_reference():
    """Dettmers et al. create_normal_map(offset=0.9677083): 8 positive, 7 negative N(0,1) quantiles + exact 0, / max."""
    off = 0.9677083
    pos = st.norm.ppf(np.linspace(off, 0.5, 9)[:-1])
    neg = -st.norm.ppf(np.linspace(off, 0.5, 8)[:-1])
    v = np.sort(np.concatenate([pos, [0.0], neg]))
    return v / np.abs(v).max()


def test_nf4_codebook_and_quantiser_properties():
    cb = lora.NF4.double().numpy()
    assert len(cb) == 16 and np.all(np.diff(cb) > 0) and cb[0] == -1 and cb[-1] == 1 and 0.0 in cb
    assert np.abs(cb - _nf4_reference()).max() < 1e-6
    w = torch.randn(7, 33)                                             # 231 elements: not a multiple of 64 -> padding path
    idx, sc, shape, pad = lora.nf4_quantize(w)
    rec = lora.nf4_dequantize(idx, sc, shape, pad)
    assert rec.shape == w.shape and pad == (-231) % 64
    half_gap = float(np.diff(cb).max() / 2)
    flat = torch.nn.functional.pad(w.flatten(), (0, pad)).view(-1, 64)
    err = torch.nn.functional.pad((rec - w).flatten(), (0, pad)).view(-1, 64).abs()
    assert torch.all(err <= sc[:, None] * half_gap + 1e-6)           # nearest-codeword bound
    assert torch.allclose(rec.flatten()[flat.flatten()[:231].abs().argmax()].abs(), w.abs().max())   # absmax exact
    idx2, *_ = lora.nf4_quantize(rec)
    assert torch.equal(idx2, idx)                                      # idempotent


# ------------------------------------------------------------------ merging
def test_slerp_properties():
    g = torch.Generator().manual_seed(6)
    a = torch.randn(50, generator=g, dtype=D64)
    b = torch.randn(50, generator=g, dtype=D64)
    b = b / b.norm() * a.norm()
    om = torch.acos(a @ b / a.norm() ** 2)
    for t in (0.0, 0.25, 0.5, 0.9, 1.0):
        s = merge.slerp_tensor(a, b, t)
        assert abs(float(s.norm() - a.norm())) < 1e-9                  # equal norms -> norm preserved
        ang = torch.acos(torch.clamp(s @ a / (s.norm() * a.norm()), -1, 1))
        assert abs(float(ang - t * om)) < 1e-7                         # constant angular speed
    assert torch.allclose(merge.slerp_tensor(a, 2 * a, 0.5), 1.5 * a)  # colinear -> LERP fallback


def _ties_reference(base, tvs, density, lam):
    out = base.clone()
    T = []
    for tv in tvs:
        k = int(round(density * tv.numel()))
        keep = torch.zeros_like(tv, dtype=torch.bool)
        keep[tv.abs().argsort(descending=True)[:k]] = True
        T.append(tv * keep)
    T = torch.stack(T)
    for j in range(base.numel()):
        col = T[:, j]
        s = torch.sign(col.sum())
        agree = [v for v in col.tolist() if v != 0 and math.copysign(1, v) == s]
        out[j] += lam * (sum(agree) / len(agree) if agree else 0.0)
    return out


def test_ties_hand_example_dare_unbiased_task_arithmetic():
    base = {"w": torch.zeros(4)}
    m1, m2, m3 = ({"w": torch.tensor(v)} for v in ([1.0, -2.0, 0.5, 3.0], [-1.0, 1.0, 0.2, 2.0], [2.0, -1.0, -0.1, -4.0]))
    # density 1 by hand: col0 [1,-1,2] sum 2>0 -> mean(1,2)=1.5 ; col1 [-2,1,-1] -> mean(-2,-1)=-1.5 ;
    #                    col2 [.5,.2,-.1] -> mean(.5,.2)=.35 ; col3 [3,2,-4] sum 1>0 -> mean(3,2)=2.5
    out = merge.ties(base, [m1, m2, m3], density=1.0)["w"]
    assert torch.allclose(out, torch.tensor([1.5, -1.5, 0.35, 2.5]))
    for dens in (0.5, 0.75):
        got = merge.ties(base, [m1, m2, m3], density=dens, lam=0.8)["w"]
        assert torch.allclose(got, _ties_reference(base["w"], [m1["w"], m2["w"], m3["w"]], dens, 0.8))
    tv = {"w": torch.randn(2000)}
    mean = sum(merge.dare({"w": torch.zeros(2000)}, [tv], drop=0.7, seed=s)["w"] for s in range(200)) / 200
    assert float((mean - tv["w"]).abs().mean()) < 0.1 * float(tv["w"].abs().mean())   # E[DARE] = tau
    assert torch.allclose(merge.task_arithmetic(base, [m1, m2], lam=0.5)["w"], 0.5 * (m1["w"] + m2["w"]))


# ------------------------------------------------------------------ trainer
def _lin_setup(seed=0):
    torch.manual_seed(seed)
    model = nn.Linear(3, 1)
    g = torch.Generator().manual_seed(7)
    X, Y = torch.randn(8, 3, generator=g), torch.randn(8, 1, generator=g)
    return model, X, Y


def test_lr_schedule_values():
    c = TrainerConfig(steps=110, lr=1.0, warmup=10, min_lr_frac=0.1)
    assert lr_at(0, c) == pytest.approx(0.1) and lr_at(9, c) == pytest.approx(1.0) and lr_at(10, c) == pytest.approx(1.0)
    assert lr_at(60, c) == pytest.approx(0.55) and lr_at(110, c) == pytest.approx(0.1) and lr_at(500, c) == pytest.approx(0.1)


def test_grad_accumulation_equals_full_batch_and_metric_average():
    outs = []
    for accum, bs in ((1, 8), (4, 2)):
        model, X, Y = _lin_setup()
        losses = []

        def loss_fn(m, b):
            l = F.mse_loss(m(b[0]), b[1])
            losses.append(float(l))
            return l, {"mse": float(l)}
        tr = Trainer(model, loss_fn, lambda i, bs=bs: (X[(i * bs) % 8:(i * bs) % 8 + bs], Y[(i * bs) % 8:(i * bs) % 8 + bs]),
                     TrainerConfig(steps=1, lr=0.1, warmup=0, grad_clip=0.0, accum=accum, log_every=1))
        tr.opt = torch.optim.SGD(tr.params, lr=0.1)
        tr.train(resume="none")
        outs.append((torch.cat([p.detach().flatten() for p in model.parameters()]), tr.history[-1], losses))
    assert torch.allclose(outs[0][0], outs[1][0], atol=1e-6)
    assert outs[1][1]["mse"] == pytest.approx(sum(outs[1][2]) / 4) and outs[1][1]["loss"] == pytest.approx(outs[0][1]["loss"], rel=1e-5)


def test_clipping_bounds_update():
    model, X, Y = _lin_setup()
    w0 = torch.cat([p.detach().flatten() for p in model.parameters()])
    tr = Trainer(model, lambda m, b: (1e3 * F.mse_loss(m(b[0]), b[1]), {}), lambda i: (X, Y),
                 TrainerConfig(steps=1, lr=1.0, warmup=0, grad_clip=0.5))
    tr.opt = torch.optim.SGD(tr.params, lr=1.0)
    tr.train(resume="none")
    w1 = torch.cat([p.detach().flatten() for p in model.parameters()])
    assert float((w1 - w0).norm()) == pytest.approx(0.5, rel=1e-5)


class _CPUScalerTrainer(Trainer):
    def _make_scaler(self):
        return torch.amp.GradScaler("cpu", init_scale=2.0 ** 16)


def test_gradscaler_overflow_step_is_skipped_and_scale_backs_off():
    """Regression: before the fix an inf step skipped scaler.update(); the next unscale_ raised RuntimeError and the
    scale never decreased."""
    model, X, Y = _lin_setup()
    tr = _CPUScalerTrainer(model, lambda m, b: (F.mse_loss(m(X), Y) * b, {}), lambda i: float("inf") if i == 0 else 1.0,
                           TrainerConfig(steps=3, lr=0.1, warmup=0, grad_clip=1.0, log_every=1))
    w0 = torch.cat([p.detach().flatten() for p in model.parameters()])
    tr.train(resume="none")
    w1 = torch.cat([p.detach().flatten() for p in model.parameters()])
    assert torch.isfinite(w1).all() and not torch.equal(w0, w1) and tr.step == 3


@pytest.mark.parametrize("use_dir", [True, False])
def test_early_stopping_restores_best_weights(tmp_path, use_dir):
    model, X, Y = _lin_setup()
    snaps, vals = [], iter([1.0, 0.5, 0.4, 0.3, 0.2])

    def ev(m):
        snaps.append({k: v.clone() for k, v in m.state_dict().items()})
        return next(vals)
    tr = Trainer(model, lambda m, b: (F.mse_loss(m(X), Y), {}), lambda i: None,
                 TrainerConfig(steps=50, lr=0.05, warmup=0, eval_every=2, patience=2, mode="max", ckpt_every=1000),
                 ckpt_dir=tmp_path if use_dir else None, eval_fn=ev)
    out = tr.train(resume="none")
    assert out["stopped_early"] and out["best"] == 1.0
    assert all(torch.equal(model.state_dict()[k], snaps[0][k]) for k in snaps[0])


def test_hpo_nan_trial_is_never_promoted():
    def obj(c, b):
        return float("nan") if c["lr"] > 3e-3 else c["lr"] * 1000
    r = hpo.successive_halving(obj, {"lr": ("log", 1e-4, 1e-2)}, n_configs=9, min_budget=1, eta=3, max_budget=9, seed=0)
    assert math.isfinite(r["best_score"]) and r["best_config"]["lr"] <= 3e-3


# ------------------------------------------------------------------ numpy router
def test_router_manual_backprop_matches_finite_differences():
    r = NeuralRouter(["a", "b", "c"], dim=6, hidden=5, seed=0)
    rng = np.random.default_rng(0)
    X, y, w = rng.normal(size=(7, 6)), rng.integers(0, 3, 7), rng.uniform(0.5, 2, 7)
    r.p = {k: v.astype(np.float64) for k, v in r.p.items()}
    r.p["b1"] = rng.normal(size=5) * 0.1
    r._m = {k: np.zeros_like(v) for k, v in r.p.items()}
    r._v = {k: np.zeros_like(v) for k, v in r.p.items()}
    p0 = {k: v.copy() for k, v in r.p.items()}
    l2 = 0.03

    def L(p):
        h = np.maximum(X @ p["W1"] + p["b1"], 0)
        P = softmax(h @ p["W2"] + p["b2"])
        return -(w * np.log(P[np.arange(7), y] + 1e-9)).mean() + 0.5 * l2 * ((p["W1"] ** 2).sum() + (p["W2"] ** 2).sum())
    r._step(X, y, 1e-3, l2, w)
    worst = 0.0
    for k in p0:
        g_an = r._m[k] / 0.1                                           # first Adam step from zero state: m = 0.1 g
        g_fd = np.zeros_like(p0[k])
        for i in np.ndindex(p0[k].shape):
            for sgn in (1, -1):
                q = {kk: vv.copy() for kk, vv in p0.items()}
                q[k][i] += sgn * 1e-6
                g_fd[i] += sgn * L(q) / 2e-6
        worst = max(worst, np.abs(g_an - g_fd).max() / (np.abs(g_fd).max() + 1e-12))
    assert worst < 1e-5


def test_temperature_scaling_grid_is_near_optimal():
    r = NeuralRouter(["a", "b"], dim=4, hidden=0)
    rng = np.random.default_rng(1)
    z = rng.normal(size=(400, 2)) * 4
    y = (rng.random(400) < softmax(z / 2.5)[:, 1]).astype(int)              # true temperature 2.5
    r._logits = lambda X, keep=False: z
    r.emb.embed_many = lambda t: np.zeros((400, 4))
    T = r.calibrate(["x"] * 400, [["a", "b"][i] for i in y])
    nll = lambda t: -np.log(softmax(z, t)[np.arange(400), y] + 1e-9).mean()   # noqa: E731
    opt = so.minimize_scalar(lambda lt: nll(math.exp(lt)), bounds=(math.log(.2), math.log(10)), method="bounded")
    assert abs(math.log(T) - opt.x) < 0.035 and nll(T) - opt.fun < 1e-3


# ------------------------------------------------------------------ reasoning statistics
def test_beta_gt_half_vs_scipy():
    err = max(abs(beta_gt_half(k, n) - st.beta.sf(0.5, k + 1, n - k + 1)) for n in range(1, 31) for k in range(n + 1))
    assert err < 5e-4


def test_platt_calibrator_reaches_mle():
    rng = np.random.default_rng(2)
    conf = rng.uniform(0.3, 0.95, 3000)
    x = Calibrator._logit(conf)
    y = (rng.random(3000) < 1 / (1 + np.exp(-(0.6 * x - 0.4)))).astype(float)
    c = Calibrator().fit(conf, y)
    nll = lambda ab: np.mean(np.logaddexp(0, ab[0] * x + ab[1]) - y * (ab[0] * x + ab[1]))   # noqa: E731
    opt = so.minimize(nll, [1.0, 0.0], method="BFGS")
    assert nll([c.a, c.b]) - opt.fun < 1e-5 and abs(c.a - opt.x[0]) < 0.02 and abs(c.b - opt.x[1]) < 0.02


# ------------------------------------------------------------------ eval statistics
def test_wilson_matches_scipy_and_exact_coverage():
    for k, n in ((0, 10), (3, 10), (50, 100), (99, 100)):
        lo, hi = wilson(k, n, z=st.norm.ppf(0.975))
        ci = st.binomtest(k, n).proportion_ci(0.95, method="wilson")
        assert abs(lo - ci.low) < 1e-9 and abs(hi - ci.high) < 1e-9
    n = 50
    ks = np.arange(n + 1)
    cis = [wilson(int(k), n) for k in ks]
    covs = []
    for p in np.linspace(0.05, 0.95, 37):
        pmf = st.binom.pmf(ks, n, p)
        covs.append(sum(pm for pm, (lo, hi) in zip(pmf, cis) if lo <= p <= hi))
    assert 0.93 < np.mean(covs) < 0.97 and min(covs) > 0.88


def test_paired_bootstrap_coverage_simulation():
    rng = random.Random(0)
    hits, reps = 0, 120
    for r in range(reps):
        a = [float(rng.random() < 0.6) for _ in range(40)]
        b = [float(rng.random() < 0.5) for _ in range(40)]
        ci = paired_bootstrap(a, b, iters=400, seed=r)
        hits += ci["lo"] <= 0.1 <= ci["hi"]
    assert hits / reps > 0.85


def test_expert_utilization_gini_entropy():
    def gini_ref(x):
        x = np.asarray(x, float)
        return np.abs(x[:, None] - x[None, :]).sum() / (2 * len(x) ** 2 * x.mean())
    rng = np.random.default_rng(3)
    a = rng.integers(0, 6, 500).tolist()
    u = expert_utilization(a, 6)
    cnt = np.bincount(a, minlength=6)
    assert u["gini"] == pytest.approx(gini_ref(cnt)) and u["norm_entropy"] == pytest.approx(st.entropy(cnt) / math.log(6))
    one = expert_utilization([2] * 10, 4)
    assert one["gini"] == pytest.approx(3 / 4) and one["norm_entropy"] == 0 and one["dead_frac"] == 0.75
    assert expert_utilization(list(range(4)) * 5, 4)["gini"] == pytest.approx(0) and expert_utilization(list(range(4)) * 5, 4)["norm_entropy"] == pytest.approx(1)


# ------------------------------------------------------------------ MinHash / scoring / estimator
def test_minhash_jaccard_estimate_unbiased_on_random_sets():
    rng = np.random.default_rng(4)
    for J in (0.2, 0.5, 0.8):
        ests = []
        for t in range(40):
            mh = MinHasher(128, seed=t)
            inter = int(round(2 * 150 * J / (1 + J)))                     # |A|=|B|=150, |A&B| = 2nJ/(1+J)
            u = rng.choice(2 ** 32, 300 - inter, replace=False)
            A, B = set(u[:150].tolist()), set(u[:inter].tolist()) | set(u[150:].tolist())
            Jt = len(A & B) / len(A | B)
            ests.append(np.mean(mh.signature(A) == mh.signature(B)) - Jt)
        assert abs(np.mean(ests)) < 0.02 and np.std(ests) < 2.5 * math.sqrt(J * (1 - J) / 128)


def test_scoring_jeffreys_and_ridge():
    assert scoring.empirical_difficulty(3, 8) == pytest.approx(1 - 3.5 / 9)
    ps = ["a b c", "prove that x+1=2 for every x", "1+1", "compute 123*456 then add 7\nthen", "x"]
    d = [0.1, 0.9, 0.2, 0.6, 0.3]
    m = scoring.DifficultyModel(lam=0.5).fit(ps, d)
    X = np.stack([scoring.prompt_features(p) for p in ps])
    Xa = np.vstack([X, math.sqrt(0.5) * np.eye(X.shape[1])])
    w_ref = np.linalg.lstsq(Xa, np.concatenate([d, np.zeros(X.shape[1])]), rcond=None)[0]
    assert np.allclose(m.w, w_ref, atol=1e-8)


def test_estimator_param_counts_and_lora_accounting():
    published = {"Qwen3-0.6B": 0.6, "Qwen3-1.7B": 1.7, "Qwen3-4B": 4.0, "Qwen3-8B": 8.2, "Qwen3-14B": 14.8, "Qwen3-32B": 32.8,
                 "Qwen3-30B-A3B": 30.5, "Qwen3-235B-A22B": 235.0}
    for k, v in published.items():
        assert abs(SPECS[k].params()["total"] / 1e9 - v) / v < 0.03, k
    assert abs(SPECS["Qwen3-30B-A3B"].params()["active"] / 1e9 - 3.3) < 0.1
    assert abs(SPECS["Qwen3-235B-A22B"].params()["active"] / 1e9 - 22) < 0.5
    s = SPECS["Qwen3-32B"]
    plan = TrainPlan(method="lora", lora_r=64)
    n = lora_params(s, 64, "all_linear")
    mem = estimate_memory(s, plan)
    assert mem["gb"]["optimizer"] == pytest.approx(round(8.0 * n / 2 ** 30, 1))   # m, v only: no fp32 master for fp32 adapters
    # full FT bf16 mixed: 2 (w) + 2 (g) + 8 (m,v) + 4 (master) = 16 B / param
    full = estimate_memory(s, TrainPlan(method="full"))
    N = s.params()["total"]
    assert full["gb"]["weights"] + full["gb"]["grads"] + full["gb"]["optimizer"] == pytest.approx(16 * N / 2 ** 30, rel=0.01)
