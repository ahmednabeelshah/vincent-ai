"""Deterministic fixture, group-disjoint splits, evaluation, and statistical helpers.

Public synthetic CPU-only testbed built on the real VincentNativeLM class.
No private checkpoints, external corpora, or GPU dependencies.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import statistics
import time
from typing import Dict, List, Sequence, Tuple

import torch
from torch import nn
from torch.nn import functional as F

from vincent.neural_fusion.vincent_native.architecture import CHECKPOINT_SCHEMA, VincentNativeLM

SEEDS: Tuple[int, ...] = (17, 37, 53, 73, 97)
DOMAINS: Tuple[str, ...] = ("add_mod", "and_mod", "xor_mod", "affine_mod")
RETENTION_DOMAIN: int = 4
VOCAB_SIZE: int = 64
D_MODEL: int = 24
NUM_HEADS: int = 4
KV_LATENT_DIM: int = 12
NUM_LAYERS: int = 2
MAX_SEQ_LEN: int = 8
ANSWER_OFFSET: int = 32
EOS_TOKEN: int = 55
DOMAIN_TOKEN_OFFSET: int = 48
SCRATCH_TOKEN_OFFSET: int = 56  # 4 tokens (56..59) for intermediate LSB/bit state
BATCH_SIZE: int = 32
PARENT_STEPS: int = 220
DONOR_STEPS: int = 320
TRAIN_STEPS: int = 220
LR: float = 0.008
T_CRIT_DF4: float = 2.776445

PEER_DIMS: Tuple[Tuple[int, int], ...] = ((20, 20), (18, 22), (22, 18))


def make_group_disjoint_splits(split_seed: int = 20261221) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Partition unordered operand pairs {a, b} (a, b in 0..15) into disjoint train/dev/test."""
    pairs = [(a, b) for a in range(16) for b in range(a, 16)]  # 136 unordered groups
    perm = torch.randperm(len(pairs), generator=torch.Generator().manual_seed(split_seed)).tolist()

    def expand(ids: Sequence[int]) -> torch.Tensor:
        out: List[int] = []
        for idx in ids:
            a, b = pairs[idx]
            out.append(16 * a + b)
            if a != b:
                out.append(16 * b + a)
        return torch.tensor(out, dtype=torch.long)

    return expand(perm[:84]), expand(perm[84:110]), expand(perm[110:])


def group_keys(codes: torch.Tensor) -> torch.Tensor:
    a, b = codes // 16, codes % 16
    return torch.minimum(a, b) * 16 + torch.maximum(a, b)


def split_digest(tr: torch.Tensor, dv: torch.Tensor, te: torch.Tensor) -> str:
    payload = {"train": tr.tolist(), "dev": dv.tolist(), "test": te.tolist()}
    return hashlib.sha256(json.dumps(payload, separators=(",", ":")).encode()).hexdigest()


def domain_target(a: torch.Tensor, b: torch.Tensor, domain: int) -> torch.Tensor:
    if domain == 0:
        return (a + b) % 4
    if domain == 1:
        return (a & b) % 4
    if domain == 2:
        return (a ^ b) % 4
    if domain == 3:
        return (2 * a + b) % 4
    if domain == 4:
        # Retention depends on operand a only, sharing answer tokens 32..35
        return (3 * a + 1) % 4
    raise ValueError(f"Unknown domain: {domain}")


def domain_scratch_token(a: torch.Tensor, b: torch.Tensor, domain: int) -> torch.Tensor:
    """Verified intermediate computational bit-state token (in 56..59) for two-step reasoning."""
    if domain == 0:
        # Carry-relevant LSB pair: ((a&1) << 1) | (b&1)
        val = ((a & 1) << 1) | (b & 1)
    elif domain == 1:
        # Masked LSB interaction: ((a&1)&(b&1)) | (((a>>1)&(b>>1))<<1)
        val = ((a & b) & 3)
    elif domain == 2:
        # Bitwise parity split: ((a^b)&1) | ((((a>>1)^(b>>1))&1)<<1)
        val = ((a ^ b) & 3)
    elif domain == 3:
        # Shifted term 2a mod 4
        val = (2 * a) % 4
    else:
        val = a % 4
    return val + SCRATCH_TOKEN_OFFSET


def make_panel(codes: torch.Tensor, domain: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (prompt_ids [N,3], answer_tok [N], scratch_tok [N])."""
    a, b = codes // 16, codes % 16
    x = torch.stack((a, b + 16, torch.full_like(a, DOMAIN_TOKEN_OFFSET + domain)), dim=1)
    y = domain_target(a, b, domain) + ANSWER_OFFSET
    s = domain_scratch_token(a, b, domain)
    return x, y, s


def make_multi_panel(codes: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    xs, ys, ss, ds = [], [], [], []
    for k in range(len(DOMAINS)):
        x, y, s = make_panel(codes, k)
        xs.append(x)
        ys.append(y)
        ss.append(s)
        ds.append(torch.full_like(y, k))
    return torch.cat(xs), torch.cat(ys), torch.cat(ss), torch.cat(ds)


def split_retention_anchors(codes: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Split retention train unordered groups 50/50 into disjoint CE and KL anchors."""
    gk = group_keys(codes)
    uniq = gk.unique(sorted=True)
    ce_mask = (gk[:, None] == uniq[::2]).any(dim=1)
    return codes[ce_mask], codes[~ce_mask]


def create_native_model(seed: int) -> VincentNativeLM:
    """Create a deterministic VincentNativeLM with heterogeneous frozen INT8 peers."""
    torch.manual_seed(seed)
    specs = [
        [
            dict(
                repo=f"nlb-fixture/l{layer}.b{idx}",
                revision="fixture",
                kind="matrix_proj",
                in_dim=PEER_DIMS[idx][0],
                out_dim=PEER_DIMS[idx][1],
            )
            for idx in range(len(PEER_DIMS))
        ]
        for layer in range(NUM_LAYERS)
    ]
    model = VincentNativeLM(
        dict(
            schema=CHECKPOINT_SCHEMA,
            source_backbone=None,
            vocab_size=VOCAB_SIZE,
            d_model=D_MODEL,
            num_heads=NUM_HEADS,
            kv_latent_dim=KV_LATENT_DIM,
            max_seq_len=MAX_SEQ_LEN,
            layer_peer_specs=specs,
            top_k=len(PEER_DIMS),
            use_int8_peer_weights=True,
        )
    )
    with torch.no_grad():
        for _, peer in model.iter_peers():
            peer.weight_q.copy_(torch.randint(-10, 11, peer.weight_q.shape, dtype=torch.int8))
            peer.weight_scale.fill_(0.05)
    return model


def forward_last_logits(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    return model(x)["logits"][:, -1, :]


def seq_task_loss(model: nn.Module, x: torch.Tensor, y: torch.Tensor, *, answer_only: bool = False) -> torch.Tensor:
    """Standard 2-token target loss (answer token + EOS=55)."""
    if answer_only:
        z = forward_last_logits(model, x)
        return F.cross_entropy(z, y)
    eos = torch.full_like(y, EOS_TOKEN)
    seq = torch.cat((x, y[:, None]), dim=1)
    z = model(seq)["logits"][:, 2:, :]  # predicts y from pos 2, EOS from pos 3
    tgt = torch.stack((y, eos), dim=1)
    return F.cross_entropy(z.reshape(-1, VOCAB_SIZE), tgt.reshape(-1))


def scratch_task_loss(
    model: nn.Module,
    x: torch.Tensor,
    s: torch.Tensor,
    y: torch.Tensor,
    *,
    scratch_weight: float = 0.35,
) -> torch.Tensor:
    """Predict (scratch_tok, answer_tok, EOS) with answer-prioritized weighting."""
    eos = torch.full_like(y, EOS_TOKEN)
    seq = torch.cat((x, s[:, None], y[:, None]), dim=1)  # len 5
    z = model(seq)["logits"][:, 2:, :]  # len 3: predicts s, y, eos
    tgt = torch.stack((s, y, eos), dim=1)
    per = F.cross_entropy(z.reshape(-1, VOCAB_SIZE), tgt.reshape(-1), reduction="none").reshape(x.shape[0], 3)
    weights = per.new_tensor([scratch_weight, 1.0, 0.5])
    return (per * weights).sum(dim=1).mean() / weights.sum()


def trainable_params(model: nn.Module) -> List[nn.Parameter]:
    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        raise ValueError("Model has no trainable parameters")
    if not all(isinstance(p, nn.Parameter) and p.is_leaf for p in params):
        raise ValueError("All trainable parameters must be leaf nn.Parameters")
    return params


def count_trainable(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def snapshot_state(model: nn.Module) -> Dict[str, torch.Tensor]:
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def assert_parent_untouched(
    parent_state: Dict[str, torch.Tensor],
    candidate_state: Dict[str, torch.Tensor],
    *,
    allowed_changed: Sequence[str] = (),
) -> bool:
    allowed = set(allowed_changed)
    for k, v in parent_state.items():
        if k in allowed:
            continue
        if k not in candidate_state:
            raise AssertionError(f"Missing parent tensor: {k}")
        if not torch.equal(v, candidate_state[k]):
            raise AssertionError(f"Parent tensor mutated unexpectedly: {k}")
    return True


def train_plain(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    *,
    seed: int,
    steps: int,
    lr: float = LR,
    batch_size: int = BATCH_SIZE,
) -> Dict[str, float]:
    params = trainable_params(model)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    gen = torch.Generator().manual_seed(seed)
    model.train()
    t0 = time.process_time()
    for _ in range(steps):
        ix = torch.randint(x.shape[0], (batch_size,), generator=gen)
        opt.zero_grad(set_to_none=True)
        loss = seq_task_loss(model, x[ix], y[ix])
        if not torch.isfinite(loss):
            raise RuntimeError("Nonfinite loss during plain training")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
    model.eval()
    return {
        "steps": float(steps),
        "trainable": float(sum(p.numel() for p in params)),
        "cpu_s": float(time.process_time() - t0),
    }


@torch.no_grad()
def evaluate_panel(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> Dict[str, object]:
    """Evaluate forced-choice reasoning (32..35), exact 2-token greedy (y, EOS), CE, and prior entropy."""
    model.eval()
    z = forward_last_logits(model, x)
    ans_logits = z[:, ANSWER_OFFSET : ANSWER_OFFSET + 4]
    pred_ans = ans_logits.argmax(dim=-1) + ANSWER_OFFSET
    reasoning_bits = (pred_ans == y).int()

    first = z.argmax(dim=-1)
    second = forward_last_logits(model, torch.cat((x, first[:, None]), dim=1)).argmax(dim=-1)
    exact_bits = ((first == y) & (second == EOS_TOKEN)).int()

    counts = torch.bincount(pred_ans - ANSWER_OFFSET, minlength=4).float()
    probs = counts / counts.sum().clamp_min(1.0)
    nz = probs[probs > 0]
    norm_entropy = float(-(nz * nz.log()).sum().item() / math.log(4.0))

    return {
        "reasoning": float(reasoning_bits.float().mean().item()),
        "exact": float(exact_bits.float().mean().item()),
        "ce": float(F.cross_entropy(z, y).item()),
        "prior_entropy": norm_entropy,
        "reasoning_bits": reasoning_bits.tolist(),
        "exact_bits": exact_bits.tolist(),
    }


@torch.no_grad()
def evaluate_all_domains(
    model: nn.Module,
    codes: torch.Tensor,
) -> Dict[str, object]:
    per_domain: Dict[str, Dict[str, object]] = {}
    for idx, name in enumerate(DOMAINS):
        x, y, _ = make_panel(codes, idx)
        per_domain[name] = evaluate_panel(model, x, y)
    rx, ry, _ = make_panel(codes, RETENTION_DOMAIN)
    ret = evaluate_panel(model, rx, ry)
    macro_reasoning = statistics.mean(float(per_domain[d]["reasoning"]) for d in DOMAINS)
    macro_exact = statistics.mean(float(per_domain[d]["exact"]) for d in DOMAINS)
    macro_ce = statistics.mean(float(per_domain[d]["ce"]) for d in DOMAINS)
    macro_entropy = statistics.mean(float(per_domain[d]["prior_entropy"]) for d in DOMAINS)
    return {
        "macro_reasoning": macro_reasoning,
        "macro_exact": macro_exact,
        "macro_ce": macro_ce,
        "prior_entropy": macro_entropy,
        "retention_reasoning": float(ret["reasoning"]),
        "retention_exact": float(ret["exact"]),
        "retention_ce": float(ret["ce"]),
        "per_domain": {
            d: {
                "reasoning": per_domain[d]["reasoning"],
                "exact": per_domain[d]["exact"],
                "ce": per_domain[d]["ce"],
                "prior_entropy": per_domain[d]["prior_entropy"],
            }
            for d in DOMAINS
        },
        "reasoning_bits_by_domain": {d: per_domain[d]["reasoning_bits"] for d in DOMAINS},
        "exact_bits_by_domain": {d: per_domain[d]["exact_bits"] for d in DOMAINS},
        "retention_bits": ret["reasoning_bits"],
    }


def paired_t_ci95(deltas: Sequence[float]) -> Dict[str, float]:
    vals = [float(v) for v in deltas]
    n = len(vals)
    if n < 2:
        raise ValueError("Need at least 2 seeds for paired t CI")
    mean = statistics.mean(vals)
    sd = statistics.stdev(vals)
    crit = T_CRIT_DF4 if n == 5 else 2.0
    half = crit * sd / math.sqrt(n)
    return {
        "n": n,
        "mean": mean,
        "sd": sd,
        "lower": mean - half,
        "upper": mean + half,
        "positive_seeds": sum(1 for v in vals if v > 0.0),
    }


def paired_group_bootstrap_ci95(
    cand_bits_by_seed: Sequence[Dict[str, Sequence[int]]],
    ctrl_bits_by_seed: Sequence[Dict[str, Sequence[int]]],
    test_codes: torch.Tensor,
    *,
    n_boot: int = 1000,
    seed: int = 20261221,
) -> Dict[str, float]:
    """Paired bootstrap over unordered operand groups, averaged across domains and seeds."""
    gk = group_keys(test_codes)
    uniq = gk.unique(sorted=True)
    group_indices = [torch.nonzero(gk == g, as_tuple=False).squeeze(-1) for g in uniq]
    # Precompute per-group mean delta averaged across domains and seeds
    group_deltas: List[float] = []
    for idxs in group_indices:
        vals: List[float] = []
        for cb, kb in zip(cand_bits_by_seed, ctrl_bits_by_seed):
            for d in DOMAINS:
                c_vec = torch.tensor(cb[d], dtype=torch.float32)
                k_vec = torch.tensor(kb[d], dtype=torch.float32)
                vals.append(float((c_vec[idxs] - k_vec[idxs]).mean().item()))
        group_deltas.append(statistics.mean(vals))
    gd = torch.tensor(group_deltas, dtype=torch.float32)
    gen = torch.Generator().manual_seed(seed)
    idx_mat = torch.randint(gd.numel(), (n_boot, gd.numel()), generator=gen)
    boot_means = gd[idx_mat].mean(dim=1)
    lo, hi = torch.quantile(boot_means, torch.tensor([0.025, 0.975])).tolist()
    return {
        "n_groups": int(gd.numel()),
        "n_boot": int(n_boot),
        "mean": float(gd.mean().item()),
        "lower": float(lo),
        "upper": float(hi),
    }


def measure_latency_ms(
    model: nn.Module,
    sample_x: torch.Tensor,
    *,
    warmup: int = 8,
    repeats: int = 25,
    inner: int = 6,
) -> float:
    """Single-prompt greedy 2-token median latency (ms)."""
    model.eval()
    prompt = sample_x[:1]
    with torch.no_grad():
        for _ in range(warmup):
            first = forward_last_logits(model, prompt).argmax(dim=-1)
            forward_last_logits(model, torch.cat((prompt, first[:, None]), dim=1))
        samples: List[float] = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            for _ in range(inner):
                first = forward_last_logits(model, prompt).argmax(dim=-1)
                forward_last_logits(model, torch.cat((prompt, first[:, None]), dim=1))
            samples.append((time.perf_counter() - t0) * 1000.0 / inner)
    return float(statistics.median(samples))


@torch.no_grad()
def evaluate_scratch_panel(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> Dict[str, object]:
    """Evaluate true two-step scratch generation: prompt -> scratch token -> answer -> EOS."""
    model.eval()
    z0 = forward_last_logits(model, x)
    pred_s = z0.argmax(dim=-1)
    seq1 = torch.cat((x, pred_s[:, None]), dim=1)
    z1 = forward_last_logits(model, seq1)
    ans_logits = z1[:, ANSWER_OFFSET : ANSWER_OFFSET + 4]
    pred_ans = ans_logits.argmax(dim=-1) + ANSWER_OFFSET
    reasoning_bits = (pred_ans == y).int()

    first_ans = z1.argmax(dim=-1)
    seq2 = torch.cat((seq1, first_ans[:, None]), dim=1)
    second = forward_last_logits(model, seq2).argmax(dim=-1)
    exact_bits = ((first_ans == y) & (second == EOS_TOKEN)).int()

    counts = torch.bincount(pred_ans - ANSWER_OFFSET, minlength=4).float()
    probs = counts / counts.sum().clamp_min(1.0)
    nz = probs[probs > 0]
    norm_entropy = float(-(nz * nz.log()).sum().item() / math.log(4.0))

    return {
        "reasoning": float(reasoning_bits.float().mean().item()),
        "exact": float(exact_bits.float().mean().item()),
        "ce": float(F.cross_entropy(z1, y).item()),
        "prior_entropy": norm_entropy,
        "reasoning_bits": reasoning_bits.tolist(),
        "exact_bits": exact_bits.tolist(),
    }


@torch.no_grad()
def evaluate_all_domains_scratch(model: nn.Module, codes: torch.Tensor) -> Dict[str, object]:
    per_domain: Dict[str, Dict[str, object]] = {}
    for idx, name in enumerate(DOMAINS):
        x, y, _ = make_panel(codes, idx)
        per_domain[name] = evaluate_scratch_panel(model, x, y)
    rx, ry, _ = make_panel(codes, RETENTION_DOMAIN)
    ret = evaluate_scratch_panel(model, rx, ry)
    return {
        "macro_reasoning": statistics.mean(float(per_domain[d]["reasoning"]) for d in DOMAINS),
        "macro_exact": statistics.mean(float(per_domain[d]["exact"]) for d in DOMAINS),
        "macro_ce": statistics.mean(float(per_domain[d]["ce"]) for d in DOMAINS),
        "prior_entropy": statistics.mean(float(per_domain[d]["prior_entropy"]) for d in DOMAINS),
        "retention_reasoning": float(ret["reasoning"]),
        "retention_exact": float(ret["exact"]),
        "retention_ce": float(ret["ce"]),
        "per_domain": {
            d: {
                "reasoning": per_domain[d]["reasoning"],
                "exact": per_domain[d]["exact"],
                "ce": per_domain[d]["ce"],
                "prior_entropy": per_domain[d]["prior_entropy"],
            }
            for d in DOMAINS
        },
        "reasoning_bits_by_domain": {d: per_domain[d]["reasoning_bits"] for d in DOMAINS},
        "exact_bits_by_domain": {d: per_domain[d]["exact_bits"] for d in DOMAINS},
        "retention_bits": ret["reasoning_bits"],
    }


def measure_scratch_latency_ms(
    model: nn.Module,
    sample_x: torch.Tensor,
    *,
    warmup: int = 8,
    repeats: int = 25,
    inner: int = 6,
) -> float:
    """Single-prompt greedy 3-token latency (scratch + answer + EOS) in ms."""
    model.eval()
    prompt = sample_x[:1]
    with torch.no_grad():
        for _ in range(warmup):
            s = forward_last_logits(model, prompt).argmax(dim=-1)
            seq1 = torch.cat((prompt, s[:, None]), dim=1)
            a = forward_last_logits(model, seq1).argmax(dim=-1)
            forward_last_logits(model, torch.cat((seq1, a[:, None]), dim=1))
        samples: List[float] = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            for _ in range(inner):
                s = forward_last_logits(model, prompt).argmax(dim=-1)
                seq1 = torch.cat((prompt, s[:, None]), dim=1)
                a = forward_last_logits(model, seq1).argmax(dim=-1)
                forward_last_logits(model, torch.cat((seq1, a[:, None]), dim=1))
            samples.append((time.perf_counter() - t0) * 1000.0 / inner)
    return float(statistics.median(samples))


def clone_frozen_parent(parent: VincentNativeLM) -> VincentNativeLM:
    m = copy.deepcopy(parent)
    m.requires_grad_(False)
    m.eval()
    return m
