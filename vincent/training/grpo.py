"""Production GRPO/RLVR engine: stored rollout log-probs, multi-epoch PPO clipping, memory-budget rollout chunking,
token-weighted micro-batch accumulation, and deterministic resume state.

Design:
  1. `plan_rollout_budget`: computes safe rollout KV chunk size (`rollout_chunk_seqs`) and training micro-batch size
     under a strict VRAM safety cap (default 0.90, preserving A10G V7 & RTX PRO 6000 safety margins).
  2. `collect_rollout_batch`: generates completions in memory-bounded chunks with a deterministic `torch.Generator`,
     masks unsampled EOS on truncated rollouts, computes stable group advantages, and freezes both `old_logp` (under
     the rollout policy in eval mode) and `ref_logp` (under the reference policy, once per rollout batch).
  3. `grpo_update_epochs`: runs `ppo_epochs` optimization epochs over the frozen `RolloutBatch` using stored
     `old_logp` and `ref_logp`, asymmetric DAPO-style clipping (`clip`, `clip_high`), token-weighted micro-batch
     gradient accumulation (mathematically equivalent to full-batch `grpo_loss`), NaN/Inf gradient skip protection,
     and per-epoch KL early stopping.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch

from . import algos
from .gpu.hw import GPUS
from .gpu.model import ALL_SPECS, Plan, train_memory
from .tinylm import DEFAULT_CODEC, token_logprobs

GiB = 2.0 ** 30


@dataclass
class GRPOConfig:
    ppo_epochs: int = 2
    clip: float = 0.2
    clip_high: Optional[float] = 0.28
    beta: float = 0.05
    adv_mode: str = "grpo"
    adv_clip: Optional[float] = 5.0
    temperature: float = 1.0
    max_new: int = 1024
    rollout_chunk_seqs: Optional[int] = None
    micro_batch_seqs: Optional[int] = None
    grad_clip: float = 1.0
    max_epoch_kl: Optional[float] = None
    kl_stop: float = 0.5
    vram_safety_fraction: float = 0.90


@dataclass
class RolloutBatch:
    prompts: List[str]
    comps: List[List[str]]
    ids: torch.Tensor
    mask: torch.Tensor            # [B, T-1] valid completion targets (unsampled EOS already masked out)
    rewards: torch.Tensor         # [P, G]
    advantages: torch.Tensor      # [B]
    old_logp: torch.Tensor        # [B, T-1] detached log-probs under the rollout policy
    ref_logp: Optional[torch.Tensor]  # [B, T-1] detached log-probs under the reference policy
    temperature: float
    max_new: int
    truncated_count: int
    valid_tokens: int
    rollout_chunks: int


def kv_cache_per_seq_gib(spec_name: str, seq_len: int, kv_bytes: float = 2.0) -> float:
    s = ALL_SPECS[spec_name]
    return 2 * s.layers * s.kv_heads * s.head_dim * kv_bytes * seq_len / GiB


def plan_rollout_budget(spec_name: str = "Qwen3-32B", gpu_name: str = "rtx_pro_6000_blackwell", *,
                        lora_r: int = 64, prompt_len: int = 1024, max_new: int = 1024,
                        prompts_per_iter: int = 8, group_size: int = 8,
                        vram_safety_fraction: float = 0.90, kv_bytes: float = 2.0,
                        optimizer: str = "adamw", grad_ckpt: str = "full") -> Dict[str, Any]:
    """Compute memory-safe rollout chunking and micro-batch sizes under `vram_safety_fraction * vram_gib`.

    Preserves the 0.90 VRAM safety limit (matching A10G V7) and avoids OOM when P*G sequences exceed KV headroom."""
    if not 0.1 <= vram_safety_fraction <= 0.98:
        raise ValueError(f"vram_safety_fraction must be in [0.1, 0.98], got {vram_safety_fraction}")
    if prompts_per_iter < 1 or group_size < 1:
        raise ValueError("prompts_per_iter and group_size must be >= 1")
    gpu = GPUS[gpu_name]
    spec = ALL_SPECS[spec_name]
    seq_len = int(prompt_len) + int(max_new)
    total_seqs = int(prompts_per_iter) * int(group_size)
    limit_gib = gpu.vram_gib * float(vram_safety_fraction)

    plan_1 = Plan("qlora", "nf4", grad_ckpt, optimizer, seq_len, 1, 1, lora_r, "all_linear",
                  True, False, False, False, 0, 1, False)
    mem_1 = train_memory(spec, plan_1, gpu)
    base_gib = mem_1["gib"]["weights"] + mem_1["gib"]["grads"] + mem_1["gib"]["optimizer"]
    static_rollout_gib = base_gib * 1.06 + 1.5
    kv_one_gib = kv_cache_per_seq_gib(spec_name, seq_len, kv_bytes=kv_bytes)
    headroom_gib = limit_gib - static_rollout_gib
    max_rollout_seqs = int(math.floor(headroom_gib / kv_one_gib)) if headroom_gib > 0 and kv_one_gib > 0 else 0
    chunk_seqs = min(total_seqs, max_rollout_seqs) if max_rollout_seqs >= 1 else 0
    n_chunks = math.ceil(total_seqs / chunk_seqs) if chunk_seqs >= 1 else 0

    max_train_micro = 0
    for mb in (1, 2, 4, 8, 16):
        if mb > total_seqs:
            break
        p_mb = Plan("qlora", "nf4", grad_ckpt, optimizer, seq_len, mb, 1, lora_r, "all_linear",
                    True, False, False, False, 0, 1, False)
        if train_memory(spec, p_mb, gpu)["gib"]["total"] <= limit_gib:
            max_train_micro = mb
        else:
            break

    rollout_peak_gib = static_rollout_gib + (chunk_seqs * kv_one_gib if chunk_seqs else total_seqs * kv_one_gib)
    train_step_gib = mem_1["gib"]["total"]
    unchunked_rollout_gib = static_rollout_gib + total_seqs * kv_one_gib
    fits = chunk_seqs >= 1 and max_train_micro >= 1 and rollout_peak_gib <= limit_gib and train_step_gib <= limit_gib
    return {
        "spec": spec_name,
        "gpu": gpu_name,
        "vram_gib": round(gpu.vram_gib, 2),
        "vram_safety_fraction": vram_safety_fraction,
        "limit_gib": round(limit_gib, 2),
        "seq_len": seq_len,
        "total_seqs": total_seqs,
        "kv_per_seq_gib": round(kv_one_gib, 4),
        "static_rollout_gib": round(static_rollout_gib, 2),
        "unchunked_rollout_gib": round(unchunked_rollout_gib, 2),
        "rollout_chunk_seqs": chunk_seqs,
        "rollout_chunks": n_chunks,
        "chunked_rollout_peak_gib": round(rollout_peak_gib, 2),
        "train_step_1seq_gib": round(train_step_gib, 2),
        "micro_batch_seqs": max_train_micro,
        "fits": fits,
    }


def build_completion_mask(pairs: Sequence[Tuple[str, str]], mask: torch.Tensor, codec,
                          max_new: Optional[int]) -> Tuple[torch.Tensor, int]:
    """Return [B, T-1] completion target mask with unsampled EOS masked out for truncated completions."""
    m = mask[:, 1:].clone()
    truncated = 0
    n_tok = getattr(codec, "n_tokens", None)
    if max_new is not None and n_tok is not None and m.shape[1] > 0:
        last = (m * torch.arange(m.shape[1], device=m.device, dtype=m.dtype)).argmax(1)
        for r, (_, c) in enumerate(pairs):
            if n_tok(c) >= max_new and m[r].sum() > 0:
                m[r, last[r]] = 0
                truncated += 1
    return m, truncated


@torch.no_grad()
def compute_chunked_logprobs(model, ids: torch.Tensor, temperature: float = 1.0,
                             micro_batch_seqs: Optional[int] = None) -> torch.Tensor:
    """Compute detached token log-probs in eval mode and bounded micro-batches (no dropout mismatch, no OOM)."""
    was_training = getattr(model, "training", False)
    if hasattr(model, "eval"):
        model.eval()
    try:
        bsz = ids.shape[0]
        step = bsz if not micro_batch_seqs or micro_batch_seqs >= bsz else max(1, int(micro_batch_seqs))
        chunks = [token_logprobs(model, ids[i:i + step], temperature).detach() for i in range(0, bsz, step)]
        return torch.cat(chunks, dim=0)
    finally:
        if was_training and hasattr(model, "train"):
            model.train()


@torch.no_grad()
def collect_rollout_batch(model, ref, prompts: Sequence[str], G: int, reward_fn: Callable[[str, str], float], *,
                          codec=DEFAULT_CODEC, temperature: float = 1.0, max_new: int = 8,
                          gen: Optional[torch.Generator] = None, adv_mode: str = "grpo",
                          adv_clip: Optional[float] = None, rollout_chunk_seqs: Optional[int] = None,
                          micro_batch_seqs: Optional[int] = None, need_ref_logp: bool = True) -> RolloutBatch:
    """Generate rollouts in memory-bounded chunks, score with `reward_fn`, compute stable advantages, and store
    frozen `old_logp` and `ref_logp` before any policy update."""
    prompts_list = list(prompts)
    if not prompts_list or G < 1:
        raise ValueError("prompts must be non-empty and G >= 1")
    total_seqs = len(prompts_list) * G
    max_chunk = total_seqs if not rollout_chunk_seqs else max(1, int(rollout_chunk_seqs))

    comps: List[List[str]] = []
    n_chunks = 0
    if max_chunk >= G:
        prompts_per_chunk = max(1, max_chunk // G)
        for i in range(0, len(prompts_list), prompts_per_chunk):
            sub_prompts = prompts_list[i:i + prompts_per_chunk]
            comps.extend(codec.generate(model, sub_prompts, max_new, temperature, G, gen))
            n_chunks += 1
    else:
        # Very tight VRAM budget (< G sequences per batch): split within each prompt's G rollouts.
        for p in prompts_list:
            row: List[str] = []
            rem = G
            while rem > 0:
                k = min(max_chunk, rem)
                row.extend(codec.generate(model, [p], max_new, temperature, k, gen)[0])
                rem -= k
                n_chunks += 1
            comps.append(row)

    rewards = torch.tensor([[float(reward_fn(p, c)) for c in cs] for p, cs in zip(prompts_list, comps)],
                           dtype=torch.float32)
    advantages = algos.group_advantages(rewards, mode=adv_mode, adv_clip=adv_clip).reshape(-1)
    pairs = [(p, c) for p, cs in zip(prompts_list, comps) for c in cs]
    ids, full_mask = codec.collate(pairs)
    target_mask, truncated = build_completion_mask(pairs, full_mask, codec, max_new)
    dev = next((p.device for p in model.parameters()), ids.device)
    ids = ids.to(dev)
    target_mask = target_mask.to(dev)
    old_logp = compute_chunked_logprobs(model, ids, temperature=temperature, micro_batch_seqs=micro_batch_seqs)
    ref_logp = None
    if need_ref_logp and ref is not None:
        ref_logp = compute_chunked_logprobs(ref, ids, temperature=temperature, micro_batch_seqs=micro_batch_seqs)
    return RolloutBatch(
        prompts=prompts_list,
        comps=comps,
        ids=ids,
        mask=target_mask,
        rewards=rewards,
        advantages=advantages,
        old_logp=old_logp,
        ref_logp=ref_logp,
        temperature=float(temperature),
        max_new=int(max_new),
        truncated_count=truncated,
        valid_tokens=int(target_mask.sum().item()),
        rollout_chunks=n_chunks,
    )


def grpo_update_epochs(model, opt, batch: RolloutBatch, *, ppo_epochs: int = 2, clip: float = 0.2,
                       clip_high: Optional[float] = None, beta: float = 0.05,
                       micro_batch_seqs: Optional[int] = None, grad_clip: float = 1.0,
                       max_epoch_kl: Optional[float] = None,
                       shuffle_rng: Optional[random.Random] = None) -> Dict[str, Any]:
    """Run `ppo_epochs` clipped GRPO updates on a frozen `RolloutBatch` using stored `old_logp` and `ref_logp`.

    Micro-batching accumulates gradients weighted by each micro-batch's share of valid completion tokens,
    so micro-batched gradients match full-batch `grpo_loss` up to floating-point rounding."""
    if ppo_epochs < 1:
        raise ValueError("ppo_epochs must be >= 1")
    trainable = [p for p in model.parameters() if p.requires_grad]
    n_seqs = batch.ids.shape[0]
    mb_size = n_seqs if not micro_batch_seqs or micro_batch_seqs >= n_seqs else max(1, int(micro_batch_seqs))
    frac_pos = float((batch.rewards.max(1).values > batch.rewards.min(1).values).float().mean())
    rew_mean = float(batch.rewards.mean())

    if batch.valid_tokens <= 0:
        return {
            "reward": rew_mean,
            "kl": 0.0,
            "approx_kl": 0.0,
            "clip_frac": 0.0,
            "tokens": 0.0,
            "frac_pos": frac_pos,
            "epochs_run": 0,
            "skipped_nonfinite": 0,
            "grad_norm": 0.0,
            "truncated": batch.truncated_count,
            "rollout_chunks": batch.rollout_chunks,
            "epoch_metrics": [],
        }

    model.train()
    epoch_metrics: List[Dict[str, float]] = []
    skipped_nonfinite = 0
    last_gn = 0.0
    for ep in range(ppo_epochs):
        order = list(range(n_seqs))
        if shuffle_rng is not None and ep > 0:
            shuffle_rng.shuffle(order)
        opt.zero_grad(set_to_none=True)
        total_toks = float(batch.valid_tokens)
        ep_loss = 0.0
        ep_kl = 0.0
        ep_approx_kl = 0.0
        ep_clip_frac = 0.0

        for start in range(0, n_seqs, mb_size):
            idx = order[start:start + mb_size]
            sub_ids = batch.ids[idx]
            sub_mask = batch.mask[idx]
            sub_toks = float(sub_mask.sum().item())
            if sub_toks <= 0.0:
                continue
            sub_old = batch.old_logp[idx]
            sub_ref = batch.ref_logp[idx] if batch.ref_logp is not None else None
            sub_adv = batch.advantages[idx]
            loss, met = algos.grpo_loss(
                model, None, None, None, None,
                old_logp=sub_old, clip=clip, clip_high=clip_high, beta=beta,
                temperature=batch.temperature, ref_logp=sub_ref,
                ids=sub_ids, mask=sub_mask, advantages=sub_adv,
            )
            weight = sub_toks / total_toks
            (loss * weight).backward()
            ep_loss += float(loss.detach()) * weight
            ep_kl += met["kl"] * weight
            ep_approx_kl += met["approx_kl"] * weight
            ep_clip_frac += met["clip_frac"] * weight

        gn = float(torch.nn.utils.clip_grad_norm_(trainable, grad_clip)) if grad_clip and trainable else 0.0
        last_gn = gn
        if not math.isfinite(gn) or not math.isfinite(ep_loss):
            opt.zero_grad(set_to_none=True)
            skipped_nonfinite += 1
            epoch_metrics.append({"epoch": ep, "loss": ep_loss, "kl": ep_kl, "approx_kl": ep_approx_kl,
                                  "clip_frac": ep_clip_frac, "grad_norm": gn, "skipped": 1.0})
            break
        opt.step()
        opt.zero_grad(set_to_none=True)
        epoch_metrics.append({"epoch": ep, "loss": ep_loss, "kl": ep_kl, "approx_kl": ep_approx_kl,
                              "clip_frac": ep_clip_frac, "grad_norm": gn, "skipped": 0.0})
        if max_epoch_kl is not None and ep_approx_kl > max_epoch_kl:
            break

    last = epoch_metrics[-1] if epoch_metrics else {"kl": 0.0, "approx_kl": 0.0, "clip_frac": 0.0}
    return {
        "reward": rew_mean,
        "kl": float(last["kl"]),
        "approx_kl": float(last["approx_kl"]),
        "clip_frac": float(last["clip_frac"]),
        "tokens": float(batch.valid_tokens),
        "frac_pos": frac_pos,
        "epochs_run": len(epoch_metrics),
        "skipped_nonfinite": skipped_nonfinite,
        "grad_norm": last_gn,
        "truncated": batch.truncated_count,
        "rollout_chunks": batch.rollout_chunks,
        "epoch_metrics": epoch_metrics,
    }
