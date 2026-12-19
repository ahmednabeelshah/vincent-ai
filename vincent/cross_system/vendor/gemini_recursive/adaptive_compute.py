# Vendored actual implementation. Source: vincent/recursive_adaptive/adaptive_compute.py @ research/gemini-recursive-adaptive-intelligence (cb52f2e95b755e460a62f68dc552e224d80c8e72).
# Original SHA-256: 30b6f8c6a91b333700bbb27d96bdbae36e84778ce8e93c0a63209000acc6d7d2. Import rewrites: none.
"""Adaptive Computation Controller: learned ACT/PonderNet halting, confidence-margin early exit,
convergence checking, false-confidence prevention, and mathematically exact prefix caching.

Key references (principles extracted, clean-room PyTorch implementation):
  - Adaptive Computation Time (Graves 2016) & PonderNet (Banino et al. 2021)
  - Confident Adaptive Language Modeling / CALM (Schuster et al. 2022)
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import math
from typing import Any, Dict, List, Optional, Tuple

import torch
from torch import nn
from torch.nn import functional as F

from .config import RecursiveAdaptiveConfig, require


@dataclass(frozen=True)
class ComputeTelemetry:
    """Per-forward compute allocation and calibration telemetry."""

    steps_executed: int
    max_steps: int
    mean_effective_steps: float
    min_sample_steps: float
    max_sample_steps: float
    early_exit_rate: float
    compute_saved_ratio: float
    mean_final_margin: float
    mean_final_entropy: float
    mean_final_delta_ratio: float
    prefix_cache_hit: bool
    halting_reasons: Tuple[str, ...]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class LearnedHaltingHead(nn.Module):
    """Lightweight halting gate conditioned on hidden state, latent delta, and step confidence."""

    def __init__(self, d_model: int, *, init_bias: float = -1.2) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.net = nn.Sequential(
            nn.Linear(self.d_model + 3, max(16, self.d_model // 4), bias=True),
            nn.SiLU(),
            nn.Linear(max(16, self.d_model // 4), 1, bias=True),
        )
        with torch.no_grad():
            self.net[-1].weight.zero_()
            self.net[-1].bias.fill_(float(init_bias))

    def forward(
        self,
        h: torch.Tensor,
        delta_ratio: torch.Tensor,
        norm_entropy: torch.Tensor,
        margin: torch.Tensor,
    ) -> torch.Tensor:
        pooled = 0.5 * (h[:, -1, :] + h.mean(dim=1))
        feats = torch.stack(
            [
                delta_ratio.clamp(0.0, 5.0),
                norm_entropy.clamp(0.0, 2.0),
                (margin / 10.0).clamp(0.0, 2.0),
            ],
            dim=-1,
        )
        logits = self.net(torch.cat([pooled, feats], dim=-1)).squeeze(-1)
        return torch.sigmoid(logits)


def logit_uncertainty_metrics(logits: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute per-sample (margin, normalized_entropy) at the final decision position."""
    last = logits[:, -1, :].float()
    vocab = last.shape[-1]
    top2 = torch.topk(last, k=min(2, vocab), dim=-1).values
    margin = (top2[:, 0] - top2[:, 1]) if top2.shape[-1] >= 2 else top2[:, 0].abs()
    probs = F.softmax(last, dim=-1)
    log_probs = F.log_softmax(last, dim=-1)
    ent = -(probs * log_probs).sum(dim=-1)
    norm_ent = ent / max(math.log(max(vocab, 2)), 1e-6)
    return margin, norm_ent


def ponder_geometric_kl(
    halt_probs_per_step: List[torch.Tensor],
    prior_p: float = 0.35,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute PonderNet halting distribution, expected ponder steps, and KL to geometric prior."""
    k_steps = len(halt_probs_per_step)
    require(k_steps >= 1, "Need at least one step")
    bsz = halt_probs_per_step[0].shape[0]
    device = halt_probs_per_step[0].device

    rem = torch.ones(bsz, device=device)
    step_probs: List[torch.Tensor] = []
    for idx, lam in enumerate(halt_probs_per_step):
        if idx == k_steps - 1:
            pk = rem
        else:
            pk = rem * lam.clamp(1e-5, 1.0 - 1e-5)
            rem = (rem - pk).clamp_min(1e-6)
        step_probs.append(pk)

    p_mat = torch.stack(step_probs, dim=-1).clamp(1e-6, 1.0)
    p_mat = p_mat / p_mat.sum(dim=-1, keepdim=True)

    ks = torch.arange(k_steps, device=device, dtype=torch.float32)
    q = ((1.0 - prior_p) ** ks) * prior_p
    q = (q / q.sum()).clamp(1e-6, 1.0).unsqueeze(0).expand_as(p_mat)

    kl = (p_mat * (p_mat.log() - q.log())).sum(dim=-1).mean()
    expected_steps = (p_mat * (ks + 1.0).unsqueeze(0)).sum(dim=-1).mean()
    return expected_steps, kl


class AdaptiveComputeController(nn.Module):
    """Determines per-sample halting decisions during recursive inference & training."""

    def __init__(self, d_model: int, config: RecursiveAdaptiveConfig) -> None:
        super().__init__()
        self.config = config
        self.halting_head = LearnedHaltingHead(d_model)
        self.log_temp = nn.Parameter(torch.zeros(()))

    def step_signals(
        self,
        *,
        h_curr: torch.Tensor,
        h_prev: torch.Tensor,
        logits: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        temp = self.log_temp.exp().clamp(0.25, 4.0)
        margin, norm_ent = logit_uncertainty_metrics(logits / temp)
        delta_norm = (h_curr - h_prev).detach().norm(dim=-1).mean(dim=-1)
        base_norm = h_prev.detach().norm(dim=-1).mean(dim=-1).clamp_min(1e-6)
        delta_ratio = delta_norm / base_norm
        halt_prob = self.halting_head(h_curr, delta_ratio, norm_ent, margin)
        return {
            "halt_prob": halt_prob,
            "margin": margin,
            "norm_entropy": norm_ent,
            "delta_ratio": delta_ratio,
        }

    def should_halt_mask(
        self,
        *,
        step_idx: int,
        cum_halt_prob: torch.Tensor,
        signals: Dict[str, torch.Tensor],
        verifier_ok: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, str]:
        """Return boolean mask [B] of samples eligible to halt at 1-based `step_idx`."""
        cfg = self.config
        bsz = cum_halt_prob.shape[0]
        device = cum_halt_prob.device

        if step_idx >= cfg.max_steps:
            return torch.ones(bsz, dtype=torch.bool, device=device), "max_steps_cap"
        if step_idx < cfg.min_steps or cfg.halt_policy == "none":
            return torch.zeros(bsz, dtype=torch.bool, device=device), "below_min_or_fixed"

        conf_ok = (signals["margin"] >= cfg.confidence_margin_threshold) & (
            signals["norm_entropy"] <= cfg.entropy_threshold
        )
        conv_ok = signals["delta_ratio"] <= cfg.convergence_delta_threshold
        act_ok = cum_halt_prob >= cfg.halt_prob_threshold

        if cfg.halt_policy == "learned_act":
            mask = act_ok
            reason = "learned_act"
        elif cfg.halt_policy == "confidence_margin":
            mask = conf_ok & (conv_ok if step_idx >= 2 else (signals["margin"] >= cfg.confidence_margin_threshold * 1.25))
            reason = "confidence_margin_converged"
        else:
            mask = (act_ok & (conf_ok | conv_ok)) | (conf_ok & conv_ok)
            reason = "hybrid_error_aware"

        if verifier_ok is not None:
            mask = mask & verifier_ok.to(device=device, dtype=torch.bool)
        return mask, reason


class PrefixStateCache:
    """Mathematically exact CPU cache for invariant base backbone representations."""

    def __init__(self, max_entries: int = 256) -> None:
        self.max_entries = max(1, int(max_entries))
        self._store: Dict[Tuple[int, bytes], torch.Tensor] = {}
        self._order: List[Tuple[int, bytes]] = []
        self.hits = 0
        self.misses = 0

    def _key(self, weights_version: int, input_ids: torch.Tensor) -> Tuple[int, bytes]:
        raw = input_ids.detach().cpu().contiguous().numpy().tobytes()
        h = hashlib.blake2b(raw, digest_size=16).digest()
        return (int(weights_version), h)

    def get(self, weights_version: int, input_ids: torch.Tensor) -> Optional[torch.Tensor]:
        k = self._key(weights_version, input_ids)
        val = self._store.get(k)
        if val is not None:
            self.hits += 1
            return val.clone()
        self.misses += 1
        return None

    def put(self, weights_version: int, input_ids: torch.Tensor, hidden: torch.Tensor) -> None:
        k = self._key(weights_version, input_ids)
        if k in self._store:
            self._store[k] = hidden.detach().clone()
            return
        if len(self._order) >= self.max_entries:
            oldest = self._order.pop(0)
            self._store.pop(oldest, None)
        self._store[k] = hidden.detach().clone()
        self._order.append(k)

    def clear(self) -> None:
        self._store.clear()
        self._order.clear()
