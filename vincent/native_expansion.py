"""Autonomous weight expansion for the 617.43M native Vincent architecture.

Extends dynamic growth to the 27-bank, 56-block, 617,426,443-coefficient
architecture without artificial parameter caps, gated by measured
intelligence gain, retention, and CPU/RAM efficiency.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

NATIVE_SEMANTIC_COEFFICIENTS = 617_426_443
NATIVE_BANK_COUNT = 27
NATIVE_BLOCK_COUNT = 56
NATIVE_BASE_TRAINABLE_PARAMS = 73_586_059
DEFAULT_CPU_RSS_CAP_BYTES = 4 * 1024 * 1024 * 1024  # 4 GiB


@dataclass(frozen=True)
class ExpansionMetrics:
    """Measured intelligence, retention, and CPU efficiency signals."""

    intelligence_gain_pp: float
    retention_ce_delta: float
    template_acc_delta: float
    cpu_tokens_per_sec: float
    baseline_tokens_per_sec: float
    peak_rss_bytes: int
    rss_cap_bytes: int = DEFAULT_CPU_RSS_CAP_BYTES

    @property
    def cpu_efficiency_ratio(self) -> float:
        if self.baseline_tokens_per_sec <= 0.0:
            return 1.0
        return self.cpu_tokens_per_sec / self.baseline_tokens_per_sec

    @property
    def within_memory_budget(self) -> bool:
        return self.peak_rss_bytes < int(self.rss_cap_bytes * 0.90)


@dataclass
class ExpansionDecision:
    """Outcome of autonomous expansion evaluation."""

    action: str  # "EXPAND_BANK", "EXPAND_BLOCK", "HOLD", "PRUNE"
    target_bank_id: Optional[int]
    added_params: int
    reason: str
    score: float


class ZeroInitResidualBank(nn.Module):
    """Identity-preserving residual expansion bank.

    At initialization, the output projection is zero-initialized so adding
    this bank to a pretrained model preserves exact forward parity.
    """

    def __init__(self, hidden_dim: int, bottleneck_dim: int, bank_id: int) -> None:
        super().__init__()
        self.bank_id = bank_id
        self.hidden_dim = hidden_dim
        self.bottleneck_dim = bottleneck_dim
        self.down = nn.Linear(hidden_dim, bottleneck_dim, bias=False)
        self.act = nn.SiLU()
        self.up = nn.Linear(bottleneck_dim, hidden_dim, bias=False)
        self.branch_scale = nn.Parameter(torch.tensor(1.0, dtype=torch.float32))

        nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.up.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.branch_scale * self.up(self.act(self.down(x)))

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


class AdaptiveCapacityAllocator:
    """Allocates expansion capacity across neural banks by measured need."""

    def __init__(
        self,
        num_banks: int = NATIVE_BANK_COUNT,
        min_intelligence_gain_pp: float = 0.5,
        max_retention_ce_delta: float = 0.10,
        min_cpu_efficiency_ratio: float = 0.75,
    ) -> None:
        self.num_banks = num_banks
        self.min_intelligence_gain_pp = min_intelligence_gain_pp
        self.max_retention_ce_delta = max_retention_ce_delta
        self.min_cpu_efficiency_ratio = min_cpu_efficiency_ratio

    def evaluate_expansion(
        self,
        metrics: ExpansionMetrics,
        bank_grad_norms: Sequence[float],
        bank_saturation: Sequence[float],
    ) -> ExpansionDecision:
        """Decide whether to expand, hold, or prune based on measured signals."""
        if metrics.peak_rss_bytes <= 0 or metrics.baseline_tokens_per_sec <= 0 or metrics.cpu_tokens_per_sec <= 0:
            return ExpansionDecision(
                action="HOLD",
                target_bank_id=None,
                added_params=0,
                reason="Missing independently measured CPU throughput or peak RSS",
                score=0.0,
            )

        if not metrics.within_memory_budget:
            return ExpansionDecision(
                action="HOLD",
                target_bank_id=None,
                added_params=0,
                reason="RSS headroom below 10% safety margin",
                score=0.0,
            )

        if metrics.retention_ce_delta > self.max_retention_ce_delta:
            return ExpansionDecision(
                action="PRUNE",
                target_bank_id=None,
                added_params=0,
                reason=f"Retention CE delta {metrics.retention_ce_delta:.4f} exceeds cap {self.max_retention_ce_delta:.4f}",
                score=-1.0,
            )

        if metrics.cpu_efficiency_ratio < self.min_cpu_efficiency_ratio:
            return ExpansionDecision(
                action="HOLD",
                target_bank_id=None,
                added_params=0,
                reason=f"CPU efficiency ratio {metrics.cpu_efficiency_ratio:.3f} below {self.min_cpu_efficiency_ratio:.3f}",
                score=0.0,
            )

        if not bank_grad_norms or len(bank_grad_norms) != len(bank_saturation):
            return ExpansionDecision(
                action="HOLD",
                target_bank_id=None,
                added_params=0,
                reason="Missing or mismatched bank diagnostics",
                score=0.0,
            )

        # Select bank with highest combined gradient demand and saturation
        scores = [
            float(g) * (0.5 + float(s))
            for g, s in zip(bank_grad_norms, bank_saturation)
        ]
        best_idx = max(range(len(scores)), key=lambda i: scores[i])
        best_score = scores[best_idx]

        if metrics.intelligence_gain_pp >= self.min_intelligence_gain_pp and metrics.template_acc_delta >= self.min_intelligence_gain_pp:
            action = "EXPAND_BANK" if best_score > 1.0 else "EXPAND_BLOCK"
            return ExpansionDecision(
                action=action,
                target_bank_id=best_idx,
                added_params=0,
                reason="Independent held-out task-accuracy gain and resource gates justify capacity growth",
                score=best_score,
            )

        return ExpansionDecision(
            action="HOLD",
            target_bank_id=None,
            added_params=0,
            reason="Current capacity sufficient; no expansion needed",
            score=best_score,
        )


@dataclass
class NativeExpansionManager:
    """Manages progressive, reversible weight expansion on a parent model."""

    parent_checkpoint_sha256: str
    hidden_dim: int
    base_semantic_coefficients: int = NATIVE_SEMANTIC_COEFFICIENTS
    base_bank_count: int = NATIVE_BANK_COUNT
    base_block_count: int = NATIVE_BLOCK_COUNT
    installed_banks: List[ZeroInitResidualBank] = field(default_factory=list)
    history: List[Dict[str, Any]] = field(default_factory=list)

    @property
    def total_semantic_coefficients(self) -> int:
        added = sum(b.parameter_count() for b in self.installed_banks)
        return self.base_semantic_coefficients + added

    @property
    def total_bank_count(self) -> int:
        return self.base_bank_count + len(self.installed_banks)

    def add_expansion_bank(
        self,
        bottleneck_dim: int,
        reason: str = "autonomous_growth",
    ) -> ZeroInitResidualBank:
        """Create and register a new zero-init residual bank."""
        new_id = self.total_bank_count
        bank = ZeroInitResidualBank(
            hidden_dim=self.hidden_dim,
            bottleneck_dim=bottleneck_dim,
            bank_id=new_id,
        )
        self.installed_banks.append(bank)
        self.history.append(
            {
                "event": "EXPAND_BANK",
                "bank_id": new_id,
                "bottleneck_dim": bottleneck_dim,
                "added_params": bank.parameter_count(),
                "total_semantic_coefficients": self.total_semantic_coefficients,
                "reason": reason,
            }
        )
        return bank

    def rollback_last_bank(self) -> Optional[int]:
        """Remove the most recently added expansion bank."""
        if not self.installed_banks:
            return None
        removed = self.installed_banks.pop()
        self.history.append(
            {
                "event": "ROLLBACK_BANK",
                "bank_id": removed.bank_id,
                "removed_params": removed.parameter_count(),
                "total_semantic_coefficients": self.total_semantic_coefficients,
            }
        )
        return removed.bank_id

    def export_overlay_state(self) -> Dict[str, Any]:
        """Export only newly expanded weights and metadata (parent untouched)."""
        state: Dict[str, torch.Tensor] = {}
        for bank in self.installed_banks:
            prefix = f"expansion_bank.{bank.bank_id}."
            for k, v in bank.state_dict().items():
                state[prefix + k] = v.detach().cpu().clone()

        h = hashlib.sha256()
        for k in sorted(state.keys()):
            h.update(k.encode("utf-8"))
            h.update(state[k].numpy().tobytes())

        return {
            "parent_checkpoint_sha256": self.parent_checkpoint_sha256,
            "total_bank_count": self.total_bank_count,
            "total_semantic_coefficients": self.total_semantic_coefficients,
            "overlay_sha256": h.hexdigest(),
            "state_dict": state,
            "history": list(self.history),
        }
