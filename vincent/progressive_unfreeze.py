"""Progressive unfreezing and reversible INT8 <-> FP32 conversion.

Enables autonomous growth beyond the 73,586,059 base trainable parameters
by selectively dequantizing frozen INT8 buffers into trainable parameters,
verifying numerical parity before training, preventing catastrophic forgetting,
and refreezing back to INT8 to stay within CPU RAM budgets.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn


@dataclass(frozen=True)
class ParityReport:
    """Numerical parity verification result prior to training."""

    passed: bool
    max_abs_diff: float
    mean_abs_diff: float
    cosine_similarity: float
    tolerance: float


@dataclass
class UnfrozenBlockRecord:
    """Tracks a reversibly unfrozen INT8 block and its anchor for retention."""

    name: str
    original_int8: torch.Tensor
    original_scale: torch.Tensor
    anchor_fp32: torch.Tensor
    trainable_param: nn.Parameter
    status: str = "UNFROZEN"  # "UNFROZEN" | "REFROZEN" | "ROLLED_BACK"


def dequantize_int8_buffer(
    q_tensor: torch.Tensor,
    scale: torch.Tensor,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Reversibly convert a frozen INT8 buffer and scale to a float tensor."""
    if q_tensor.dtype != torch.int8:
        raise TypeError(f"Expected torch.int8 buffer, got {q_tensor.dtype}")
    return q_tensor.to(dtype) * scale.to(dtype)


def requantize_to_int8(fp_tensor: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Quantize a float tensor back to symmetric per-tensor INT8 + scale."""
    with torch.no_grad():
        max_abs = fp_tensor.detach().abs().max().clamp(min=1e-8)
        scale = (max_abs / 127.0).to(torch.float32)
        q = torch.clamp(torch.round(fp_tensor.detach() / scale), -127, 127).to(torch.int8)
        return q, scale


def verify_dequant_parity(
    q_tensor: torch.Tensor,
    scale: torch.Tensor,
    dequantized: torch.Tensor,
    tolerance: float = 1e-5,
) -> ParityReport:
    """Verify numerical parity between INT8*scale and dequantized tensor."""
    with torch.no_grad():
        ref = q_tensor.to(torch.float32) * scale.to(torch.float32)
        cand = dequantized.detach().to(torch.float32)
        diff = (ref - cand).abs()
        max_abs = float(diff.max().item()) if diff.numel() > 0 else 0.0
        mean_abs = float(diff.mean().item()) if diff.numel() > 0 else 0.0

        ref_flat = ref.reshape(-1)
        cand_flat = cand.reshape(-1)
        denom = float((ref_flat.norm() * cand_flat.norm()).item())
        cos = float((torch.dot(ref_flat, cand_flat) / denom).item()) if denom > 0.0 else 1.0

        passed = max_abs <= tolerance and cos >= 0.9999
        return ParityReport(
            passed=passed,
            max_abs_diff=max_abs,
            mean_abs_diff=mean_abs,
            cosine_similarity=cos,
            tolerance=tolerance,
        )


class ProgressiveUnfreezeManager:
    """Selects, unfreezes, protects, and refreezes neural blocks on CPU."""

    def __init__(
        self,
        base_trainable_params: int = 73_586_059,
        max_concurrent_unfrozen_blocks: int = 4,
        anchor_penalty_weight: float = 1e-3,
        max_retention_ce_delta: float = 0.10,
    ) -> None:
        self.base_trainable_params = base_trainable_params
        self.max_concurrent_unfrozen_blocks = max_concurrent_unfrozen_blocks
        self.anchor_penalty_weight = anchor_penalty_weight
        self.max_retention_ce_delta = max_retention_ce_delta
        self.records: Dict[str, UnfrozenBlockRecord] = {}

    @property
    def active_unfrozen_count(self) -> int:
        return sum(1 for r in self.records.values() if r.status == "UNFROZEN")

    @property
    def current_trainable_params(self) -> int:
        extra = sum(
            r.trainable_param.numel()
            for r in self.records.values()
            if r.status == "UNFROZEN"
        )
        return self.base_trainable_params + extra

    def select_blocks(
        self,
        candidate_scores: Dict[str, float],
        budget: Optional[int] = None,
    ) -> List[str]:
        """Select top-scoring frozen blocks within concurrent unfreeze budget."""
        cap = self.max_concurrent_unfrozen_blocks if budget is None else budget
        available = max(0, cap - self.active_unfrozen_count)
        if available == 0:
            return []
        eligible = [
            (name, score)
            for name, score in candidate_scores.items()
            if name not in self.records or self.records[name].status != "UNFROZEN"
        ]
        eligible.sort(key=lambda kv: kv[1], reverse=True)
        return [name for name, _ in eligible[:available]]

    def unfreeze_block(
        self,
        name: str,
        q_tensor: torch.Tensor,
        scale: torch.Tensor,
        tolerance: float = 1e-5,
    ) -> Tuple[nn.Parameter, ParityReport]:
        """Convert a frozen INT8 buffer to a trainable FP32 parameter."""
        if self.active_unfrozen_count >= self.max_concurrent_unfrozen_blocks:
            raise RuntimeError("Concurrent unfrozen block budget exhausted")

        fp = dequantize_int8_buffer(q_tensor, scale, dtype=torch.float32)
        report = verify_dequant_parity(q_tensor, scale, fp, tolerance=tolerance)
        if not report.passed:
            raise ValueError(f"Dequantization parity failed for {name}: {report}")

        param = nn.Parameter(fp.clone(), requires_grad=True)
        self.records[name] = UnfrozenBlockRecord(
            name=name,
            original_int8=q_tensor.detach().cpu().clone(),
            original_scale=scale.detach().cpu().clone(),
            anchor_fp32=fp.detach().cpu().clone(),
            trainable_param=param,
            status="UNFROZEN",
        )
        return param, report

    def forgetting_penalty(self) -> torch.Tensor:
        """L2 anchor penalty on unfrozen blocks to prevent catastrophic forgetting."""
        total = torch.tensor(0.0, dtype=torch.float32)
        for rec in self.records.values():
            if rec.status == "UNFROZEN":
                anchor = rec.anchor_fp32.to(rec.trainable_param.device)
                total = total + torch.sum((rec.trainable_param - anchor) ** 2)
        return self.anchor_penalty_weight * total

    def refreeze_block(
        self,
        name: str,
        retention_ce_delta: float,
    ) -> Tuple[torch.Tensor, torch.Tensor, str]:
        """Refreeze an unfrozen block to INT8, or roll back if retention regressed."""
        rec = self.records.get(name)
        if rec is None or rec.status != "UNFROZEN":
            raise KeyError(f"Block {name} is not currently unfrozen")

        if retention_ce_delta > self.max_retention_ce_delta:
            rec.status = "ROLLED_BACK"
            return rec.original_int8.clone(), rec.original_scale.clone(), "ROLLED_BACK"

        q, scale = requantize_to_int8(rec.trainable_param)
        rec.status = "REFROZEN"
        rec.trainable_param.requires_grad_(False)
        return q, scale, "REFROZEN"
