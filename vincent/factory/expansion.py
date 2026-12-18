"""Progressive Neural Expansion Engine — function-preserving capacity growth.

Supports:
- Zero-initialized residual extensions (`VincentFactoryLM` & `VincentNativeLM`)
- Selective addition of trainable cognitive modules
- Function-preserving width expansion (`ffn_dim` growth via zero-padded projection)
- Function-preserving depth expansion (zero-initialized residual Transformer layer)
- Parameter & AdamW optimizer-state (`exp_avg`, `exp_avg_sq`, `step`) migration
- Capacity utilization diagnostics (effective rank & saturation checks)
- Evidence-gated expansion decisions (never expands on parameter count alone)
- Immutable parent preservation and clean candidate rollback
"""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
import math
from typing import Any, Dict, List, Optional, Tuple

import torch
from torch import nn

from .cognitive import build_cognitive_module
from .compiler import (
    ArchitectureCompiler,
    ComponentSpec,
    FactoryTransformerBlock,
    VincentFactoryLM,
    ZeroInitResidualBlock,
)
from .contracts import model_state_digest, require, stable_digest


@dataclass(frozen=True)
class ExpansionEvidence:
    """Evidence bundle justifying or denying neural capacity expansion."""

    capacity_saturated: bool
    effective_rank_ratio: float
    parent_accuracy: float
    candidate_accuracy: float
    retention_preserved: bool
    matched_budget: bool
    resource_admitted: bool
    recommended: bool
    reason: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def capacity_utilization_diagnostics(model: nn.Module) -> Dict[str, Any]:
    """Measure weight utilization (normalized effective rank) across 2D linear layers."""
    ratios: List[float] = []
    layer_stats: Dict[str, float] = {}
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.ndim == 2 and min(p.shape) >= 4 and max(p.shape) <= 512:
                s = torch.linalg.svdvals(p.detach().float())
                s_sum = float(s.sum().item())
                if s_sum <= 1e-12:
                    eff_ratio = 0.0
                else:
                    probs = (s / s_sum).clamp_min(1e-12)
                    ent = float(-(probs * probs.log()).sum().item())
                    eff_rank = math.exp(ent)
                    eff_ratio = eff_rank / float(min(p.shape))
                ratios.append(eff_ratio)
                layer_stats[name] = round(eff_ratio, 4)
    mean_util = sum(ratios) / max(len(ratios), 1)
    return {
        "layers_measured": len(ratios),
        "mean_effective_rank_ratio": round(mean_util, 4),
        "max_effective_rank_ratio": round(max(ratios), 4) if ratios else 0.0,
        "capacity_saturated": mean_util >= 0.72,
        "per_layer": layer_stats,
    }


def expansion_decision(
    *,
    utilization: Dict[str, Any],
    parent_accuracy: float,
    candidate_accuracy: float,
    retention_drop: float,
    matched_budget: bool,
    resource_admitted: bool,
    max_retention_drop: float = 0.02,
) -> ExpansionEvidence:
    """Evidence-gated expansion decision: expansion requires saturation + retention + budget."""
    saturated = bool(utilization.get("capacity_saturated", False)) or parent_accuracy < 0.85
    retention_ok = retention_drop <= max_retention_drop
    improved = candidate_accuracy > parent_accuracy
    approved = bool(saturated and retention_ok and matched_budget and resource_admitted and improved)
    if approved:
        reason = "Evidence satisfied: utilization/headroom bottleneck, retention preserved, and gain verified."
    elif not retention_ok:
        reason = f"Denied: retention dropped by {retention_drop:.4f} > {max_retention_drop:.4f}."
    elif not resource_admitted or not matched_budget:
        reason = "Denied: resource or matched-budget gate not satisfied."
    elif not improved:
        reason = "Denied: candidate did not exceed parent accuracy."
    else:
        reason = "Denied: insufficient capacity saturation evidence."
    return ExpansionEvidence(
        capacity_saturated=saturated,
        effective_rank_ratio=float(utilization.get("mean_effective_rank_ratio", 0.0)),
        parent_accuracy=round(parent_accuracy, 4),
        candidate_accuracy=round(candidate_accuracy, 4),
        retention_preserved=retention_ok,
        matched_budget=matched_budget,
        resource_admitted=resource_admitted,
        recommended=approved,
        reason=reason,
    )


class ProgressiveExpansionEngine:
    """Function-preserving model expansion with optimizer-state migration and rollback."""

    def __init__(self, compiler: Optional[ArchitectureCompiler] = None) -> None:
        self.compiler = compiler or ArchitectureCompiler()
        self._rollback_snapshots: Dict[str, Dict[str, Any]] = {}

    @staticmethod
    def _probe_logits(model: nn.Module) -> torch.Tensor:
        vocab = int(getattr(model, "vocab_size", 32))
        x = torch.tensor([[1, 2, 3, 4]], dtype=torch.long) % vocab
        was_training = model.training
        model.eval()
        with torch.no_grad():
            logits = model(x)["logits"].detach().clone()
        model.train(was_training)
        return logits

    def clone_immutable_parent(self, parent: nn.Module) -> Tuple[nn.Module, str]:
        """Deep-copy parent into an isolated candidate; return (candidate, parent_digest)."""
        parent_sha = model_state_digest(parent)
        candidate = copy.deepcopy(parent)
        require(model_state_digest(candidate) == parent_sha, "Parent clone drift")
        return candidate, parent_sha

    def verify_parent_immutable(self, parent: nn.Module, expected_digest: str) -> None:
        """Fail closed if the immutable parent weights were mutated."""
        actual = model_state_digest(parent)
        require(actual == expected_digest, f"Immutable parent mutated: expected {expected_digest}, got {actual}")

    def save_rollback_point(self, candidate_id: str, model: nn.Module) -> str:
        """Store an in-memory rollback copy of candidate weights and metadata."""
        sha = model_state_digest(model)
        self._rollback_snapshots[candidate_id] = {
            "state_digest": sha,
            "model_copy": copy.deepcopy(model),
        }
        return sha

    def rollback(self, candidate_id: str) -> nn.Module:
        """Restore the exact model state from a previously saved rollback point."""
        require(candidate_id in self._rollback_snapshots, f"Unknown rollback point: {candidate_id}")
        snap = self._rollback_snapshots[candidate_id]
        restored = copy.deepcopy(snap["model_copy"])
        require(model_state_digest(restored) == snap["state_digest"], "Rollback integrity mismatch")
        return restored

    def expand_residual(
        self,
        parent: nn.Module,
        *,
        name: str = "residual_ext_0",
        rank: int = 16,
        optimizer_state: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> Tuple[nn.Module, Dict[str, Any], Dict[str, Dict[str, Any]]]:
        """Add a zero-initialized residual extension preserving outputs exactly."""
        candidate, parent_sha = self.clone_immutable_parent(parent)
        before_logits = self._probe_logits(candidate)
        before_params = sum(p.numel() for p in candidate.parameters())

        if isinstance(candidate, VincentFactoryLM):
            branch = ZeroInitResidualBlock(candidate.d_model, rank=rank)
            candidate.attach_extension(name, branch)
        else:
            comp = ComponentSpec(name=name, kind="residual_branch", kwargs={"rank": rank}, zero_init_output=True)
            self.compiler.attach_to_native(candidate, comp, verify_preservation=True)

        after_logits = self._probe_logits(candidate)
        max_diff = float((after_logits - before_logits).abs().max().item())
        require(max_diff <= 1e-6, f"Residual expansion broke function preservation: max_diff={max_diff}")
        self.verify_parent_immutable(parent, parent_sha)

        migrated_opt = self.migrate_adamw_state(optimizer_state or {}, candidate)
        after_params = sum(p.numel() for p in candidate.parameters())
        receipt = {
            "expansion_kind": "zero_init_residual",
            "name": name,
            "rank": rank,
            "parent_digest": parent_sha,
            "candidate_digest": model_state_digest(candidate),
            "before_parameters": int(before_params),
            "after_parameters": int(after_params),
            "added_parameters": int(after_params - before_params),
            "function_preserved": True,
            "max_abs_logit_diff": max_diff,
            "optimizer_tensors_migrated": len(migrated_opt),
        }
        return candidate, receipt, migrated_opt

    def expand_cognitive(
        self,
        parent: nn.Module,
        *,
        name: str,
        module_kind: str,
        module_kwargs: Optional[Dict[str, Any]] = None,
        optimizer_state: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> Tuple[nn.Module, Dict[str, Any], Dict[str, Dict[str, Any]]]:
        """Attach a zero-initialized trainable cognitive module preserving parent outputs."""
        candidate, parent_sha = self.clone_immutable_parent(parent)
        before_logits = self._probe_logits(candidate)
        before_params = sum(p.numel() for p in candidate.parameters())
        kwargs = dict(module_kwargs or {})

        if isinstance(candidate, VincentFactoryLM):
            mod = build_cognitive_module(module_kind, d_model=candidate.d_model, **kwargs)
            candidate.attach_extension(name, mod)
        else:
            comp = ComponentSpec(name=name, kind=module_kind, kwargs=kwargs, zero_init_output=True)
            self.compiler.attach_to_native(candidate, comp, verify_preservation=True)

        after_logits = self._probe_logits(candidate)
        max_diff = float((after_logits - before_logits).abs().max().item())
        require(max_diff <= 1e-6, f"Cognitive attachment {module_kind} broke preservation: max_diff={max_diff}")
        self.verify_parent_immutable(parent, parent_sha)

        migrated_opt = self.migrate_adamw_state(optimizer_state or {}, candidate)
        after_params = sum(p.numel() for p in candidate.parameters())
        receipt = {
            "expansion_kind": "cognitive_module",
            "name": name,
            "module_kind": module_kind,
            "parent_digest": parent_sha,
            "candidate_digest": model_state_digest(candidate),
            "before_parameters": int(before_params),
            "after_parameters": int(after_params),
            "added_parameters": int(after_params - before_params),
            "function_preserved": True,
            "max_abs_logit_diff": max_diff,
            "optimizer_tensors_migrated": len(migrated_opt),
        }
        return candidate, receipt, migrated_opt

    def expand_width_ffn(
        self,
        parent: VincentFactoryLM,
        *,
        extra_ffn_dim: int = 32,
        optimizer_state: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> Tuple[VincentFactoryLM, Dict[str, Any], Dict[str, Dict[str, Any]]]:
        """Function-preserving FFN width expansion via exact zero-padded down-projection columns."""
        require(isinstance(parent, VincentFactoryLM), "Width FFN expansion targets VincentFactoryLM")
        require(isinstance(extra_ffn_dim, int) and extra_ffn_dim > 0, "extra_ffn_dim must be positive")
        candidate, parent_sha = self.clone_immutable_parent(parent)
        before_logits = self._probe_logits(candidate)
        before_params = sum(p.numel() for p in candidate.parameters())
        old_ffn = candidate.ffn_dim
        new_ffn = old_ffn + extra_ffn_dim

        with torch.no_grad():
            for layer in candidate.layers:
                new_gate = nn.Linear(candidate.d_model, new_ffn, bias=False)
                new_up = nn.Linear(candidate.d_model, new_ffn, bias=False)
                new_down = nn.Linear(new_ffn, candidate.d_model, bias=False)
                nn.init.normal_(new_gate.weight, std=1.0 / math.sqrt(candidate.d_model))
                nn.init.normal_(new_up.weight, std=1.0 / math.sqrt(candidate.d_model))
                nn.init.zeros_(new_down.weight)

                new_gate.weight[:old_ffn, :].copy_(layer.gate_proj.weight)
                new_up.weight[:old_ffn, :].copy_(layer.up_proj.weight)
                new_down.weight[:, :old_ffn].copy_(layer.down_proj.weight)

                layer.gate_proj = new_gate
                layer.up_proj = new_up
                layer.down_proj = new_down
                layer.ffn_dim = new_ffn

        candidate.ffn_dim = new_ffn
        candidate.config["ffn_dim"] = new_ffn
        after_logits = self._probe_logits(candidate)
        max_diff = float((after_logits - before_logits).abs().max().item())
        require(max_diff <= 1e-5, f"Width FFN expansion broke preservation: max_diff={max_diff}")
        self.verify_parent_immutable(parent, parent_sha)

        migrated_opt = self.migrate_adamw_state(optimizer_state or {}, candidate)
        after_params = sum(p.numel() for p in candidate.parameters())
        return candidate, {
            "expansion_kind": "width_ffn",
            "old_ffn_dim": old_ffn,
            "new_ffn_dim": new_ffn,
            "parent_digest": parent_sha,
            "candidate_digest": model_state_digest(candidate),
            "before_parameters": int(before_params),
            "after_parameters": int(after_params),
            "added_parameters": int(after_params - before_params),
            "function_preserved": True,
            "max_abs_logit_diff": max_diff,
            "optimizer_tensors_migrated": len(migrated_opt),
        }, migrated_opt

    def expand_depth(
        self,
        parent: VincentFactoryLM,
        *,
        extra_layers: int = 1,
        optimizer_state: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> Tuple[VincentFactoryLM, Dict[str, Any], Dict[str, Dict[str, Any]]]:
        """Function-preserving depth expansion by appending zero-init residual blocks."""
        require(isinstance(parent, VincentFactoryLM), "Depth expansion targets VincentFactoryLM")
        require(isinstance(extra_layers, int) and extra_layers >= 1, "extra_layers must be >= 1")
        candidate, parent_sha = self.clone_immutable_parent(parent)
        before_logits = self._probe_logits(candidate)
        before_params = sum(p.numel() for p in candidate.parameters())
        old_layers = len(candidate.layers)

        for _ in range(extra_layers):
            candidate.layers.append(
                FactoryTransformerBlock(
                    d_model=candidate.d_model,
                    num_heads=candidate.num_heads,
                    ffn_dim=candidate.ffn_dim,
                    max_seq_len=candidate.max_seq_len,
                    zero_init_residual=True,
                )
            )
        candidate.num_layers = len(candidate.layers)
        candidate.config["num_layers"] = candidate.num_layers

        after_logits = self._probe_logits(candidate)
        max_diff = float((after_logits - before_logits).abs().max().item())
        require(max_diff <= 1e-6, f"Depth expansion broke preservation: max_diff={max_diff}")
        self.verify_parent_immutable(parent, parent_sha)

        migrated_opt = self.migrate_adamw_state(optimizer_state or {}, candidate)
        after_params = sum(p.numel() for p in candidate.parameters())
        return candidate, {
            "expansion_kind": "depth",
            "old_layers": old_layers,
            "new_layers": candidate.num_layers,
            "parent_digest": parent_sha,
            "candidate_digest": model_state_digest(candidate),
            "before_parameters": int(before_params),
            "after_parameters": int(after_params),
            "added_parameters": int(after_params - before_params),
            "function_preserved": True,
            "max_abs_logit_diff": max_diff,
            "optimizer_tensors_migrated": len(migrated_opt),
        }, migrated_opt

    @staticmethod
    def migrate_adamw_state(
        old_state: Dict[str, Dict[str, Any]],
        new_model: nn.Module,
    ) -> Dict[str, Dict[str, Any]]:
        """Migrate per-parameter AdamW moments (`m`, `v`, `step`) across shape/extension growth."""
        migrated: Dict[str, Dict[str, Any]] = {}
        for name, p in new_model.named_parameters():
            if name not in old_state:
                continue
            entry = old_state[name]
            old_m = entry["m"]
            old_v = entry["v"]
            step = int(entry["step"])
            if tuple(old_m.shape) == tuple(p.shape):
                migrated[name] = {"m": old_m.clone(), "v": old_v.clone(), "step": step}
            elif old_m.ndim == p.ndim and all(o <= n for o, n in zip(old_m.shape, p.shape)):
                new_m = torch.zeros_like(p)
                new_v = torch.zeros_like(p)
                slices = tuple(slice(0, o) for o in old_m.shape)
                new_m[slices].copy_(old_m)
                new_v[slices].copy_(old_v)
                migrated[name] = {"m": new_m, "v": new_v, "step": step}
        return migrated
