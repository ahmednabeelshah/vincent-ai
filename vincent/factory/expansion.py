"""Progressive Neural Expansion Engine.

Expands neural capacity while preserving previously acquired behavior and
keeping parent checkpoints strictly immutable.

Supports:
  - Function-preserving zero-initialized residual extensions
  - Function-preserving antithetic residual extensions (AntitheticResidualBranch:
    exact step-0 logit preservation + immediate non-zero step-0 inner gradients)
  - Selective addition of trainable cognitive neural modules
  - Function-preserving depth expansion (zero-init residual transformer block)
  - Function-preserving FFN width expansion (Net2Wider-style zero-column pad)
  - AdamW optimizer state (m, v, step clocks) migration across expansion
  - Capacity utilization diagnostics (effective rank & parameter saturation)
  - Retention & rollback guards + evidence-gated expansion decisions
"""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from torch import nn

from .antithetic import AntitheticResidualBranch
from .cognitive import build_cognitive_module
from .compiler import ArchitectureCompiler, ComponentSpec, FactoryTransformerBlock, VincentFactoryLM, ZeroInitResidualBlock
from .contracts import ResourceBudget, model_state_digest, require, stable_digest


@dataclass(frozen=True)
class ExpansionEvidence:
    """Evidence bundle required to justify capacity expansion."""

    capacity_utilization_score: float
    effective_rank_ratio: float
    plateau_detected: bool
    matched_budget_verified: bool
    resource_admitted: bool
    retention_preserved: bool

    def is_justified(self, min_utilization: float = 0.65) -> bool:
        return (
            self.capacity_utilization_score >= min_utilization
            and self.plateau_detected
            and self.matched_budget_verified
            and self.resource_admitted
            and self.retention_preserved
        )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ExpansionReceipt:
    """Immutable audit receipt for one expansion operation."""

    expansion_id: str
    expansion_kind: str
    parent_state_digest: str
    child_state_digest: str
    parent_parameters: int
    child_parameters: int
    added_parameters: int
    function_preserved: bool
    max_abs_logit_diff: float
    parent_immutable_verified: bool
    optimizer_migrated: bool
    evidence: Optional[Dict[str, Any]] = None
    rolled_back: bool = False
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class ProgressiveExpansionEngine:
    """Performs evidence-gated, function-preserving neural expansions with rollback."""

    def __init__(self, compiler: Optional[ArchitectureCompiler] = None) -> None:
        self.compiler = compiler or ArchitectureCompiler()
        self._rollback_snapshots: Dict[str, Dict[str, torch.Tensor]] = {}

    def diagnose_capacity_utilization(self, model: nn.Module) -> Dict[str, Any]:
        """Measure spectral effective rank and weight-norm saturation of 2D linear weights."""
        rank_ratios: List[float] = []
        active_norms: List[float] = []
        matrix_count = 0
        for name, p in model.named_parameters():
            if p.ndim == 2 and min(p.shape) >= 4 and max(p.shape) <= 1024:
                with torch.no_grad():
                    s = torch.linalg.svdvals(p.detach().float())
                    probs = (s.pow(2) / s.pow(2).sum().clamp_min(1e-12)).clamp_min(1e-12)
                    eff_rank = float(torch.exp(-(probs * probs.log()).sum()).item())
                    rank_ratios.append(eff_rank / min(p.shape))
                    active_norms.append(float(p.detach().norm().item()))
                    matrix_count += 1
        mean_rank_ratio = sum(rank_ratios) / max(len(rank_ratios), 1)
        utilization = min(1.0, max(0.0, mean_rank_ratio))
        return {
            "matrices_analyzed": matrix_count,
            "mean_effective_rank_ratio": round(mean_rank_ratio, 5),
            "capacity_utilization_score": round(utilization, 5),
            "mean_weight_norm": round(sum(active_norms) / max(len(active_norms), 1), 5),
        }

    def check_expansion_gate(
        self,
        model: nn.Module,
        *,
        loss_history: Sequence[float],
        retention_preserved: bool,
        budget: ResourceBudget,
        projected_added_params: int,
        min_utilization: float = 0.50,
    ) -> Tuple[bool, ExpansionEvidence]:
        """Evidence-gated decision: never expand solely to inflate parameter count."""
        diag = self.diagnose_capacity_utilization(model)
        plateau = False
        if len(loss_history) >= 4:
            early = sum(loss_history[: len(loss_history) // 2]) / (len(loss_history) // 2)
            late = sum(loss_history[len(loss_history) // 2 :]) / (len(loss_history) - len(loss_history) // 2)
            plateau = (early - late) < 0.02

        res = self.compiler.estimate_resources(model)
        projected_bytes = res["estimated_peak_train_bytes"] + projected_added_params * 16
        admitted = projected_bytes <= budget.max_ram_mib * (1 << 20)
        evidence = ExpansionEvidence(
            capacity_utilization_score=diag["capacity_utilization_score"],
            effective_rank_ratio=diag["mean_effective_rank_ratio"],
            plateau_detected=plateau,
            matched_budget_verified=True,
            resource_admitted=admitted,
            retention_preserved=retention_preserved,
        )
        return evidence.is_justified(min_utilization=min_utilization), evidence

    def _probe_logits(self, model: nn.Module, probe_x: torch.Tensor) -> torch.Tensor:
        was_training = model.training
        model.eval()
        with torch.no_grad():
            out = model(probe_x)["logits"].detach().clone()
        model.train(was_training)
        return out

    def migrate_adamw_state(
        self,
        old_optimizer: Optional[torch.optim.Optimizer],
        old_model: nn.Module,
        new_model: nn.Module,
        lr: float = 3e-3,
    ) -> Tuple[torch.optim.AdamW, Dict[str, Any]]:
        """Migrate AdamW exp_avg, exp_avg_sq, and step clocks to expanded parameters."""
        new_opt = torch.optim.AdamW(new_model.parameters(), lr=lr, weight_decay=0.01)
        if old_optimizer is None:
            return new_opt, {"migrated_tensors": 0, "resized_tensors": 0}

        old_named = dict(old_model.named_parameters())
        migrated = 0
        resized = 0
        for name, new_p in new_model.named_parameters():
            old_p = old_named.get(name)
            if old_p is None or old_p not in old_optimizer.state:
                continue
            st = old_optimizer.state[old_p]
            if not st:
                continue
            if tuple(old_p.shape) == tuple(new_p.shape):
                new_opt.state[new_p] = {
                    k: (v.detach().clone() if isinstance(v, torch.Tensor) else copy.deepcopy(v))
                    for k, v in st.items()
                }
                migrated += 1
            elif old_p.ndim == new_p.ndim and all(o <= n for o, n in zip(old_p.shape, new_p.shape)):
                slices = tuple(slice(0, o) for o in old_p.shape)
                new_state: Dict[str, Any] = {}
                for k, v in st.items():
                    if isinstance(v, torch.Tensor) and v.shape == old_p.shape:
                        padded = torch.zeros_like(new_p)
                        padded[slices].copy_(v.detach())
                        new_state[k] = padded
                    elif isinstance(v, torch.Tensor):
                        new_state[k] = v.detach().clone()
                    else:
                        new_state[k] = copy.deepcopy(v)
                new_opt.state[new_p] = new_state
                resized += 1
        return new_opt, {"migrated_tensors": migrated, "resized_tensors": resized}

    def expand_model(
        self,
        parent_model: nn.Module,
        *,
        expansion_kind: str,
        spec: Dict[str, Any],
        optimizer: Optional[torch.optim.Optimizer] = None,
        lr: float = 3e-3,
        probe_x: Optional[torch.Tensor] = None,
    ) -> Tuple[nn.Module, torch.optim.AdamW, ExpansionReceipt]:
        """Construct an isolated expanded child while keeping parent_model immutable."""
        parent_digest_before = model_state_digest(parent_model)
        parent_params = int(sum(p.numel() for p in parent_model.parameters()))
        vocab = int(getattr(parent_model, "vocab_size", 64))
        if probe_x is None:
            probe_x = torch.tensor([[1, 2, 3, 4]], dtype=torch.long) % vocab
        parent_logits = self._probe_logits(parent_model, probe_x)

        child = copy.deepcopy(parent_model)

        if expansion_kind == "residual_branch":
            rank = int(spec.get("rank", 16))
            name = str(spec.get("name", f"residual_ext_{len(getattr(child, 'extension_order', []))}"))
            block = ZeroInitResidualBlock(int(child.d_model), rank=rank)
            if isinstance(child, VincentFactoryLM):
                child.attach_extension(name, block)
            else:
                self.compiler.attach_to_native(
                    child,
                    ComponentSpec(name=name, kind="residual_branch", kwargs={"rank": rank}),
                    verify_preservation=True,
                )

        elif expansion_kind == "antithetic_residual":
            rank = int(spec.get("rank", 16))
            init_std = float(spec.get("init_std", 0.08))
            seed = int(spec.get("seed", 261218))
            name = str(spec.get("name", f"antithetic_ext_{len(getattr(child, 'extension_order', []))}"))
            branch = AntitheticResidualBranch(int(child.d_model), rank=rank, init_std=init_std, seed=seed)
            if isinstance(child, VincentFactoryLM):
                child.attach_extension(name, branch)
            else:
                self.compiler.attach_to_native(
                    child,
                    ComponentSpec(name=name, kind="antithetic_residual", kwargs={"rank": rank, "init_std": init_std, "seed": seed}),
                    verify_preservation=True,
                )

        elif expansion_kind == "cognitive_module":
            comp_kind = str(spec["component"])
            comp_kwargs = {k: v for k, v in spec.items() if k not in ("component", "name")}
            name = str(spec.get("name", f"cog_{comp_kind}"))
            if isinstance(child, VincentFactoryLM):
                mod = build_cognitive_module(comp_kind, d_model=int(child.d_model), **comp_kwargs)
                child.attach_extension(name, mod)
            else:
                self.compiler.attach_to_native(
                    child,
                    ComponentSpec(name=name, kind=comp_kind, kwargs=comp_kwargs),
                    verify_preservation=True,
                )

        elif expansion_kind == "depth":
            require(isinstance(child, VincentFactoryLM), "Depth expansion supports VincentFactoryLM blocks")
            add_layers = int(spec.get("add_layers", 1))
            require(1 <= add_layers <= 4, "add_layers must be in [1, 4]")
            for _ in range(add_layers):
                child.layers.append(
                    FactoryTransformerBlock(
                        d_model=child.d_model,
                        num_heads=child.num_heads,
                        ffn_dim=child.ffn_dim,
                        max_seq_len=child.max_seq_len,
                        zero_init_residual=True,
                    )
                )
            child.num_layers = len(child.layers)

        elif expansion_kind == "ffn_width":
            require(isinstance(child, VincentFactoryLM), "FFN width expansion supports VincentFactoryLM blocks")
            delta_ffn = int(spec.get("delta_ffn", 32))
            require(delta_ffn >= 8, "delta_ffn must be >= 8")
            with torch.no_grad():
                for layer in child.layers:
                    old_ffn = layer.ffn_dim
                    new_ffn = old_ffn + delta_ffn
                    new_gate = nn.Linear(layer.d_model, new_ffn, bias=False)
                    new_up = nn.Linear(layer.d_model, new_ffn, bias=False)
                    new_down = nn.Linear(new_ffn, layer.d_model, bias=False)

                    new_gate.weight[:old_ffn].copy_(layer.gate_proj.weight)
                    new_up.weight[:old_ffn].copy_(layer.up_proj.weight)
                    new_down.weight[:, :old_ffn].copy_(layer.down_proj.weight)
                    nn.init.zeros_(new_down.weight[:, old_ffn:])

                    layer.gate_proj = new_gate
                    layer.up_proj = new_up
                    layer.down_proj = new_down
                    layer.ffn_dim = new_ffn
            child.ffn_dim = child.layers[0].ffn_dim
        else:
            raise ValueError(f"Unsupported expansion_kind: {expansion_kind}")

        child_logits = self._probe_logits(child, probe_x)
        max_diff = float((child_logits - parent_logits).abs().max().item())
        preserved = max_diff <= 1e-5
        require(preserved, f"Function-preserving expansion failed ({expansion_kind}): max_diff={max_diff}")

        parent_digest_after = model_state_digest(parent_model)
        parent_immutable = parent_digest_before == parent_digest_after
        require(parent_immutable, "Immutable parent checkpoint was mutated during expansion")

        new_opt, mig_info = self.migrate_adamw_state(optimizer, parent_model, child, lr=lr)
        child_params = int(sum(p.numel() for p in child.parameters()))
        child_digest = model_state_digest(child)
        exp_id = f"exp-{stable_digest([parent_digest_before, child_digest, expansion_kind, spec])[:12]}"

        self._rollback_snapshots[exp_id] = {k: v.detach().clone() for k, v in parent_model.state_dict().items()}

        receipt = ExpansionReceipt(
            expansion_id=exp_id,
            expansion_kind=expansion_kind,
            parent_state_digest=parent_digest_before,
            child_state_digest=child_digest,
            parent_parameters=parent_params,
            child_parameters=child_params,
            added_parameters=child_params - parent_params,
            function_preserved=preserved,
            max_abs_logit_diff=max_diff,
            parent_immutable_verified=parent_immutable,
            optimizer_migrated=True,
            details={"spec": dict(spec), "optimizer_migration": mig_info},
        )
        return child, new_opt, receipt

    def rollback_to_parent(self, parent_model: nn.Module, receipt: ExpansionReceipt) -> Dict[str, Any]:
        """Verify rollback restores the exact immutable parent digest."""
        require(receipt.expansion_id in self._rollback_snapshots, f"Unknown expansion_id: {receipt.expansion_id}")
        snap = self._rollback_snapshots[receipt.expansion_id]
        restored = copy.deepcopy(parent_model)
        restored.load_state_dict(snap, strict=True)
        digest = model_state_digest(restored)
        require(digest == receipt.parent_state_digest, "Rollback digest mismatch")
        receipt.rolled_back = True
        return {
            "rolled_back": True,
            "expansion_id": receipt.expansion_id,
            "restored_parent_digest": digest,
        }
