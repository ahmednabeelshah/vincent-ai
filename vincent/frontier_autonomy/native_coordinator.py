"""Fail-closed native adaptive research coordinator.

The default path is explicitly a synthetic fixture. Native checkpoint execution
requires a separately authenticated manifest and is intentionally not inferred
from caller-supplied tensors or a model object.
"""
from __future__ import annotations

import hashlib
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from vincent.checkpoint_sync import (
    CheckpointStorageAdapter, IncrementalCheckpointSync, LocalFixtureStorageAdapter,
    capture_rng_state, restore_rng_state, _tensor_dict_sha256,
)
from vincent.native_expansion import AdaptiveCapacityAllocator, ExpansionMetrics, NativeExpansionManager, ZeroInitResidualBank
from vincent.progressive_unfreeze import ProgressiveUnfreezeManager
from vincent.frontier_autonomy.scientific_evaluation import (
    benchmark_inference, evaluate_task_accuracy, evaluate_retention_cross_entropy,
)


class NativeExpandableModelWrapper(nn.Module):
    """Task-gated residual fusion with interference-aware branch scaling."""

    def __init__(
        self, base_model: nn.Module, unfrozen_param: nn.Parameter,
        expansion_banks: Sequence[ZeroInitResidualBank], output_head: Optional[nn.Module] = None,
    ) -> None:
        super().__init__()
        self.base_model = base_model
        self.unfrozen_param = unfrozen_param
        self.expansion_banks = nn.ModuleList(list(expansion_banks))
        self.output_head = output_head if output_head is not None else nn.Identity()
        self.fusion_gate = nn.Linear(unfrozen_param.shape[1], len(expansion_banks) + 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base = self.base_model(x) + (x @ self.unfrozen_param.T)
        branches = [base] + [bank(x) for bank in self.expansion_banks]
        gate = torch.softmax(self.fusion_gate(x.mean(dim=1) if x.ndim == 3 else x), dim=-1)
        if gate.ndim > 1 and gate.shape[0] != base.shape[0]:
            gate = gate.mean(dim=0, keepdim=True)
        fused = torch.zeros_like(base)
        for i, branch in enumerate(branches):
            weight = gate[..., i:i+1]
            while weight.ndim < branch.ndim:
                weight = weight.unsqueeze(1)
            fused = fused + branch * weight
        return self.output_head(fused)

    def interference_penalty(self) -> torch.Tensor:
        """Penalize correlated expansion projections to reduce branch interference."""
        weights = [b.down.weight.flatten() for b in self.expansion_banks]
        if len(weights) < 2:
            return torch.zeros((), device=self.unfrozen_param.device)
        penalty = torch.zeros((), device=self.unfrozen_param.device)
        for i in range(len(weights)):
            for j in range(i + 1, len(weights)):
                a, b = weights[i], weights[j]
                n = min(a.numel(), b.numel())
                penalty = penalty + torch.nn.functional.cosine_similarity(a[:n], b[:n], dim=0).pow(2)
        return penalty


def discover_native_hypotheses(cycle_n: int, recent_metrics: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
    m = recent_metrics or {}
    ret_delta = float(m.get("retention_ce_delta", 0.0))
    gain = float(m.get("accuracy_gain_mean", 0.0))
    discovered = []
    if ret_delta > 0.02:
        discovered.append(("progressive_unfreeze", "retention_aware_anchor_sweep", "adamw", {"anchor_weight": 5e-3, "max_concurrent_blocks": 2}))
    if gain <= 0.0:
        discovered.append(("native_expansion", "evidence_gated_functional_fusion", "adamw", {"bottleneck_dim": 64, "min_accuracy_gain": 0.01}))
    if not discovered:
        discovered.append(("adaptive_fusion", "task_gated_interference_reduction", "adamw", {"min_accuracy_gain": 0.01}))
    result = []
    for track, mechanism, optimizer, params in discovered:
        fingerprint = hashlib.sha256(f"{cycle_n}:{track}:{mechanism}:{params}".encode()).hexdigest()
        result.append({"id": f"NAT-{track[:6].upper()}-{fingerprint[:8].upper()}", "fingerprint": fingerprint, "track": track, "mechanism": mechanism, "tier": "native_617m_cpu", "optimizer": optimizer, "params": params, "cycle": cycle_n})
    return result


def load_verified_native_checkpoint(bundle_dir: Path, volume: Path, bridge_dir: Path):
    """Load only through the repository's immutable V9B custody verifier."""
    from scripts.vincent_native_v9b import restore_private_model
    model, tokenizer, meta = restore_private_model(str(bundle_dir), str(volume), str(bridge_dir))
    return model, tokenizer, meta


def _validate_classification_batches(batches: Sequence[Tuple[torch.Tensor, torch.Tensor]], label: str) -> None:
    if not batches:
        raise ValueError(f"{label} batches must not be empty")
    for x, y in batches:
        if y.ndim not in (1, 2) or y.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
            raise TypeError(f"{label} targets must be 1-D class indices or 2-D token indices")


def evaluate_heldout_and_retention(model: nn.Module, heldout_batches, retention_batches) -> Dict[str, float]:
    """Return genuine task accuracy and token-level retention cross-entropy."""
    heldout = evaluate_task_accuracy(model, heldout_batches)
    retention = evaluate_retention_cross_entropy(model, retention_batches)
    return {
        "heldout_accuracy": heldout.accuracy,
        "heldout_cross_entropy": heldout.cross_entropy,
        "retention_accuracy": retention.accuracy,
        "retention_cross_entropy": retention.cross_entropy,
    }


def select_adaptive_optimizer(parameters, *, retention_ce_delta: float, grad_norm: float):
    """Select vectorized CPU optimizer and step size from prior retention/gradient evidence."""
    from ..neural_fusion.cpu_training import make_cpu_adamw, make_cpu_sgd
    if retention_ce_delta > 0.02 or grad_norm > 10.0:
        return make_cpu_adamw(parameters, lr=2.5e-4, weight_decay=0.01, foreach=True), "adamw_retention_conservative"
    if 0.0 < grad_norm < 0.1:
        return make_cpu_sgd(parameters, lr=1e-2, momentum=0.9, foreach=True), "sgd_low_gradient"
    return make_cpu_adamw(parameters, lr=1e-3, weight_decay=0.01, foreach=True), "adamw_default"


def run_native_coordination_step(
    *, work_dir: Path, parent_sha256: str, base_model: nn.Module,
    model_tensors: Dict[str, torch.Tensor], train_batches,
    heldout_batches, retention_batches, adapter: Optional[CheckpointStorageAdapter] = None,
    resume_from_version: Optional[str] = None, live_promotion_enabled: bool = False,
    fixture_mode: bool = False, authenticated_native_manifest: Optional[Dict[str, Any]] = None,
    recent_metrics: Optional[Dict[str, float]] = None,
    native_manifest_verifier: Optional[Callable[[Dict[str, Any], Dict[str, torch.Tensor], nn.Module], bool]] = None,
    output_head: Optional[nn.Module] = None,
) -> Dict[str, Any]:
    """Run a fixture-backed or explicitly authenticated native candidate step."""
    if not fixture_mode:
        manifest = authenticated_native_manifest or {}
        if (manifest.get("verified") is not True or manifest.get("signature_verified") is not True
                or manifest.get("custody_verified") is not True or manifest.get("parent_sha256") != parent_sha256
                or manifest.get("semantic_coefficients") != 617426443
                or manifest.get("bank_count") != 27 or manifest.get("block_count") != 56
                or manifest.get("tensor_count") != len(model_tensors)
                or manifest.get("tensor_inventory_sha256") != _tensor_dict_sha256(model_tensors)
                or manifest.get("model_state_sha256") != _tensor_dict_sha256({
                    **{f"base.{k}": v.detach().cpu() for k, v in base_model.state_dict().items()},
                    **({f"head.{k}": v.detach().cpu() for k, v in output_head.state_dict().items()} if output_head is not None else {}),
                })
                or native_manifest_verifier is None
                or native_manifest_verifier(manifest, model_tensors, base_model) is not True):
            raise PermissionError("Native mode requires a trusted manifest verifier, authenticated custody, signed parent, exact architecture and matching complete tensor/model digests; use fixture_mode=True only for synthetic tests")
        if adapter is None or resume_from_version is None:
            raise PermissionError("Native mode requires an explicitly configured authorized checkpoint adapter and existing parent version")
    if not parent_sha256 or len(parent_sha256) != 64 or any(c not in "0123456789abcdef" for c in parent_sha256.lower()):
        raise ValueError("parent_sha256 must be a full SHA-256 digest")
    if "block.0.weight_q" not in model_tensors or "block.0.weight_scale" not in model_tensors:
        raise KeyError("model_tensors must contain block.0.weight_q and block.0.weight_scale")
    _validate_classification_batches(train_batches, "Training")
    _validate_classification_batches(heldout_batches, "Held-out")
    _validate_classification_batches(retention_batches, "Retention")

    storage = adapter or LocalFixtureStorageAdapter(work_dir / "checkpoint_sync_store")
    sync = IncrementalCheckpointSync(storage, live_promotion_enabled=live_promotion_enabled)
    if sync.get_active_version().get("active_version") is None:
        if not fixture_mode:
            raise PermissionError("Native checkpoint base must be pre-existing and verified; caller-supplied tensors cannot initialize it")
        sync.init_base_checkpoint("v0.0.0", model_tensors, architecture_metadata={"hidden_dim": int(model_tensors["block.0.weight_q"].shape[0]), "execution_mode": "synthetic_fixture"}, author_agent="frontier-coordinator")

    active_ver = resume_from_version or sync.get_active_version()["active_version"]
    restored = sync.restore_training_state(active_ver)
    base_state = restored["weights"]
    start_step = int(restored["manifest"].training_step)
    if restored["rng_state"] is not None:
        restore_rng_state(restored["rng_state"])

    hidden_dim = int(base_state["block.0.weight_q"].shape[0])
    unfreeze_mgr = ProgressiveUnfreezeManager()
    param, parity = unfreeze_mgr.unfreeze_block("block.0.weight", base_state["block.0.weight_q"], base_state["block.0.weight_scale"])
    exp_mgr = NativeExpansionManager(parent_checkpoint_sha256=parent_sha256, hidden_dim=hidden_dim)
    prior = recent_metrics or {}
    has_saved_bank = any(key.startswith("expansion_banks.0.") for key in base_state)
    bank = None
    capacity_decision = "HOLD_NO_INDEPENDENT_ACCEPTANCE"
    if has_saved_bank:
        bank = exp_mgr.add_expansion_bank(bottleneck_dim=max(8, hidden_dim // 4), reason="restore_existing_candidate_overlay")
        capacity_decision = "RESTORE_EXISTING_CANDIDATE_OVERLAY"
    elif (prior.get("scientifically_accepted") is True and prior.get("decision") == "ACCEPT"
          and int(prior.get("seed_count", 0)) >= 5
          and all(key in prior for key in ("accuracy_gain_mean", "retention_ce_delta_mean",
                                           "candidate_tokens_per_sec", "baseline_tokens_per_sec",
                                           "candidate_peak_rss_bytes"))):
        prior_metrics = ExpansionMetrics(
            intelligence_gain_pp=float(prior["accuracy_gain_mean"]) * 100.0,
            retention_ce_delta=float(prior["retention_ce_delta_mean"]),
            template_acc_delta=float(prior["accuracy_gain_mean"]) * 100.0,
            cpu_tokens_per_sec=float(prior["candidate_tokens_per_sec"]),
            baseline_tokens_per_sec=float(prior["baseline_tokens_per_sec"]),
            peak_rss_bytes=int(prior["candidate_peak_rss_bytes"]),
        )
        capacity = AdaptiveCapacityAllocator().evaluate_expansion(
            prior_metrics,
            bank_grad_norms=[float(prior.get("grad_norm", 0.1))],
            bank_saturation=[float(prior.get("saturation", 0.1))],
        )
        capacity_decision = capacity.action
        if capacity.action in {"EXPAND_BANK", "EXPAND_BLOCK"}:
            bank = exp_mgr.add_expansion_bank(bottleneck_dim=max(8, hidden_dim // 4), reason="independently_accepted_paired_seed_evidence")
    banks = [bank] if bank is not None else []
    wrapper = NativeExpandableModelWrapper(base_model, param, banks, output_head=output_head)
    wrapper_state = wrapper.state_dict()
    for key, value in base_state.items():
        if key in wrapper_state and wrapper_state[key].shape == value.shape:
            wrapper_state[key].copy_(value)
    wrapper.load_state_dict(wrapper_state)
    optimizer, optimizer_policy = select_adaptive_optimizer(
        wrapper.parameters(),
        retention_ce_delta=float(prior.get("retention_ce_delta", 0.0)),
        grad_norm=float(prior.get("grad_norm", 0.0)),
    )
    if restored["optimizer_state"] is not None:
        from ..neural_fusion.cpu_training import restore_cpu_optimizer_state
        restore_cpu_optimizer_state(optimizer, restored["optimizer_state"])

    pre_eval = evaluate_heldout_and_retention(wrapper, heldout_batches, retention_batches)
    baseline_bench = benchmark_inference(wrapper, heldout_batches, warmup=1, repeats=3)
    wrapper.train()
    from ..neural_fusion.cpu_training import FoldedCPUTrainer, measure_peak_rss_bytes
    from ..neural_fusion.compiled_artifact_store import CompiledArtifactStore
    artifact_store = CompiledArtifactStore(work_dir / "compiled-artifacts")
    folded_trainer = FoldedCPUTrainer(wrapper, optimizer, max_grad_norm=None, artifact_store=artifact_store)
    started = time.perf_counter()
    total_training_items = total_training_tokens = total_training_examples = 0
    grad_norm = 0.0
    try:
        for bx, by in train_batches:
            def loss_closure():
                logits = wrapper(bx)
                if by.ndim == 2:
                    if logits.ndim != 3 or logits.shape[:2] != by.shape:
                        raise ValueError("Sequence training requires [batch, sequence, vocabulary] logits")
                    task_loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), by.long().reshape(-1))
                else:
                    task_loss = F.cross_entropy(logits, by.long())
                return task_loss + unfreeze_mgr.forgetting_penalty() + 1e-4 * wrapper.interference_penalty()
            step_receipt = folded_trainer.train_step(loss_closure)
            grad_norm = float(step_receipt["gradient_norm"])
            total_training_items += int(by.numel())
            total_training_examples += int(by.shape[0])
            if by.ndim == 2:
                total_training_tokens += int(by.numel())
    finally:
        folded_trainer.close()
        artifact_store.close()
    train_seconds = max(1e-9, time.perf_counter() - started)
    training_tokens_per_second = total_training_tokens / train_seconds if total_training_tokens else 0.0
    training_items_per_second = total_training_items / train_seconds
    training_peak_rss_bytes = measure_peak_rss_bytes()

    post_eval = evaluate_heldout_and_retention(wrapper, heldout_batches, retention_batches)
    candidate_bench = benchmark_inference(wrapper, heldout_batches, warmup=1, repeats=3)
    accuracy_gain_pp = (post_eval["heldout_accuracy"] - pre_eval["heldout_accuracy"]) * 100.0
    retention_ce_delta = post_eval["retention_cross_entropy"] - pre_eval["retention_cross_entropy"]
    throughput_ratio = candidate_bench.tokens_per_second / max(baseline_bench.tokens_per_second, 1e-9)
    # A single seed is diagnostic only. No single-run path can create scientific acceptance.
    metrics = ExpansionMetrics(
        intelligence_gain_pp=accuracy_gain_pp,
        retention_ce_delta=retention_ce_delta,
        template_acc_delta=accuracy_gain_pp,
        cpu_tokens_per_sec=candidate_bench.tokens_per_second,
        baseline_tokens_per_sec=baseline_bench.tokens_per_second,
        peak_rss_bytes=training_peak_rss_bytes,
    )
    decision = capacity_decision
    q_new, s_new, refreeze_status = unfreeze_mgr.refreeze_block("block.0.weight", retention_ce_delta=max(0.0, retention_ce_delta))
    next_patch = int(active_ver.split(".")[-1]) + 1
    cand_ver = f"v0.0.{next_patch}"
    modified = {"block.0.weight_q": q_new, "block.0.weight_scale": s_new}
    for name, value in wrapper.base_model.state_dict().items():
        modified[f"base_model.{name}"] = value.detach().cpu().clone()
    for name, value in wrapper.fusion_gate.state_dict().items():
        modified[f"fusion_gate.{name}"] = value.detach().cpu().clone()
    for name, value in wrapper.output_head.state_dict().items():
        modified[f"output_head.{name}"] = value.detach().cpu().clone()
    expanded = ({f"expansion_banks.0.{k}": v.detach().cpu().clone() for k, v in bank.state_dict().items()} if bank is not None else {})
    manifest = sync.save_delta_checkpoint(
        version=cand_ver, parent_version=active_ver, modified_tensors=modified,
        expanded_tensors=expanded, optimizer_state=optimizer.state_dict(),
        rng_state=capture_rng_state(), training_step=start_step + 1,
        architecture_metadata={"hidden_dim": hidden_dim, "bank_count": exp_mgr.total_bank_count, "execution_mode": "synthetic_fixture" if fixture_mode else "authenticated_native"},
        scientific_acceptance=False, acceptance_receipt_id="", author_agent="frontier-coordinator",
        metrics={
            "heldout_accuracy_pre": pre_eval["heldout_accuracy"], "heldout_accuracy_post": post_eval["heldout_accuracy"],
            "heldout_accuracy_gain_pp": accuracy_gain_pp, "retention_ce_delta": retention_ce_delta,
            "retention_accuracy_pre": pre_eval["retention_accuracy"], "retention_accuracy_post": post_eval["retention_accuracy"],
            "baseline_tokens_per_sec": baseline_bench.tokens_per_second, "candidate_tokens_per_sec": candidate_bench.tokens_per_second,
            "baseline_examples_per_sec": baseline_bench.examples_per_second, "candidate_examples_per_sec": candidate_bench.examples_per_second,
            "throughput_ratio": throughput_ratio, "baseline_latency_ms": baseline_bench.mean_latency_ms,
            "candidate_latency_ms": candidate_bench.mean_latency_ms, "baseline_peak_rss_bytes": baseline_bench.peak_rss_bytes,
            "candidate_peak_rss_bytes": candidate_bench.peak_rss_bytes, "rss_scope": "NOT_MEASURED_ISOLATED",
            "training_tokens": total_training_tokens, "training_tokens_per_sec": training_tokens_per_second,
            "training_items": total_training_items, "training_items_per_sec": training_items_per_second,
            "training_seconds": train_seconds, "training_peak_rss_bytes": training_peak_rss_bytes,
            "training_rss_scope": "PROCESS_HIGH_WATER_NOT_ISOLATED", "grad_norm": grad_norm,
            "allocator_decision": decision, "optimizer_policy": optimizer_policy, "scientific_acceptance": False,
        },
    )
    return {
        "decision": "CANDIDATE_ONLY" if decision not in {"HOLD_NO_INDEPENDENT_ACCEPTANCE", "HOLD"} else "HOLD",
        "execution_mode": "synthetic_fixture" if fixture_mode else "authenticated_native",
        "parity_passed": parity.passed, "refreeze_status": refreeze_status, "grad_norm": grad_norm,
        "candidate_version": manifest.version, "training_step": manifest.training_step,
        "heldout_accuracy_gain_pp": accuracy_gain_pp, "retention_ce_delta": retention_ce_delta,
        "throughput_ratio": throughput_ratio, "optimizer_policy": optimizer_policy, "capacity_decision": decision,
        "training_seconds": train_seconds, "training_tokens": total_training_tokens,
        "training_tokens_per_second": training_tokens_per_second, "training_items_per_second": training_items_per_second,
        "training_peak_rss_bytes": training_peak_rss_bytes,
        "training_rss_scope": "PROCESS_HIGH_WATER_NOT_ISOLATED", "scientific_acceptance": False,
        "live_promotion_enabled": live_promotion_enabled,
    }
