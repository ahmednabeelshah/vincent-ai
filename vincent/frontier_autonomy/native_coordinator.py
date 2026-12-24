"""Autonomous coordinator for native expansion, progressive unfreezing, and checkpoint sync.

Connects `vincent.native_expansion`, `vincent.progressive_unfreeze`, and
`vincent.checkpoint_sync` into the 15-minute frontier autonomy loop.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch

from vincent.checkpoint_sync import (
    CheckpointStorageAdapter,
    IncrementalCheckpointSync,
    LocalFixtureStorageAdapter,
)
from vincent.native_expansion import (
    AdaptiveCapacityAllocator,
    ExpansionMetrics,
    NativeExpansionManager,
)
from vincent.progressive_unfreeze import ProgressiveUnfreezeManager


def discover_native_hypotheses(cycle_n: int) -> List[Dict[str, Any]]:
    """Synthesize dynamic native hypotheses beyond H-003, H-004, and H-006."""
    candidates = [
        (
            "native_expansion",
            "zero_init_residual_bank_growth",
            "native_617m_cpu",
            "muon_lite",
            {"bottleneck_dim": 64, "min_gain_pp": 0.5, "max_ret_ce": 0.10},
        ),
        (
            "progressive_unfreeze",
            "reversible_int8_block_unfreeze_anchor",
            "native_617m_cpu",
            "int8_adamw",
            {"max_concurrent_blocks": 4, "anchor_weight": 1e-3, "parity_tol": 1e-5},
        ),
        (
            "checkpoint_sync",
            "incremental_delta_cas_promotion",
            "native_617m_cpu",
            "adamw",
            {"protocol": "1.0.0", "verify_reconstruction": True},
        ),
    ]
    out: List[Dict[str, Any]] = []
    for idx, (track, mech, tier, opt, params) in enumerate(candidates):
        tag = hashlib.sha256(f"{cycle_n}:{track}:{mech}:{params}".encode()).hexdigest()[:6].upper()
        out.append(
            {
                "id": f"NAT-{track[:6].upper()}-{tag}",
                "track": track,
                "mechanism": mech,
                "tier": tier,
                "optimizer": opt,
                "params": params,
                "cycle": cycle_n,
            }
        )
    return out


def run_native_coordination_step(
    *,
    work_dir: Path,
    parent_sha256: str,
    hidden_dim: int = 128,
    metrics: Optional[ExpansionMetrics] = None,
    adapter: Optional[CheckpointStorageAdapter] = None,
) -> Dict[str, Any]:
    """Execute one bounded native expansion + unfreeze + sync coordination step."""
    storage = adapter or LocalFixtureStorageAdapter(work_dir / "checkpoint_sync_store")
    sync = IncrementalCheckpointSync(storage)

    if sync.get_active_version().get("active_version") is None:
        if not isinstance(storage, LocalFixtureStorageAdapter):
            raise RuntimeError(
                "Refusing to seed a remote checkpoint volume with synthetic fixture tensors"
            )
        base_q = torch.randint(-64, 64, (hidden_dim, hidden_dim), dtype=torch.int8)
        base_s = torch.tensor(0.02, dtype=torch.float32)
        sync.init_base_checkpoint(
            "v0.0.0",
            {"block.0.weight_q": base_q, "block.0.weight_scale": base_s},
            author_agent="frontier-coordinator",
        )

    active_ver = sync.get_active_version()["active_version"]
    m = metrics or ExpansionMetrics(
        intelligence_gain_pp=1.2,
        retention_ce_delta=0.02,
        template_acc_delta=0.0,
        cpu_tokens_per_sec=100.0,
        baseline_tokens_per_sec=100.0,
        peak_rss_bytes=512 * 1024 * 1024,
    )

    allocator = AdaptiveCapacityAllocator()
    decision = allocator.evaluate_expansion(
        m,
        bank_grad_norms=[0.8, 1.4, 0.3],
        bank_saturation=[0.6, 0.9, 0.2],
    )

    exp_mgr = NativeExpansionManager(
        parent_checkpoint_sha256=parent_sha256,
        hidden_dim=hidden_dim,
    )
    unfreeze_mgr = ProgressiveUnfreezeManager()

    expanded_tensors: Dict[str, torch.Tensor] = {}
    if decision.action in ("EXPAND_BANK", "EXPAND_BLOCK"):
        bank = exp_mgr.add_expansion_bank(bottleneck_dim=32, reason=decision.reason)
        for k, v in bank.state_dict().items():
            expanded_tensors[f"expansion_bank.{bank.bank_id}.{k}"] = v.detach().cpu().clone()

    # Reversible unfreeze + parity check + refreeze
    base_state = sync.reconstruct_checkpoint(active_ver)
    param, parity = unfreeze_mgr.unfreeze_block(
        "block.0.weight",
        base_state["block.0.weight_q"],
        base_state["block.0.weight_scale"],
    )
    q_new, s_new, refreeze_status = unfreeze_mgr.refreeze_block(
        "block.0.weight",
        retention_ce_delta=m.retention_ce_delta,
    )

    cand_ver = f"v0.0.{int(active_ver.split('.')[-1]) + 1}"
    manifest = sync.save_delta_checkpoint(
        version=cand_ver,
        parent_version=active_ver,
        modified_tensors={"block.0.weight_q": q_new, "block.0.weight_scale": s_new},
        expanded_tensors=expanded_tensors,
        author_agent="frontier-coordinator",
        metrics={"intelligence_gain_pp": m.intelligence_gain_pp, "decision": decision.action},
    )
    # This coordinator only creates a candidate. Promotion is a separate
    # admission step requiring an independently reviewed CPU receipt digest.
    return {
        "decision": decision.action,
        "parity_passed": parity.passed,
        "refreeze_status": refreeze_status,
        "candidate_version": cand_ver,
        "candidate_status": manifest.status,
        "promotion_status": "AWAITING_INDEPENDENT_VALIDATION",
        "promoted_version": None,
        "reconstructed_sha256": manifest.reconstructed_sha256,
        "total_semantic_coefficients": exp_mgr.total_semantic_coefficients,
    }
