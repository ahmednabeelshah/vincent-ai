"""Tests for native weight expansion, progressive unfreezing, and checkpoint sync."""

from __future__ import annotations

import pytest
import torch

from vincent.checkpoint_sync import (
    IncrementalCheckpointSync,
    LocalFixtureStorageAdapter,
)
from vincent.frontier_autonomy.native_coordinator import (
    discover_native_hypotheses,
    run_native_coordination_step,
)
from vincent.native_expansion import (
    AdaptiveCapacityAllocator,
    ExpansionMetrics,
    NativeExpansionManager,
    ZeroInitResidualBank,
)
from vincent.progressive_unfreeze import (
    ProgressiveUnfreezeManager,
    dequantize_int8_buffer,
    requantize_to_int8,
    verify_dequant_parity,
)


def test_zero_init_residual_bank_preserves_forward_parity():
    bank = ZeroInitResidualBank(hidden_dim=16, bottleneck_dim=8, bank_id=27)
    x = torch.randn(4, 16)
    out = bank(x)
    assert torch.allclose(out, torch.zeros_like(out), atol=1e-7)


def test_native_expansion_manager_growth_and_rollback():
    mgr = NativeExpansionManager(parent_checkpoint_sha256="abc123", hidden_dim=16)
    base_coeffs = mgr.total_semantic_coefficients
    bank = mgr.add_expansion_bank(bottleneck_dim=8, reason="test")
    assert mgr.total_bank_count == 28
    assert mgr.total_semantic_coefficients == base_coeffs + bank.parameter_count()

    overlay = mgr.export_overlay_state()
    assert overlay["parent_checkpoint_sha256"] == "abc123"
    assert len(overlay["state_dict"]) > 0

    removed_id = mgr.rollback_last_bank()
    assert removed_id == 27
    assert mgr.total_semantic_coefficients == base_coeffs


def test_adaptive_capacity_allocator_gates():
    alloc = AdaptiveCapacityAllocator()
    hold_rss = ExpansionMetrics(2.0, 0.01, 0.0, 100.0, 100.0, peak_rss_bytes=4 * 1024**3)
    assert alloc.evaluate_expansion(hold_rss, [1.0], [1.0]).action == "HOLD"

    prune_ret = ExpansionMetrics(2.0, 0.25, 0.0, 100.0, 100.0, peak_rss_bytes=1024**3)
    assert alloc.evaluate_expansion(prune_ret, [1.0], [1.0]).action == "PRUNE"

    expand_ok = ExpansionMetrics(1.5, 0.02, 0.0, 95.0, 100.0, peak_rss_bytes=1024**3)
    dec = alloc.evaluate_expansion(expand_ok, [0.2, 1.5], [0.3, 0.9])
    assert dec.action == "EXPAND_BANK"
    assert dec.target_bank_id == 1


def test_progressive_unfreeze_parity_and_refreeze():
    q = torch.randint(-100, 100, (8, 8), dtype=torch.int8)
    scale = torch.tensor(0.05, dtype=torch.float32)
    fp = dequantize_int8_buffer(q, scale)
    report = verify_dequant_parity(q, scale, fp)
    assert report.passed

    mgr = ProgressiveUnfreezeManager(max_concurrent_unfrozen_blocks=2)
    selected = mgr.select_blocks({"b0": 0.9, "b1": 0.4, "b2": 0.7})
    assert selected == ["b0", "b2"]

    param, rep = mgr.unfreeze_block("b0", q, scale)
    assert rep.passed
    assert mgr.current_trainable_params > mgr.base_trainable_params

    # Simulate small update and refreeze
    with torch.no_grad():
        param.add_(0.01)
    assert mgr.forgetting_penalty().item() > 0.0

    q_out, s_out, status = mgr.refreeze_block("b0", retention_ce_delta=0.02)
    assert status == "REFROZEN"
    assert q_out.dtype == torch.int8
    assert s_out.dtype == torch.float32

    # Rollback on retention regression
    mgr.unfreeze_block("b1", q, scale)
    q_rb, _, rb_status = mgr.refreeze_block("b1", retention_ce_delta=0.50)
    assert rb_status == "ROLLED_BACK"
    assert torch.equal(q_rb, q)


def test_incremental_checkpoint_sync_and_cas_rollback(tmp_path):
    adapter = LocalFixtureStorageAdapter(tmp_path / "sync")
    sync = IncrementalCheckpointSync(adapter)

    w0 = torch.tensor([1.0, 2.0, 3.0])
    sync.init_base_checkpoint("v0.0.0", {"w": w0})
    assert sync.get_active_version()["active_version"] == "v0.0.0"

    w1 = torch.tensor([1.5, 2.5, 3.5])
    exp1 = torch.tensor([0.0, 0.0])
    sync.save_delta_checkpoint(
        version="v0.0.1",
        parent_version="v0.0.0",
        modified_tensors={"w": w1},
        expanded_tensors={"exp": exp1},
    )

    reconstructed = sync.reconstruct_checkpoint("v0.0.1")
    assert torch.equal(reconstructed["w"], w1)
    assert torch.equal(reconstructed["exp"], exp1)

    with pytest.raises(RuntimeError, match="CAS promotion conflict"):
        sync.promote_candidate("v0.0.1", expected_active_version="v9.9.9")

    promoted = sync.promote_candidate("v0.0.1", expected_active_version="v0.0.0")
    assert promoted.status == "PROMOTED"
    assert sync.get_active_version()["active_version"] == "v0.0.1"

    rolled = sync.rollback_to_version("v0.0.0")
    assert rolled["active_version"] == "v0.0.0"


def test_native_coordinator_end_to_end(tmp_path):
    hyps = discover_native_hypotheses(cycle_n=1)
    assert len(hyps) == 3

    res = run_native_coordination_step(
        work_dir=tmp_path,
        parent_sha256="deadbeef",
        hidden_dim=16,
    )
    assert res["parity_passed"] is True
    assert res["refreeze_status"] == "REFROZEN"
    assert res["promoted_version"] == "v0.0.1"
