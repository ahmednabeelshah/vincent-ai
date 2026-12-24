"""Hardened tests for native weight expansion, progressive unfreezing, and checkpoint sync."""

from __future__ import annotations

import pytest
import torch

from vincent.checkpoint_sync import (
    CASConflictError,
    CorruptedManifestError,
    CyclicCheckpointError,
    ImmutableVersionError,
    IncrementalCheckpointSync,
    LocalFixtureStorageAdapter,
    UnauthorizedPromotionError,
    capture_rng_state,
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

    removed_id = mgr.rollback_last_bank()
    assert removed_id == 27
    assert mgr.total_semantic_coefficients == base_coeffs


def test_adaptive_capacity_allocator_gates():
    alloc = AdaptiveCapacityAllocator()
    hold_rss = ExpansionMetrics(2.0, 0.01, 0.0, 100.0, 100.0, peak_rss_bytes=4 * 1024**3)
    assert alloc.evaluate_expansion(hold_rss, [1.0], [1.0]).action == "HOLD"

    prune_ret = ExpansionMetrics(2.0, 0.25, 0.0, 100.0, 100.0, peak_rss_bytes=1024**3)
    assert alloc.evaluate_expansion(prune_ret, [1.0], [1.0]).action == "PRUNE"


def test_progressive_unfreeze_parity_and_refreeze():
    q = torch.randint(-100, 100, (8, 8), dtype=torch.int8)
    scale = torch.tensor(0.05, dtype=torch.float32)
    fp = dequantize_int8_buffer(q, scale)
    assert verify_dequant_parity(q, scale, fp).passed

    mgr = ProgressiveUnfreezeManager(max_concurrent_unfrozen_blocks=2)
    param, rep = mgr.unfreeze_block("b0", q, scale)
    assert rep.passed
    with torch.no_grad():
        param.add_(0.01)
    assert mgr.forgetting_penalty().item() > 0.0

    q_out, s_out, status = mgr.refreeze_block("b0", retention_ce_delta=0.02)
    assert status == "REFROZEN"
    assert q_out.dtype == torch.int8
    assert s_out.dtype == torch.float32


def test_hardened_checkpoint_sync_immutability_cas_and_guards(tmp_path):
    adapter = LocalFixtureStorageAdapter(tmp_path / "sync")
    sync = IncrementalCheckpointSync(adapter, live_promotion_enabled=True)

    w0 = torch.tensor([1.0, 2.0, 3.0])
    sync.init_base_checkpoint("v0.0.0", {"w": w0})

    # Immutability: cannot overwrite existing version
    with pytest.raises(ImmutableVersionError):
        sync.init_base_checkpoint("v0.0.0", {"w": w0})

    # Path traversal rejected
    with pytest.raises(ValueError, match="Path traversal"):
        adapter.read_bytes("../secret")

    # Save delta with optimizer & RNG state
    opt_state = {"step": 1, "lr": 1e-3}
    rng = capture_rng_state()
    sync.save_delta_checkpoint(
        version="v0.0.1",
        parent_version="v0.0.0",
        modified_tensors={"w": torch.tensor([1.5, 2.5, 3.5])},
        optimizer_state=opt_state,
        rng_state=rng,
        training_step=1,
        scientific_acceptance=True,
        acceptance_receipt_id="rcpt-001",
    )

    restored = sync.restore_training_state("v0.0.1")
    assert restored["optimizer_state"] == opt_state
    assert "torch_cpu" in restored["rng_state"]

    # Unauthorized promoter rejected
    with pytest.raises(UnauthorizedPromotionError):
        sync.promote_candidate("v0.0.1", expected_active_version="v0.0.0", promoter="unknown")

    # CAS conflict rejected
    with pytest.raises(CASConflictError):
        sync.promote_candidate("v0.0.1", expected_active_version="v9.9.9", promoter="frontier-coordinator")

    # Valid CAS promotion succeeds
    promoted = sync.promote_candidate("v0.0.1", expected_active_version="v0.0.0", promoter="frontier-coordinator")
    assert promoted.version == "v0.0.1"
    assert sync.get_active_version()["active_version"] == "v0.0.1"


def test_corrupted_manifest_and_cyclic_history_guards(tmp_path):
    adapter = LocalFixtureStorageAdapter(tmp_path / "corrupt")
    sync = IncrementalCheckpointSync(adapter)

    adapter.write_immutable_bytes("versions/v0.0.0/manifest.json", b"{not-json")
    with pytest.raises(CorruptedManifestError):
        sync.load_manifest("v0.0.0")

    # Cyclic parent reference
    m1 = '{"version":"v1","parent_version":"v2","parent_sha256":"","delta_sha256":"","reconstructed_sha256":"","modified_keys":[],"expanded_keys":[],"optimizer_keys":[]}'
    m2 = '{"version":"v2","parent_version":"v1","parent_sha256":"","delta_sha256":"","reconstructed_sha256":"","modified_keys":[],"expanded_keys":[],"optimizer_keys":[]}'
    adapter.write_immutable_bytes("versions/v1/manifest.json", m1.encode())
    adapter.write_immutable_bytes("versions/v2/manifest.json", m2.encode())
    with pytest.raises(CyclicCheckpointError):
        sync.reconstruct_checkpoint("v1")


def test_hardened_native_coordinator_real_forward_backward(tmp_path):
    hyps = discover_native_hypotheses(cycle_n=1)
    assert len(hyps) == 3

    model_tensors = {
        "block.0.weight_q": torch.randint(-64, 64, (16, 16), dtype=torch.int8),
        "block.0.weight_scale": torch.tensor(0.02, dtype=torch.float32),
    }
    x = torch.randn(4, 16)
    y = torch.randn(4, 16)

    res = run_native_coordination_step(
        work_dir=tmp_path,
        parent_sha256="deadbeef",
        model_tensors=model_tensors,
        batch_inputs=x,
        batch_targets=y,
        live_promotion_enabled=False,
    )
    assert res["parity_passed"] is True
    assert res["grad_norm"] > 0.0
    assert res["live_promotion_enabled"] is False
