"""Adversarial concurrency, authorization, reconstruction, and native-training tests."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from vincent.checkpoint_sync import (
    AcceptanceReceipt,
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


def test_authorization_and_stale_parent_rejection(tmp_path):
    adapter = LocalFixtureStorageAdapter(tmp_path / "auth")
    sync = IncrementalCheckpointSync(adapter, live_promotion_enabled=True)
    key = b"test-signing-key"

    with pytest.raises(UnauthorizedPromotionError):
        sync.init_base_checkpoint("v0.0.0", {"w": torch.tensor([1.0])}, author_agent="rogue")

    m0 = sync.init_base_checkpoint("v0.0.0", {"w": torch.tensor([1.0])}, author_agent="frontier-coordinator")
    m1 = sync.save_delta_checkpoint(
        version="v0.0.1",
        parent_version="v0.0.0",
        modified_tensors={"w": torch.tensor([2.0])},
        scientific_acceptance=True,
        acceptance_receipt_id="rcpt-1",
    )
    rcpt1 = AcceptanceReceipt.create(
        receipt_id="rcpt-1",
        candidate_version="v0.0.1",
        candidate_reconstructed_sha256=m1.reconstructed_sha256,
        parent_version="v0.0.0",
        parent_sha256=m0.reconstructed_sha256,
        heldout_gain_pp=1.5,
        retention_ce_delta=0.01,
        signing_key=key,
    )

    # Tampered receipt rejected
    bad_rcpt = AcceptanceReceipt.create(
        receipt_id="rcpt-1",
        candidate_version="v0.0.1",
        candidate_reconstructed_sha256="deadbeef",
        parent_version="v0.0.0",
        parent_sha256=m0.reconstructed_sha256,
        heldout_gain_pp=1.5,
        retention_ce_delta=0.01,
        signing_key=key,
    )
    with pytest.raises(UnauthorizedPromotionError, match="hash binding"):
        sync.promote_candidate(
            "v0.0.1", expected_active_version="v0.0.0", promoter="frontier-coordinator",
            receipt=bad_rcpt, signing_key=key,
        )

    # Valid promotion succeeds
    promoted = sync.promote_candidate(
        "v0.0.1", expected_active_version="v0.0.0", promoter="frontier-coordinator",
        receipt=rcpt1, signing_key=key,
    )
    assert promoted.status == "PROMOTED"

    # Stale-parent promotion rejected (v0.0.2 has parent v0.0.0, but active is v0.0.1)
    sync.save_delta_checkpoint(
        version="v0.0.2",
        parent_version="v0.0.0",
        modified_tensors={"w": torch.tensor([3.0])},
        scientific_acceptance=True,
        acceptance_receipt_id="rcpt-2",
    )
    with pytest.raises(CASConflictError, match="Stale-parent"):
        sync.promote_candidate(
            "v0.0.2", expected_active_version="v0.0.1", promoter="frontier-coordinator",
            receipt=rcpt1, signing_key=key,
        )


def test_corrupted_manifest_and_cycle_guards(tmp_path):
    adapter = LocalFixtureStorageAdapter(tmp_path / "guards")
    sync = IncrementalCheckpointSync(adapter)

    adapter.write_immutable_bytes("versions/v0.0.0/manifest.json", b"{corrupt")
    with pytest.raises(CorruptedManifestError):
        sync.load_manifest("v0.0.0")

    m1 = '{"version":"v1","parent_version":"v2","parent_sha256":"","delta_sha256":"","reconstructed_sha256":"","modified_keys":[],"expanded_keys":[],"optimizer_keys":[]}'
    m2 = '{"version":"v2","parent_version":"v1","parent_sha256":"","delta_sha256":"","reconstructed_sha256":"","modified_keys":[],"expanded_keys":[],"optimizer_keys":[]}'
    adapter.write_immutable_bytes("versions/v1/manifest.json", m1.encode())
    adapter.write_immutable_bytes("versions/v2/manifest.json", m2.encode())
    with pytest.raises(CyclicCheckpointError):
        sync.reconstruct_checkpoint("v1")


def test_native_model_forward_backward_and_resume(tmp_path):
    base_model = nn.Linear(16, 16, bias=False)
    model_tensors = {
        "block.0.weight_q": torch.randint(-64, 64, (16, 16), dtype=torch.int8),
        "block.0.weight_scale": torch.tensor(0.02, dtype=torch.float32),
    }
    train_batches = [(torch.randn(4, 16), torch.randint(0, 16, (4,))) for _ in range(2)]
    heldout_batches = [(torch.randn(4, 16), torch.randint(0, 16, (4,)))]
    retention_batches = [(torch.randn(4, 16), torch.randint(0, 16, (4,)))]

    res1 = run_native_coordination_step(
        work_dir=tmp_path,
        parent_sha256="a" * 64,
        base_model=base_model,
        model_tensors=model_tensors,
        train_batches=train_batches,
        heldout_batches=heldout_batches,
        retention_batches=retention_batches,
        live_promotion_enabled=False,
        fixture_mode=True,
    )
    assert res1["parity_passed"] is True
    assert res1["grad_norm"] > 0.0
    assert res1["training_step"] == 1
    assert res1["live_promotion_enabled"] is False
    assert res1["execution_mode"] == "synthetic_fixture"
    assert res1["scientific_acceptance"] is False
    assert "heldout_accuracy_gain_pp" in res1
    assert "retention_ce_delta" in res1

    # Resume from v0.0.1 and verify training_step increments to 2
    res2 = run_native_coordination_step(
        work_dir=tmp_path,
        parent_sha256="a" * 64,
        base_model=base_model,
        model_tensors=model_tensors,
        train_batches=train_batches,
        heldout_batches=heldout_batches,
        retention_batches=retention_batches,
        resume_from_version="v0.0.1",
        live_promotion_enabled=False,
        fixture_mode=True,
    )
    assert res2["training_step"] == 2
    assert res2["candidate_version"] == "v0.0.2"

    # Evidence-driven discovery responds to retention regression
    hyps = discover_native_hypotheses(2, recent_metrics={"retention_ce_delta": 0.08, "grad_norm": 0.9})
    assert any(h["mechanism"] == "retention_aware_anchor_sweep" for h in hyps)


def test_sole_writer_lease_isolation_and_release(tmp_path):
    adapter = LocalFixtureStorageAdapter(tmp_path / "lease")
    sync = IncrementalCheckpointSync(adapter)

    lease = sync.acquire_writer_lease("frontier-coordinator", ttl_sec=60.0)
    assert lease["owner_id"] == "frontier-coordinator"

    with pytest.raises(CASConflictError, match="Sole-writer lease"):
        sync.acquire_writer_lease("competing-writer", ttl_sec=60.0)

    with pytest.raises(UnauthorizedPromotionError, match="Cannot release lease"):
        sync.release_writer_lease("competing-writer", lease_token=lease["lease_token"])

    renewed = sync.renew_writer_lease(
        "frontier-coordinator",
        lease_token=lease["lease_token"],
        fencing_generation=lease["fencing_generation"],
        ttl_sec=120.0,
    )
    assert renewed["fencing_generation"] == lease["fencing_generation"]

    sync.release_writer_lease("frontier-coordinator", lease_token=lease["lease_token"])
    lease2 = sync.acquire_writer_lease("competing-writer", ttl_sec=60.0)
    assert lease2["owner_id"] == "competing-writer"


def test_fencing_generation_expiry_and_stale_writer_rejection(tmp_path):
    adapter = LocalFixtureStorageAdapter(tmp_path / "fencing")
    sync = IncrementalCheckpointSync(adapter)
    sync.init_base_checkpoint("v0.0.0", {"w": torch.tensor([1.0])}, author_agent="frontier-coordinator")

    # Writer 1 acquires generation 1 with short TTL
    l1 = sync.acquire_writer_lease("frontier-coordinator", ttl_sec=0.01)
    assert l1["fencing_generation"] == 1
    assert len(l1["lease_token"]) == 32

    import time as _time
    _time.sleep(0.05)

    # Expired writer 1 rejected at checkpoint commit time
    with pytest.raises(UnauthorizedPromotionError, match="expired"):
        sync.save_delta_checkpoint(
            version="v0.0.1",
            parent_version="v0.0.0",
            modified_tensors={"w": torch.tensor([2.0])},
            author_agent="frontier-coordinator",
            lease_token=l1["lease_token"],
            fencing_generation=l1["fencing_generation"],
        )

    # Safe recovery: Writer 2 acquires generation 2 after expiry
    l2 = sync.acquire_writer_lease("chatgpt-coordinator", ttl_sec=60.0)
    assert l2["fencing_generation"] == 2
    assert l2["lease_token"] != l1["lease_token"]

    # Stale writer 1 rejected at commit time
    with pytest.raises(UnauthorizedPromotionError, match="Stale or mismatched"):
        sync.save_delta_checkpoint(
            version="v0.0.1",
            parent_version="v0.0.0",
            modified_tensors={"w": torch.tensor([2.0])},
            author_agent="frontier-coordinator",
            lease_token=l1["lease_token"],
            fencing_generation=l1["fencing_generation"],
        )

    # Writer 2 succeeds with generation 2
    m = sync.save_delta_checkpoint(
        version="v0.0.1",
        parent_version="v0.0.0",
        modified_tensors={"w": torch.tensor([2.0])},
        author_agent="chatgpt-coordinator",
        lease_token=l2["lease_token"],
        fencing_generation=l2["fencing_generation"],
    )
    assert m.version == "v0.0.1"



def test_gradient_pressure_alone_never_authorizes_expansion():
    from vincent.native_expansion import AdaptiveCapacityAllocator, ExpansionMetrics
    allocator = AdaptiveCapacityAllocator()
    metrics = ExpansionMetrics(
        intelligence_gain_pp=0.0,
        retention_ce_delta=0.0,
        template_acc_delta=0.0,
        cpu_tokens_per_sec=100.0,
        baseline_tokens_per_sec=100.0,
        peak_rss_bytes=1024,
    )
    decision = allocator.evaluate_expansion(metrics, bank_grad_norms=[100.0], bank_saturation=[1.0])
    assert decision.action == "HOLD"


def test_missing_isolated_rss_fails_closed_for_expansion():
    from vincent.native_expansion import AdaptiveCapacityAllocator, ExpansionMetrics
    metrics = ExpansionMetrics(2.0, 0.0, 2.0, 100.0, 100.0, 0)
    decision = AdaptiveCapacityAllocator().evaluate_expansion(metrics, [10.0], [1.0])
    assert decision.action == "HOLD"
    assert "Missing independently measured" in decision.reason



def test_native_mode_rejects_missing_authenticated_manifest(tmp_path):
    model = nn.Linear(4, 4, bias=False)
    tensors = {
        "block.0.weight_q": torch.ones((4, 4), dtype=torch.int8),
        "block.0.weight_scale": torch.tensor(0.01),
    }
    with pytest.raises(PermissionError, match="trusted manifest verifier"):
        run_native_coordination_step(
            work_dir=tmp_path,
            parent_sha256="a" * 64,
            base_model=model,
            model_tensors=tensors,
            train_batches=[],
            heldout_batches=[],
            retention_batches=[],
            fixture_mode=False,
        )



def test_adaptive_expansion_requires_prior_paired_seed_acceptance(tmp_path):
    model = nn.Linear(16, 16, bias=False)
    tensors = {
        "block.0.weight_q": torch.randint(-32, 32, (16, 16), dtype=torch.int8),
        "block.0.weight_scale": torch.tensor(0.01),
    }
    train = [(torch.randn(4, 16), torch.randint(0, 16, (4,)))]
    heldout = [(torch.randn(4, 16), torch.randint(0, 16, (4,)))]
    result = run_native_coordination_step(
        work_dir=tmp_path,
        parent_sha256="b" * 64,
        base_model=model,
        model_tensors=tensors,
        train_batches=train,
        heldout_batches=heldout,
        retention_batches=heldout,
        fixture_mode=True,
        recent_metrics={
            "scientifically_accepted": True,
            "decision": "ACCEPT",
            "seed_count": 5,
            "accuracy_gain_mean": 0.02,
            "retention_ce_delta_mean": 0.001,
            "candidate_tokens_per_sec": 100.0,
            "baseline_tokens_per_sec": 100.0,
            "candidate_peak_rss_bytes": 1024,
        },
    )
    assert result["capacity_decision"] == "EXPAND_BLOCK"
    assert result["decision"] == "CANDIDATE_ONLY"
    assert result["scientific_acceptance"] is False


def test_task_gated_fusion_and_expansion_bank_forward_backward():
    from vincent.frontier_autonomy.native_coordinator import NativeExpandableModelWrapper
    from vincent.native_expansion import ZeroInitResidualBank
    base = nn.Linear(4, 4, bias=False)
    param = nn.Parameter(torch.eye(4))
    bank = ZeroInitResidualBank(hidden_dim=4, bottleneck_dim=2, bank_id=27)
    model = NativeExpandableModelWrapper(base, param, [bank])
    inputs = torch.randn(3, 4)
    output = model(inputs)
    assert output.shape == (3, 4)
    output.square().mean().backward()
    assert model.fusion_gate.weight.grad is not None
    assert bank.up.weight.grad is not None



def test_native_coordinator_sequence_forward_backward_with_output_head(tmp_path):
    model = nn.Linear(4, 4, bias=False)
    head = nn.Linear(4, 7, bias=False)
    tensors = {
        "block.0.weight_q": torch.randint(-32, 32, (4, 4), dtype=torch.int8),
        "block.0.weight_scale": torch.tensor(0.01),
    }
    x = torch.randn(2, 3, 4)
    y = torch.randint(0, 7, (2, 3))
    result = run_native_coordination_step(
        work_dir=tmp_path,
        parent_sha256="c" * 64,
        base_model=model,
        output_head=head,
        model_tensors=tensors,
        train_batches=[(x, y)],
        heldout_batches=[(x, y)],
        retention_batches=[(x, y)],
        fixture_mode=True,
    )
    assert result["execution_mode"] == "synthetic_fixture"
    assert result["training_step"] == 1
    assert result["scientific_acceptance"] is False
