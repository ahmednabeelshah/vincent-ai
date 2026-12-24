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
    train_batches = [(torch.randn(4, 16), torch.randn(4, 16)) for _ in range(2)]
    heldout_batches = [(torch.randn(4, 16), torch.randn(4, 16))]
    retention_batches = [(torch.randn(4, 16), torch.randn(4, 16))]

    # A training call must never manufacture the checkpoint base from caller tensors.
    unseeded = LocalFixtureStorageAdapter(tmp_path / "unseeded")
    with pytest.raises(RuntimeError, match="independently verified immutable native base"):
        run_native_coordination_step(
            work_dir=tmp_path,
            parent_sha256="deadbeef",
            base_model=base_model,
            model_tensors=model_tensors,
            train_batches=train_batches,
            heldout_batches=heldout_batches,
            retention_batches=retention_batches,
            adapter=unseeded,
            live_promotion_enabled=False,
        )
    assert IncrementalCheckpointSync(unseeded).get_active_version()["active_version"] is None

    # The fixture explicitly seeds its synthetic base before exercising resume.
    adapter = LocalFixtureStorageAdapter(tmp_path / "seeded")
    IncrementalCheckpointSync(adapter).init_base_checkpoint(
        "v0.0.0",
        model_tensors,
        architecture_metadata={"hidden_dim": 16},
        author_agent="frontier-coordinator",
    )
    res1 = run_native_coordination_step(
        work_dir=tmp_path,
        parent_sha256="deadbeef",
        base_model=base_model,
        model_tensors=model_tensors,
        train_batches=train_batches,
        heldout_batches=heldout_batches,
        retention_batches=retention_batches,
        adapter=adapter,
        live_promotion_enabled=False,
    )
    assert res1["parity_passed"] is True
    assert res1["grad_norm"] > 0.0
    assert res1["training_step"] == 1
    assert res1["live_promotion_enabled"] is False

    # Resume from v0.0.1 and verify training_step increments to 2
    res2 = run_native_coordination_step(
        work_dir=tmp_path,
        parent_sha256="deadbeef",
        base_model=base_model,
        model_tensors=model_tensors,
        train_batches=train_batches,
        heldout_batches=heldout_batches,
        retention_batches=retention_batches,
        resume_from_version="v0.0.1",
        adapter=adapter,
        live_promotion_enabled=False,
    )
    assert res2["training_step"] == 2
    assert res2["candidate_version"] == "v0.0.2"

    # Evidence-driven discovery responds to retention regression
    hyps = discover_native_hypotheses(2, recent_metrics={"retention_ce_delta": 0.08, "grad_norm": 0.9})
    assert any(h["mechanism"] == "anchor_retention_regularization_sweep" for h in hyps)
