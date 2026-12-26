"""Unit and integration tests for Vincent AI V7 1B+ full-network engine."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from vincent.neural_fusion.vincent_native.architecture import (
    CHECKPOINT_SCHEMA,
    VincentNativeLM,
)
from vincent.optimization_engine.databricks_storage import DatabricksVolumeStorageClient
from vincent.optimization_engine.v7_one_billion import (
    V7_BASE_SEMANTIC_PARAMS,
    V7_DEFAULT_D_FF,
    V7_DEFAULT_D_REASON,
    V7_DEFAULT_NUM_BLOCKS,
    V7_TARGET_MIN_PARAMS,
    AdafactorFactoredOptimizer,
    SingleWriterLease,
    V7CheckpointManager,
    V7RetentionProtector,
    build_v7_one_billion_model,
    compute_v7_added_param_count,
    detect_cpu_profile,
    run_v7_full_network_step,
)


def _tiny_vincent_model() -> VincentNativeLM:
    spec_a = {
        "repo": "peer/a",
        "slot_id": "peer/a::L0P0",
        "revision": "rev1",
        "kind": "swiglu_expert",
        "in_dim": 16,
        "mid_dim": 24,
        "out_dim": 16,
    }
    spec_b = {
        "repo": "peer/b",
        "slot_id": "peer/b::L0P1",
        "revision": "rev1",
        "kind": "matrix_proj",
        "in_dim": 16,
        "mid_dim": 16,
        "out_dim": 16,
    }
    cfg = {
        "schema": CHECKPOINT_SCHEMA,
        "source_backbone": None,
        "vocab_size": 64,
        "d_model": 16,
        "num_heads": 4,
        "kv_latent_dim": 8,
        "max_seq_len": 32,
        "use_int8_peer_weights": True,
        "layer_peer_specs": [[spec_a, spec_b]],
        "peer_ids": ["peer/a::L0P0", "peer/b::L0P1"],
    }
    model = VincentNativeLM(cfg)
    with torch.no_grad():
        for _, p in model.iter_peers():
            if p.kind == "swiglu_expert":
                p.gate_q.random_(-50, 50)
                p.gate_scale.fill_(0.01)
                p.up_q.random_(-50, 50)
                p.up_scale.fill_(0.01)
                p.down_q.random_(-50, 50)
                p.down_scale.fill_(0.01)
            else:
                p.weight_q.random_(-50, 50)
                p.weight_scale.fill_(0.01)
    return model


def test_exact_1b_parameter_count_formula() -> None:
    added = compute_v7_added_param_count(
        d_model=128,
        d_reason=V7_DEFAULT_D_REASON,
        d_ff=V7_DEFAULT_D_FF,
        num_blocks=V7_DEFAULT_NUM_BLOCKS,
    )
    total = V7_BASE_SEMANTIC_PARAMS + added
    assert added > 382_573_557
    assert total >= V7_TARGET_MIN_PARAMS
    assert total == 1_020_640_923


def test_zero_gate_parity_and_dequant_promotion() -> None:
    torch.manual_seed(0)
    base = _tiny_vincent_model()
    sample = torch.tensor([[1, 2, 3, 4, 5, 6]], dtype=torch.long)
    v7, report = build_v7_one_billion_model(
        base,
        d_reason=32,
        d_ff=64,
        num_blocks=3,
        sample_ids=sample,
    )
    assert report["dequant_parity"]["passed"]
    assert report["dequant_parity"]["max_abs_err"] == 0.0
    assert report["expansion_parity"]["passed"]
    assert report["expansion_parity"]["max_abs_err"] == 0.0
    assert report["parameter_audit"]["frozen_semantic_params"] == 0
    assert report["parameter_audit"]["full_network_trainable"] is True
    assert report["promotion"]["converted_tensors"] == 4


def test_full_network_two_steps_reach_100pct_params() -> None:
    torch.manual_seed(1)
    base = _tiny_vincent_model()
    train_rows = [[1, 2, 3, 4, 5, 6, 7, 8], [2, 3, 4, 5, 6, 7, 8, 9]]
    ret_rows = [[3, 4, 5, 6, 7, 8]]
    v7, report = build_v7_one_billion_model(
        base,
        d_reason=32,
        d_ff=64,
        num_blocks=2,
        sample_ids=torch.tensor([train_rows[0]], dtype=torch.long),
    )
    protector = V7RetentionProtector()
    protector.capture_references(v7, ret_rows)
    opt = AdafactorFactoredOptimizer(v7.parameters(), lr=1e-3)

    # Step 1 updates residual_scale from 0 -> nonzero and updates all base weights.
    rec1 = run_v7_full_network_step(
        v7, opt, train_rows, ret_rows=ret_rows, protector=protector, micro_steps=2
    )
    assert rec1["step_completed"] is True
    assert rec1["tensors_changed"] > 0

    # Step 2 flows nonzero gradients into 100% of base + V7 expansion tensors.
    rec2 = run_v7_full_network_step(
        v7, opt, train_rows, ret_rows=ret_rows, protector=protector, cursor=rec1["cursor_after"], micro_steps=2
    )
    assert rec2["step_completed"] is True
    assert rec2["tensors_with_nonzero_grad"] == rec2["total_tensors"]
    assert rec2["tensors_changed"] == rec2["total_tensors"]
    assert rec2["params_changed"] == report["parameter_audit"]["total_semantic_params"]


def test_adafactor_state_save_restore_and_compression() -> None:
    torch.manual_seed(2)
    layer = torch.nn.Linear(256, 256, bias=False)
    opt = AdafactorFactoredOptimizer([layer.weight], lr=1e-3)
    # Factored state = (256 + 256) * 4 = 2048 B vs 256*256*8 = 524288 B (256x smaller).
    assert opt.estimate_state_bytes() == 2048
    x = torch.randn(2, 256)
    loss = layer(x).pow(2).mean()
    loss.backward()
    opt.step()
    sd = opt.state_dict()
    opt2 = AdafactorFactoredOptimizer([layer.weight], lr=1e-3)
    opt2.load_state_dict(sd)
    assert opt2.step_count == 1
    assert torch.equal(opt.state[0]["r"], opt2.state[0]["r"])


def test_checkpoint_corruption_triggers_rollback(tmp_path: Path) -> None:
    mgr = V7CheckpointManager(tmp_path / "ckpt")
    good_opt = {"lr": 1e-4, "beta2_decay": -0.8, "eps": 1e-30, "weight_decay": 0.0, "clip_threshold": 1.0, "step_count": 1, "state": {}}
    bad_opt = dict(good_opt, step_count=2)
    mgr.save_state_snapshot("v1", optimizer_state=good_opt, training_cursor=1, step_count=1, model_version="m1", parameter_audit={}, metrics={}, mark_good=True)
    mgr.save_state_snapshot("v2", optimizer_state=bad_opt, training_cursor=2, step_count=2, model_version="m1", parameter_audit={}, metrics={}, mark_good=False)
    # Corrupt latest version file.
    (mgr.versions_dir / "v2" / "optimizer_state.pt").write_bytes(b"corrupted")
    recovered = mgr.load_with_rollback()
    assert recovered["rolled_back"] is True
    assert recovered["version_id"] == "v1"
    assert recovered["manifest"]["step_count"] == 1


def test_single_writer_lease_blocks_concurrent_writer(tmp_path: Path) -> None:
    lp = tmp_path / "lease.json"
    w1 = SingleWriterLease(lp, owner_id="gh-1", ttl_seconds=600)
    w2 = SingleWriterLease(lp, owner_id="db-2", ttl_seconds=600)
    w1.acquire(now=1000.0)
    with pytest.raises(RuntimeError, match="Single-writer lease held"):
        w2.acquire(now=1100.0)
    # Expired lease can be reclaimed safely.
    w2.acquire(now=2000.0)
    w2.release()
    assert not lp.exists()


def test_protected_volume_paths_remain_immutable(tmp_path: Path) -> None:
    client = DatabricksVolumeStorageClient("https://example.invalid", "tok", "test")
    f = tmp_path / "x.json"
    f.write_text("{}", encoding="utf-8")
    for p in (
        "/Volumes/workspace/default/vincent_checkpoint_sync/candidate-four-source-pr146-cbecca1/x.json",
        "/Volumes/workspace/default/vincent_checkpoint_sync/_staging/x.json",
        "/Volumes/workspace/default/vincent_checkpoint_sync/verification/x.json",
    ):
        with pytest.raises(PermissionError):
            client.upload_file(f, p)


def test_detect_cpu_profile_returns_valid_fields() -> None:
    prof = detect_cpu_profile()
    assert prof["logical_cpus"] >= 1
    assert prof["recommended_dtype"] in ("float32", "bfloat16")
