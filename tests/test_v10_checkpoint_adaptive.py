"""V10 regression tests: legacy/expanded checkpoint loading + adaptive utilization."""
from __future__ import annotations

from pathlib import Path

import pytest
import torch

from tests.test_v7_one_billion import _tiny_vincent_model
from vincent.neural_fusion.expanded_fusion import PeerBlockBank
from vincent.neural_fusion.vincent_native.architecture import (
    HeterogeneousPeerBranch,
    load_vincent_checkpoint,
    remap_legacy_checkpoint_keys,
    save_vincent_checkpoint,
)
from vincent.neural_fusion.vincent_native.tokenizer import VincentNeutralTokenizer
from vincent.optimization_engine.v9_autonomous_intelligence import plan_adaptive_utilization


def test_remap_legacy_peerblockbank_layout_loads_strict() -> None:
    model = _tiny_vincent_model()
    state = dict(model.state_dict())
    legacy = {}
    for key, tensor in state.items():
        if ".peers." in key:
            head, rest = key.split(".peers.", 1)
            idx, tail = rest.split(".", 1)
            legacy[f"{head}.peers.{idx}.base.{tail}"] = tensor
        elif key == "final_norm.weight":
            legacy["norm.weight"] = tensor
        else:
            legacy[key] = tensor
    legacy["layers.0.peers.0.gains"] = torch.zeros(1)
    legacy["layers.0.gains"] = torch.zeros(2)

    remapped = remap_legacy_checkpoint_keys(legacy, model.state_dict().keys())
    assert set(remapped) == set(state)
    model.load_state_dict(remapped, strict=True)


def test_remap_nonzero_gains_not_silently_dropped() -> None:
    state = {"layers.0.peers.0.gains": torch.tensor([0.5])}
    remapped = remap_legacy_checkpoint_keys(state, {"layers.0.peers.0.branch_scale"})
    assert "layers.0.peers.0.gains" in remapped


def test_expanded_checkpoint_round_trip_via_load_vincent_checkpoint(tmp_path: Path) -> None:
    model = _tiny_vincent_model()
    layer = model.layers[0]
    base = layer.peers[0]
    block_spec = {
        "repo": base.repo,
        "slot_id": base.slot_id,
        "revision": base.revision,
        "kind": "swiglu_expert",
        "block_id": "blk-0",
        "in_dim": 16,
        "mid_dim": 24,
        "out_dim": 16,
    }
    block = HeterogeneousPeerBranch(block_spec, model.d_model, use_int8=True)
    with torch.no_grad():
        block.gate_q.random_(-50, 50)
        block.gate_scale.fill_(0.01)
        block.up_q.random_(-50, 50)
        block.up_scale.fill_(0.01)
        block.down_q.random_(-50, 50)
        block.down_scale.fill_(0.01)
    bank = PeerBlockBank(base, [block])
    with torch.no_grad():
        bank.gains.fill_(0.125)
    layer.peers[0] = bank
    model.config["peer_expansion"] = {base.slot_id: [block_spec]}

    ids = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
    model.eval()
    with torch.inference_mode():
        before = model(ids)["logits"].clone()

    out = tmp_path / "expanded_ckpt"
    save_vincent_checkpoint(model, VincentNeutralTokenizer([]), out)
    restored, _, _ = load_vincent_checkpoint(out)
    restored.eval()
    with torch.inference_mode():
        after = restored(ids)["logits"]
    assert torch.equal(before, after)
    assert isinstance(restored.layers[0].peers[0], PeerBlockBank)


def test_batched_candidate_scoring_matches_sequential() -> None:
    from tests.test_v8_self_improving import _TinyTokenizer
    from vincent.optimization_engine.v7_one_billion import build_v7_one_billion_model
    from vincent.optimization_engine.v8_self_improving import (
        HypothesisCandidate,
        NativeHypothesisEngine,
    )

    torch.manual_seed(5)
    base = _tiny_vincent_model()
    v7, _ = build_v7_one_billion_model(base, d_reason=32, d_ff=64, num_blocks=2)
    engine = NativeHypothesisEngine(v7, _TinyTokenizer())
    cands = [
        HypothesisCandidate(f"H{i}", 1e-6 * (i + 1), 8.0, 16.0, 0.25, 2, "test")
        for i in range(4)
    ]
    sequential = [engine.score_hypothesis("STATE goal=zero_forget", c) for c in cands]
    batched = engine.score_hypotheses_batched("STATE goal=zero_forget", cands)
    for seq, bat in zip(sequential, batched):
        assert abs(seq - bat) < 1e-4


def test_adaptive_utilization_planner() -> None:
    first = plan_adaptive_utilization(remaining_seconds=780, measured_cycle_seconds=None)
    assert first["run"] is True and first["steps_per_cycle"] == 2

    full = plan_adaptive_utilization(remaining_seconds=700, measured_cycle_seconds=300)
    assert full["run"] is True and full["max_candidates_score"] == 8

    shrunk = plan_adaptive_utilization(remaining_seconds=260, measured_cycle_seconds=300)
    assert shrunk["run"] is True and shrunk["steps_per_cycle"] == 1

    stop = plan_adaptive_utilization(remaining_seconds=90, measured_cycle_seconds=300)
    assert stop["run"] is False

    reserve = plan_adaptive_utilization(remaining_seconds=50, measured_cycle_seconds=10)
    assert reserve["run"] is False
