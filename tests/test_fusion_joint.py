from tests.gptoss_stack import require_gptoss_stack

require_gptoss_stack()

import math

import pytest
import torch

from vincent.fusion.adapters import FusionMember
from vincent.fusion.experiments import run_cpu_experiments
from vincent.fusion.joint import (InterferenceMonitor, JointConfig, count_parameters, evaluate, fused_fn, joint_train,
                                  lm_fn, measure_flops, pcgrad)
from vincent.fusion.modules import BridgeSpec, FusedModel, FusionSpec, TransplantSpec
from vincent.fusion.tasks import (char_tokenizer, chunk_tokenizer, make_tiny_gptoss, make_tiny_qwen3, task_split,
                                  train_lm)


@pytest.fixture(scope="module")
def setup():
    ta, tb = char_tokenizer(), chunk_tokenizer()
    sp = task_split(0, n_add_train=200, n_add_test=40, n_rev_train=200, n_rev_test=40)
    dense = make_tiny_qwen3(len(ta), hidden=48, layers=2, seed=0)
    moe = make_tiny_gptoss(len(tb), hidden=32, layers=2, experts=4, seed=1)
    moe.train()
    train_lm(lambda b: moe(b.ids).logits, moe.parameters(), tb, sp["rev"]["train"], 60, lr=1e-2, batch_size=32)
    members = {"dense": FusionMember("dense", dense.eval(), ta), "moe": FusionMember("moe", moe.eval(), tb)}
    return members, sp


def test_pcgrad_projection():
    g1, g2 = torch.tensor([1.0, 0.0]), torch.tensor([-1.0, 1.0])
    out, conflicted = pcgrad(g1, g2)
    assert conflicted
    p1 = g1 - (g1 @ g2) / (g2 @ g2) * g2
    p2 = g2 - (g1 @ g2) / (g1 @ g1) * g1
    torch.testing.assert_close(out, p1 + p2)
    assert float(p1 @ g2) == pytest.approx(0.0, abs=1e-6) and float(p2 @ g1) == pytest.approx(0.0, abs=1e-6)
    same, c2 = pcgrad(g1, g1)
    assert not c2 and torch.equal(same, 2 * g1)


@pytest.mark.parametrize("mitigation", ["none", "pcgrad", "freeze_sources", "gate_l2"])
def test_joint_training_stable_with_gradient_flow(mitigation, setup):
    members, sp = setup
    spec = FusionSpec("moe", bridges=[BridgeSpec(0, "dense", 0), BridgeSpec(1, "dense", 1)])
    fused = FusedModel(members, spec)
    fn = fused_fn(fused)
    before = {n: p.detach().clone() for n, p in fused.named_parameters()}
    tr = joint_train(fn, fused.parameter_groups(), {t: sp[t]["train"] for t in ("add", "rev")},
                     JointConfig(steps=6, lr=1e-3, fusion_lr=1e-2, mitigation=mitigation, gate_l2=0.1,
                                 conflict_every=2, log_every=1, eval_every=0, batch_per_task=16))
    s = tr["summary"]
    assert s["nonfinite_steps"] == 0
    assert all(math.isfinite(r["loss_add"]) and math.isfinite(r["loss_rev"]) for r in tr["log"])
    assert len(tr["gradient_cosines"]) >= 3 and all(-1 <= c["cos_all"] <= 1 for c in tr["gradient_cosines"])
    changed = {n for n, p in fused.named_parameters() if not torch.equal(p, before[n])}
    if mitigation == "freeze_sources":
        assert tr["trainable_groups"] == ["fusion"]
        assert all(n.startswith("bridges.") for n in changed) and changed
    else:
        assert s["max_group_grad_norm_seen"]["donor"] > 0 and s["max_group_grad_norm_seen"]["receiver"] > 0
        assert s["max_group_grad_norm_seen"]["fusion"] > 0
        assert any(n.startswith("donors.") for n in changed) and any(n.startswith("receiver.") for n in changed)
    if mitigation == "pcgrad":
        assert s["pcgrad_projections"] >= 0 and len(tr["gradient_cosines"]) == 6
    assert all(p.requires_grad for p in fused.parameters())


def test_drifting_gates_detected_as_interference(setup):
    members, sp = setup
    fused = FusedModel(members, FusionSpec("moe", bridges=[BridgeSpec(0, "dense", 1), BridgeSpec(1, "dense", 1)])).eval()
    fn = fused_fn(fused)
    probe = sp["rev"]["test"]
    ref = {"rev": evaluate(fn, probe)}
    mon = InterferenceMonitor(ref)
    assert not mon.check({"rev": evaluate(fn, probe)})["any_interference"]
    with torch.no_grad():
        for b in fused.bridges.values():
            b.gate.fill_(math.atanh(0.95))
    rep = mon.check({"rev": evaluate(fn, probe)})
    assert rep["any_interference"] and rep["per_task"]["rev"]["loss_change"] > 0


def test_overhead_measurement(setup):
    members, sp = setup
    fused = FusedModel(members, FusionSpec("moe", bridges=[BridgeSpec(1, "dense", 1)],
                                           transplants=[TransplantSpec(0, "dense", [1])]))
    texts = sp["add"]["test"][:4]
    impl_before = members["moe"].model.config._experts_implementation
    f_recv = measure_flops(members["moe"].model, lambda: lm_fn(members["moe"].model, members["moe"].tokenizer)(texts))
    f_fused = measure_flops(fused, lambda: fused_fn(fused)(texts))
    f_donor = measure_flops(members["dense"].model, lambda: lm_fn(members["dense"].model, members["dense"].tokenizer)(texts))
    assert f_fused > f_recv + f_donor * 0.9 > 0
    assert count_parameters(fused) > count_parameters(members["moe"].model) + count_parameters(members["dense"].model)
    # the experts implementation switched to eager for counting is restored afterwards
    assert members["moe"].model.config._experts_implementation == impl_before


def test_quick_experiment_writes_results(tmp_path):
    out = tmp_path / "fusion.json"
    r = run_cpu_experiments(out_path=out, quick=True)
    assert out.exists()
    assert "Not a full-scale result and not a GPU result" in r["disclaimer"]
    assert r["compatibility"]["tiny_dense_vs_moe"]["averaging_refused"]
    assert all(v["identical_to_receiver_at_init"] for v in r["fused"].values())
    assert all(v["training"]["summary"]["nonfinite_steps"] == 0 for v in r["fused"].values())
    assert r["checkpoint_roundtrip"]["bit_exact_state_dict"] and r["checkpoint_roundtrip"]["bit_exact_logits"]
    assert r["extensibility"]["bridge_transplant_interleave_identical_at_init"]
    assert r["adversarial_gate_drift"]["gates_drifted_to_0.95"]["rev"]["loss"] > r["adversarial_gate_drift"]["gates_zero"]["rev"]["loss"]
    assert {"moe_alone_multitask_lr1e-3", "param_matched_moe_scratch_multitask",
            "ensemble_reference_oracle_routing"} <= set(r["baselines"])
