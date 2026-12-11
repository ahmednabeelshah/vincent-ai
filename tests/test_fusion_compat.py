from tests.gptoss_stack import require_gptoss_stack

require_gptoss_stack()

import copy

import pytest
import torch

from vincent.fusion import compat
from vincent.fusion.adapters import FusionMember
from vincent.fusion.compat import IncompatibleMergeError, analyze_compatibility
from vincent.fusion.tasks import char_tokenizer, chunk_tokenizer, make_tiny_gptoss, make_tiny_qwen3
from vincent.fusion.tokenization import VocabTokenizer


def _dense(seed=0, hidden=48):
    tok = char_tokenizer()
    return FusionMember("dense", make_tiny_qwen3(len(tok), hidden=hidden, layers=2, seed=seed).eval(), tok)


def _moe(seed=1, tok=None):
    tok = tok or chunk_tokenizer()
    return FusionMember("moe", make_tiny_gptoss(len(tok), hidden=32, layers=2, experts=4, seed=seed).eval(), tok)


def test_cross_architecture_averaging_refused_with_reasons():
    d, m = _dense(), _moe()
    rep = analyze_compatibility(d, m)
    for meth in ("weight_averaging", "task_arithmetic", "permutation_aligned_merge"):
        assert not rep.allowed(meth)
    reasons = " | ".join(rep.reasons("weight_averaging"))
    for key in ("family", "hidden_size", "tokenizer", "positional_scheme", "mlp_structure", "state_dict_shapes",
                "attention_features", "norm_scheme"):
        assert key in reasons, key
    with pytest.raises(IncompatibleMergeError, match="weight_averaging refused"):
        compat.average_state_dicts(d.model.state_dict(), m.model.state_dict(), rep)
    with pytest.raises(IncompatibleMergeError):
        compat.merge_members(d, m)
    with pytest.raises(IncompatibleMergeError):
        compat.task_arithmetic(d.model.state_dict(), [m.model.state_dict()], [rep], [1.0])
    # learned-projection methods remain available
    assert rep.allowed("hidden_state_bridge") and rep.allowed("expert_transplant") and rep.allowed("layer_interleave")


def test_full_scale_pair_rejected():
    r = compat.analyze_full_scale()
    meths = r["report"]["methods"]
    assert not meths["weight_averaging"]["allowed"] and not meths["task_arithmetic"]["allowed"]
    checks = {c["name"]: c for c in r["report"]["checks"]}
    assert "5120 vs 2880" in checks["hidden_size"]["detail"]
    assert "151936" in checks["tokenizer"]["detail"] and "201088" in checks["tokenizer"]["detail"]
    assert "yarn" in checks["positional_scheme"]["detail"]
    assert not checks["attention_features"]["ok"] and not checks["norm_scheme"]["ok"]
    assert r["shared_names_with_identical_shape"] == 0
    assert 32.5e9 < r["params_a"] < 33.0e9 and 20.8e9 < r["params_b"] < 21.0e9
    assert meths["expert_transplant"]["allowed"]


def test_same_shapes_but_different_tokenizer_refused():
    a = _moe(seed=1)
    other_tok = VocabTokenizer(list(reversed(chunk_tokenizer().tokens[2:])))   # same size, different ids
    b = FusionMember("b", copy.deepcopy(a.model), other_tok)
    rep = analyze_compatibility(a, b)
    assert not rep.allowed("weight_averaging")
    assert any("tokenizer" in r for r in rep.reasons("weight_averaging"))


def test_same_family_different_shapes_refused():
    rep = analyze_compatibility(_dense(hidden=48), _dense(hidden=64))
    assert not rep.allowed("weight_averaging")
    assert any("hidden_size" in r for r in rep.reasons("weight_averaging"))


def test_same_arch_allowed_and_task_arithmetic_needs_common_base():
    a = _moe(seed=1)
    b = FusionMember("b", copy.deepcopy(a.model), a.tokenizer)
    rep = analyze_compatibility(a, b)
    assert rep.allowed("weight_averaging") and rep.allowed("permutation_aligned_merge")
    assert not rep.allowed("task_arithmetic")
    rep2 = analyze_compatibility(a, b, common_base=True)
    assert rep2.allowed("task_arithmetic")
    assert "expert order" in rep.reasons("permutation_aligned_merge")[0]


def test_expert_permutation_is_function_preserving_and_recovered():
    a = _moe(seed=1)
    n = 2
    sd = a.model.state_dict()
    perm_sd = compat.permute_moe_experts(sd, n, torch.Generator().manual_seed(5))
    b = copy.deepcopy(a.model)
    b.load_state_dict(perm_sd)
    ids = torch.randint(0, len(a.tokenizer), (3, 10))
    with torch.no_grad():
        torch.testing.assert_close(a.model(ids).logits, b(ids).logits, atol=1e-5, rtol=0)
    naive_diff = max((sd[k] - perm_sd[k]).abs().max().item() for k in sd)
    assert naive_diff > 0
    aligned, info = compat.align_moe_experts(sd, perm_sd, n)
    for k in sd:
        assert torch.equal(sd[k], aligned[k]), k
    merged, rep, _ = compat.merge_members(a, FusionMember("b", b, a.tokenizer))
    for k in sd:
        torch.testing.assert_close(merged[k], sd[k])


def test_expert_alignment_with_unit_permutation_and_noise():
    a = _moe(seed=2)
    sd = a.model.state_dict()
    g = torch.Generator().manual_seed(0)
    p = compat.permute_moe_experts(sd, 2, g)
    # also permute hidden units inside expert 0 of layer 0 and add small noise
    pre = "model.layers.0.mlp.experts"
    I = p[f"{pre}.down_proj"].shape[1]
    up = torch.randperm(I, generator=g)
    cols = torch.stack([2 * up, 2 * up + 1], 1).reshape(-1)
    p[f"{pre}.gate_up_proj"][0] = p[f"{pre}.gate_up_proj"][0][:, cols]
    p[f"{pre}.gate_up_proj_bias"][0] = p[f"{pre}.gate_up_proj_bias"][0][cols]
    p[f"{pre}.down_proj"][0] = p[f"{pre}.down_proj"][0][up]
    noisy = {k: v + 1e-4 * torch.randn(v.shape, generator=g) for k, v in p.items()}
    aligned, _ = compat.align_moe_experts(sd, noisy, 2)
    for k in sd:
        assert (aligned[k] - sd[k]).abs().max() < 1e-3, k


def test_dense_neuron_alignment_recovers_permutation():
    d = _dense()
    sd = d.model.state_dict()
    p = {k: v.clone() for k, v in sd.items()}
    for l in range(2):
        pre = f"model.layers.{l}.mlp"
        perm = torch.randperm(p[f"{pre}.gate_proj.weight"].shape[0], generator=torch.Generator().manual_seed(l))
        p[f"{pre}.gate_proj.weight"] = p[f"{pre}.gate_proj.weight"][perm]
        p[f"{pre}.up_proj.weight"] = p[f"{pre}.up_proj.weight"][perm]
        p[f"{pre}.down_proj.weight"] = p[f"{pre}.down_proj.weight"][:, perm]
    aligned, _ = compat.align_dense_mlp_neurons(sd, p, 2)
    for k in sd:
        assert torch.equal(aligned[k], sd[k]), k
