from tests.gptoss_stack import require_gptoss_stack

require_gptoss_stack()

import math

import pytest
import torch
import transformers

from vincent.fusion.adapters import FusionMember, get_adapter
from vincent.fusion.modules import (BridgeSpec, FusedModel, FusionSpec, FusionSpecError, GatedAdditiveBridge,
                                    InterleaveSpec, ProjectionDimError, TransplantSpec, set_linear)
from vincent.fusion.tasks import char_tokenizer, chunk_tokenizer, make_tiny_gptoss, make_tiny_qwen3
from vincent.fusion.tokenization import causal_alignment, encode_batch

TEXTS = ["M47+38=75", "Rabcd|dcba", "M01+99=90", "Rhgfe|efgh"]


@pytest.fixture(scope="module")
def members():
    ta, tb = char_tokenizer(), chunk_tokenizer()
    dense = FusionMember("dense", make_tiny_qwen3(len(ta), hidden=48, layers=3, seed=0).eval(), ta)
    moe = FusionMember("moe", make_tiny_gptoss(len(tb), hidden=32, layers=2, experts=4, seed=1).eval(), tb)
    return {"dense": dense, "moe": moe}


SPECS = {
    "bridge_additive": FusionSpec("moe", bridges=[BridgeSpec(0, "dense", 1), BridgeSpec(1, "dense", 2)]),
    "bridge_xattn": FusionSpec("moe", bridges=[BridgeSpec(1, "dense", 2, "xattn")]),
    "transplant_gated": FusionSpec("moe", transplants=[TransplantSpec(0, "dense", [0, 2])]),
    "transplant_joint": FusionSpec("moe", transplants=[TransplantSpec(1, "dense", [1], mode="joint_topk")]),
    "interleave": FusionSpec("moe", interleaves=[InterleaveSpec(0, "dense", 1), InterleaveSpec(1, "dense", 2)]),
    "all": FusionSpec("moe", bridges=[BridgeSpec(1, "dense", 2)], transplants=[TransplantSpec(0, "dense", [2])],
                      interleaves=[InterleaveSpec(0, "dense", 0)]),
}


@pytest.mark.parametrize("family_model", ["qwen3", "gpt_oss", "llama"])
def test_manual_stack_matches_hf_forward(family_model, members):
    if family_model == "llama":
        torch.manual_seed(0)
        m = transformers.LlamaForCausalLM(transformers.LlamaConfig(
            vocab_size=30, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
            num_key_value_heads=2, attn_implementation="eager")).eval()
    else:
        m = members["dense" if family_model == "qwen3" else "moe"].model
    ids = torch.randint(0, 20, (2, 11))
    with torch.no_grad():
        assert torch.equal(m(ids).logits, get_adapter(m).run(m, ids))


@pytest.mark.parametrize("name", list(SPECS))
def test_fused_equals_receiver_at_init(name, members):
    fused = FusedModel(members, SPECS[name]).eval()
    inp = fused.encode(TEXTS)
    with torch.no_grad():
        assert torch.equal(fused(inp), members["moe"].model(inp.recv_ids).logits)
    # sources untouched (fusion deep-copies)
    assert all(type(l.mlp).__name__ == "GptOssMLP" for l in members["moe"].model.model.layers)


def test_joint_topk_router_unchanged_at_init_and_aux_reaches_new_rows(members):
    fused = FusedModel(members, SPECS["transplant_joint"]).eval()
    moe_layer = fused.transplant_modules()["0"]
    x = torch.randn(2, 7, 32)
    base = members["moe"].model.model.layers[1].mlp
    with torch.no_grad():
        _, ref_scores, ref_idx = base.router(x.reshape(-1, 32))
        out, w = moe_layer(x)
        ref_out, _ = base(x)
    assert torch.equal(out, ref_out) and torch.equal(w, ref_scores)
    assert float(moe_layer.last_new_usage.sum()) == 0.0
    # Router logits for new experts sit far below the top-k threshold...
    lg = moe_layer.last_router_logits
    assert lg[:, moe_layer.num_base:].max() < lg[:, :moe_layer.num_base].topk(2, -1).values.min()
    # ...yet the load-balancing loss sends gradient into the new router rows.
    with torch.no_grad():
        moe_layer.router_ext.bias.fill_(-2.0)
    moe_layer(x)
    fused.router_aux_loss().backward()
    assert moe_layer.router_ext.bias.grad.abs().sum() > 0


def test_gated_transplant_router_rows_and_gate(members):
    fused = FusedModel(members, SPECS["transplant_gated"])
    t = fused.transplant_modules()["0"]
    assert torch.count_nonzero(t.router_ext.weight) == 0 and float(t.gate.detach()) == 0.0
    inp = fused.encode(TEXTS)
    fused(inp).float().pow(2).mean().backward()
    assert t.gate.grad is not None and t.gate.grad.abs().sum() > 0


def test_gradients_reach_both_sides_once_gates_open(members):
    fused = FusedModel(members, SPECS["bridge_additive"])
    inp = fused.encode(TEXTS)
    fused(inp).float().logsumexp(-1).mean().backward()
    groups = fused.parameter_groups()
    gn = {k: sum(float(p.grad.abs().sum()) for p in v if p.grad is not None) for k, v in groups.items() if v}
    assert gn["receiver"] > 0 and gn["fusion"] > 0
    assert gn["donor"] == 0          # gate tanh(0) = 0 blocks donor gradient at init (exact identity)
    fused.zero_grad()
    with torch.no_grad():
        for b in fused.bridges.values():
            b.gate.fill_(0.3)
    fused(inp).float().logsumexp(-1).mean().backward()
    gn = {k: sum(float(p.grad.abs().sum()) for p in v if p.grad is not None) for k, v in groups.items() if v}
    assert gn["receiver"] > 0 and gn["donor"] > 0 and gn["fusion"] > 0


def test_no_future_leakage_across_tokenizers(members):
    fused = FusedModel(members, SPECS["all"]).eval()
    with torch.no_grad():
        for p in fused.fusion_parameters():
            p.add_(0.5)
    a, b = "M47+38=75", "M47+38=19"
    ia, ib = fused.encode([a]), fused.encode([b])
    with torch.no_grad():
        la, lb = fused(ia), fused(ib)
    ends = ia.recv_ends[0]
    keep = (ends <= a.index("=") + 1) & (ends >= 0)
    assert keep.sum() >= 3
    assert torch.equal(la[0, keep], lb[0, keep])
    assert not torch.equal(la[0, ~keep], lb[0, ~keep])


def test_causal_alignment_offsets():
    ta, tb = char_tokenizer(), chunk_tokenizer()
    r, d = encode_batch(tb, ["M47+38=75"]), encode_batch(ta, ["M47+38=75"])
    idx, mask = causal_alignment(r.ends, d.ends)
    # receiver tokens: M4|7|+3|8=|7|5 ends 2,3,5,7,8,9 -> last donor char token ending there
    assert r.ends[0].tolist() == [2, 3, 5, 7, 8, 9]
    assert idx[0].tolist() == [1, 2, 4, 6, 7, 8]
    assert mask[0, 0].tolist() == [True, True] + [False] * 7


def test_projection_dimension_mismatches_refused(members):
    br = GatedAdditiveBridge(48, 32)
    with pytest.raises(ProjectionDimError):
        set_linear(br.proj, torch.zeros(48, 32))
    with pytest.raises(ProjectionDimError):
        br(torch.zeros(1, 3, 32), torch.zeros(1, 4, 40), torch.zeros(1, 3, dtype=torch.long),
           torch.ones(1, 3, 4, dtype=torch.bool))
    fused = FusedModel(members, SPECS["bridge_additive"])

    class FakeAlign:
        matching = [1, 2]
        projections = {0: {"donor_norm_to_recv": (torch.zeros(32, 40), torch.zeros(32))}}
    with pytest.raises(ProjectionDimError):
        fused.init_from_alignment(FakeAlign())


@pytest.mark.parametrize("spec,match", [
    (FusionSpec("moe", bridges=[BridgeSpec(5, "dense", 0)]), "out of range"),
    (FusionSpec("moe", bridges=[BridgeSpec(0, "dense", 9)]), "out of range"),
    (FusionSpec("moe", bridges=[BridgeSpec(0, "ghost", 0)]), "not among members"),
    (FusionSpec("dense", transplants=[TransplantSpec(0, "moe", [0])]), "MoE receiver"),
    (FusionSpec("moe", bridges=[BridgeSpec(0, "dense", 0, kind="bogus")]), "unknown bridge kind"),
    (FusionSpec("moe", bridges=[BridgeSpec(0, "moe", 0)]), "own donor"),
])
def test_invalid_specs_refused(spec, match, members):
    with pytest.raises(FusionSpecError, match=match):
        FusedModel(members, spec)


def test_drifted_gates_change_function(members):
    fused = FusedModel(members, SPECS["bridge_additive"]).eval()
    inp = fused.encode(TEXTS)
    with torch.no_grad():
        ref = fused(inp)
        for b in fused.bridges.values():
            b.gate.fill_(math.atanh(0.9))
        drift = fused(inp)
    assert (drift - ref).abs().max() > 1e-2
    assert all(abs(v - 0.9) < 1e-6 for v in fused.gates().values())
