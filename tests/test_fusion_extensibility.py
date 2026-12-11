from tests.gptoss_stack import require_gptoss_stack

require_gptoss_stack()

import pytest
import torch
import transformers

from vincent.fusion import compat
from vincent.fusion.adapters import (AdapterError, FusionMember, HFDecoderAdapter, ModelAdapter, get_adapter,
                                     register_adapter, registered_families, unregister_adapter)
from vincent.fusion.checkpoint import load_fused, save_fused
from vincent.fusion.joint import JointConfig, fused_fn, joint_train
from vincent.fusion.modules import BridgeSpec, FusedModel, FusionSpec, InterleaveSpec, TransplantSpec
from vincent.fusion.tasks import BASE_CHARS, chunk_tokenizer, make_tiny_gptoss, task_split
from vincent.fusion.tokenization import VocabTokenizer


def test_builtin_registry():
    assert {"qwen3", "gpt_oss", "llama", "mistral"} <= set(registered_families())
    assert get_adapter("gpt_oss").is_moe(None) and not get_adapter("qwen3").is_moe(None)
    with pytest.raises(AdapterError):
        get_adapter("no_such_family")
    with pytest.raises(TypeError):
        register_adapter("bad")(object)


def test_abstract_adapter_methods_raise():
    a = ModelAdapter()
    with pytest.raises(NotImplementedError):
        a.hidden_size(None)
    with pytest.raises(NotImplementedError):
        a.build({})


@pytest.fixture
def phi3_family():
    """A family with no built-in adapter (fused QKV and gate/up projections), registered at test time."""

    @register_adapter("phi3_test")
    class Phi3Adapter(HFDecoderAdapter):
        model_types = ("phi3",)

        def describe(self, config):
            d = super().describe(config)
            d["mlp"] = {"kind": "dense_swiglu_fused_gate_up"}
            return d

    yield Phi3Adapter
    unregister_adapter("phi3_test")


def _third(tok):
    torch.manual_seed(4)
    m = transformers.Phi3ForCausalLM(transformers.Phi3Config(
        vocab_size=len(tok), hidden_size=40, intermediate_size=80, num_hidden_layers=2, num_attention_heads=4,
        num_key_value_heads=2, max_position_embeddings=64, pad_token_id=0, bos_token_id=1, eos_token_id=2,
        attn_implementation="eager"))
    return FusionMember("third", m.eval(), tok)


def test_register_third_family_and_fuse_through_same_api(phi3_family, tmp_path):
    tok = VocabTokenizer(BASE_CHARS + ["ab", "cd", "47"])
    third = _third(tok)
    assert type(third.adapter) is phi3_family
    tb = chunk_tokenizer()
    moe = FusionMember("moe", make_tiny_gptoss(len(tb), hidden=32, layers=2, experts=4, seed=1).eval(), tb)
    rep = compat.analyze_compatibility(third, moe)
    assert not rep.allowed("weight_averaging") and rep.allowed("hidden_state_bridge")
    spec = FusionSpec("moe", bridges=[BridgeSpec(1, "third", 1, "xattn")],
                      transplants=[TransplantSpec(0, "third", [0, 1])], interleaves=[InterleaveSpec(1, "third", 0)])
    fused = FusedModel({"third": third, "moe": moe}, spec)
    texts = ["M47+38=75", "Rabcd|dcba"]
    inp = fused.encode(texts)
    with torch.no_grad():
        assert torch.equal(fused.eval()(inp), moe.model(inp.recv_ids).logits)
    sp = task_split(0, n_add_train=64, n_add_test=8, n_rev_train=64, n_rev_test=8)
    fused.train()
    tr = joint_train(fused_fn(fused), fused.parameter_groups(), {t: sp[t]["train"] for t in ("add", "rev")},
                     JointConfig(steps=3, fusion_lr=1e-2, conflict_every=1, eval_every=0, batch_per_task=8))
    assert tr["summary"]["nonfinite_steps"] == 0
    save_fused(fused.eval(), tmp_path / "c")
    re = load_fused(tmp_path / "c")
    with torch.no_grad():
        assert torch.equal(re(inp), fused(inp))


def test_three_member_fusion(phi3_family):
    """Receiver with two donors of different families at once."""
    from vincent.fusion.tasks import char_tokenizer, make_tiny_qwen3
    ta, tb = char_tokenizer(), chunk_tokenizer()
    dense = FusionMember("dense", make_tiny_qwen3(len(ta), hidden=48, layers=2).eval(), ta)
    third = _third(VocabTokenizer(BASE_CHARS + ["ab"]))
    moe = FusionMember("moe", make_tiny_gptoss(len(tb), hidden=32, layers=2, experts=4, seed=1).eval(), tb)
    spec = FusionSpec("moe", bridges=[BridgeSpec(0, "dense", 1), BridgeSpec(1, "third", 1)],
                      transplants=[TransplantSpec(1, "dense", [0])])
    fused = FusedModel({"dense": dense, "third": third, "moe": moe}, spec).eval()
    assert sorted(fused.donors) == ["dense", "third"]
    inp = fused.encode(["Rabcd|dcba", "M10+20=30"])
    with torch.no_grad():
        assert torch.equal(fused(inp), moe.model(inp.recv_ids).logits)
