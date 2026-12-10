"""Regression for GPU run 99030978833817 (V8, RTX PRO 6000, optimized placement): gate 10 measured adapter-gradient
relative L2 0.0127 > 1e-3 with the FP32 output head on the GPU, a bitwise control (896/896), 448/896 bitwise tensors
and a passing optimizer arm.

Cause, reproduced here on CPU: the head on another device computes the same FP32 math with different rounding; the
decoder backward casts every projection's input and gradient to BF16 (bitsandbytes Linear4bit), where a rounding
flip changes an element by ~2^-8 and cascades through the layers. The tensors that stay bitwise equal are exactly the
lora_A gradients, which are zero at initialisation (B = 0) in every arm. The emulated "device head" below is a
correctly rounded (float64-accumulated) FP32 result: MORE exact than the validated head, and it still fails, so no
GPU head can pass the unchanged 1e-3 bound. The repair keeps the head on the validated CPU route
(endpoints gpu_embed_cpu_head) and the same check then passes bitwise.
"""
import types
from pathlib import Path

import pytest
import torch
from torch.nn import functional as F

pytest.importorskip("transformers")
pytest.importorskip("peft")

from vincent.gpu_readiness import resident as R  # noqa: E402
from vincent.gpu_readiness.gates import synthetic_packed  # noqa: E402
from vincent.quant.training import a10g_offload_spec as S  # noqa: E402

torch.set_num_threads(4)
LAYERS, HIDDEN, VOCAB = 16, 128, 512
CRITERION = dict(max_relative_l2=1e-3, control_multiplier=4.0, max_loss_abs_diff=1e-4)   # the profile's, unchanged


class _Tok:
    pad_token_id, eos_token_id = 0, 1


def _runtime(tmp_path: Path, endpoints: str):
    import transformers
    cfg = transformers.Qwen3Config(vocab_size=VOCAB, hidden_size=HIDDEN, intermediate_size=2 * HIDDEN,
                                   num_hidden_layers=LAYERS, num_attention_heads=4, num_key_value_heads=2,
                                   head_dim=32, max_position_embeddings=512, tie_word_embeddings=False)
    torch.manual_seed(0)
    base = transformers.Qwen3ForCausalLM(cfg).to(torch.bfloat16)
    base.config._attn_implementation = "eager"
    base.is_loaded_in_4bit = True
    expected = {n: tuple(p.shape) for n, p in base.named_parameters()}
    ep = base.get_input_embeddings().weight.numel() + base.get_output_embeddings().weight.numel()
    rt = R.ResidentRuntime(S.LOCKED, endpoints=endpoints, optimizer="gpu_fp32_adamw", defer_move=True, device="cpu",
                           record={}, max_seq=512, step_timeout_s=600)
    tmp_path.mkdir(parents=True, exist_ok=True)
    model, _ = rt.prepare(base, _Tok(), 0.1, expected=expected, rank=8, alpha=16, endpoint_dtype=torch.bfloat16,
                          endpoint_parameters=ep, compute_dtype=torch.bfloat16, scratch=str(tmp_path))

    def bnb_like(mod, x):                 # bitsandbytes Linear4bit: x -> BF16, BF16 GEMM, output -> x.dtype
        return F.linear(x.to(torch.bfloat16), mod.weight.to(torch.bfloat16)).to(x.dtype)

    n = 0
    for name, mod in model.named_modules():
        if name.endswith("base_layer") and isinstance(mod, torch.nn.Linear):
            mod.forward = types.MethodType(bnb_like, mod)
            n += 1
    assert n == 7 * LAYERS
    return rt, model


@pytest.fixture
def device_head(monkeypatch):
    """The head's FP32 GEMM on 'another device': same math, different (here: correctly rounded) FP32 result. Applies
    only to a head weight that was MOVED by the placement; the validated CPU head is untouched."""
    state = {"rt": None}
    real = F.linear

    def linear(x, w, b=None):
        rt = state["rt"]
        if rt is not None and rt.endpoints_resident and w is rt.head.weight and "lm_head" in \
                rt.record["resident_endpoints"]["moved"]:
            return real(x.double(), w.double(), None if b is None else b.double()).float()
        return real(x, w, b)

    monkeypatch.setattr(torch.nn.functional, "linear", linear)
    return state


def _probe():
    return synthetic_packed(384, VOCAB, 3)[:2]


def test_head_on_gpu_reproduces_the_live_gate_failure(tmp_path, device_head):
    rt, model = _runtime(tmp_path, "gpu_fp32")
    device_head["rt"] = rt
    eq = rt.placement_equivalence(model, *_probe(), None, seed=7, lr=1e-4, noise_floor=True, **CRITERION)
    res, ctl = eq["resident"], eq["control"]
    assert eq["passed"] is False and res["relative_l2"] > CRITERION["max_relative_l2"], res
    assert ctl["relative_l2"] == 0 and ctl["bitwise_equal_tensors"] == ctl["tensors"] == 2 * 7 * LAYERS
    assert eq["bound_source"] == "absolute" and eq["gradient_bound"] == CRITERION["max_relative_l2"]
    # the live signature: half the tensors bitwise = the zero lora_A gradients (B = 0); forward/loss unaffected
    assert res["zero_reference_tensors"] == 7 * LAYERS
    assert res["bitwise_equal_tensors"] <= res["tensors"] // 2 + res["nonzero_bitwise_equal_tensors"]
    assert abs(eq["loss"]["reference"] - eq["loss"]["resident"]) <= CRITERION["max_loss_abs_diff"]
    assert eq["optimizer"]["passed"] is True
    # a rounding-level change in the validated head moves the gradients by the same order: the BF16 noise floor
    assert eq["noise_floor"]["relative_l2"] > CRITERION["max_relative_l2"]
    assert eq["head_device"] == "cpu" and eq["placement"]["endpoints"] == "gpu_fp32"
    rt.close()


def test_repaired_placement_keeps_the_head_and_passes_bitwise(tmp_path, device_head):
    rt, model = _runtime(tmp_path, "gpu_embed_cpu_head")
    device_head["rt"] = rt
    eq = rt.placement_equivalence(model, *_probe(), None, seed=7, lr=1e-4, **CRITERION)
    assert eq["passed"] is True and eq["bitwise_equal"] is True, eq["resident"]
    assert eq["resident"]["relative_l2"] == 0 and eq["bound_source"] == "absolute"
    assert rt.record["resident_endpoints"]["moved"] == ["embed_tokens"]
    assert rt.embed.weight.device == rt.device and rt.head.weight.device.type == "cpu"
    assert eq["placement"] == {"endpoints": "gpu_embed_cpu_head", "optimizer": "gpu_fp32_adamw",
                               "activation_offload": False}
    # training steps on the repaired placement equal the validated placement bitwise
    rt2, model2 = _runtime(tmp_path / "b", "disk_fp32_cpu")
    rt2.move_endpoints()                                         # no-op placement: everything stays validated
    pk = synthetic_packed(256, VOCAB, 5)
    torch.manual_seed(3)
    a = rt.stress(model, pk, steps=2, lr=1e-3, weight_decay=0.01)
    torch.manual_seed(3)
    b = rt2.stress(model2, pk, steps=2, lr=1e-3, weight_decay=0.01)
    assert [s["loss"] for s in a["steps"]] == [s["loss"] for s in b["steps"]]
    for (n1, p1), (n2, p2) in zip(rt.named_params, rt2.named_params):
        assert n1 == n2 and torch.equal(p1, p2)
    rt.close()
    rt2.close()


def test_ieee_fp32_context_restores_the_precision_setting():
    m = torch.backends.cuda.matmul
    before = R._matmul_precision_state()
    with R.ieee_fp32() as st:
        assert st.get("fp32_precision", "ieee") == "ieee" and st.get("allow_tf32") is False
    assert R._matmul_precision_state() == before
