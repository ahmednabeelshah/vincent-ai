"""CPU calibration: (1) parameter counts via meta-device HF models built from hand-written configs (no downloads);
(2) per-layer activation scaling on a tiny HF Qwen3 using autograd saved-tensor hooks. Sets numeric torch threads to 1 externally."""
from __future__ import annotations

from typing import Any, Dict

import torch

from ..estimator import ModelSpec
from .model import _act_per_layer_elems


def hf_config(spec: ModelSpec):
    from transformers import Qwen3Config, Qwen3MoeConfig
    common = dict(vocab_size=spec.vocab, hidden_size=spec.hidden, num_hidden_layers=spec.layers, num_attention_heads=spec.heads,
                  num_key_value_heads=spec.kv_heads, head_dim=spec.head_dim, tie_word_embeddings=spec.tie_embeddings)
    if spec.n_experts:
        return Qwen3MoeConfig(intermediate_size=spec.ffn * spec.top_k, moe_intermediate_size=spec.ffn, num_experts=spec.n_experts,
                              num_experts_per_tok=spec.top_k, decoder_sparse_step=1, mlp_only_layers=[], **common)
    return Qwen3Config(intermediate_size=spec.ffn, **common)


def meta_param_count(spec: ModelSpec) -> int:
    from transformers import AutoModelForCausalLM
    with torch.device("meta"):
        m = AutoModelForCausalLM.from_config(hf_config(spec))
    seen, n = set(), 0
    for p in m.parameters():            # parameters() dedupes tied weights
        if id(p) not in seen:
            seen.add(id(p)); n += p.numel()
    return n


def measure_saved_bytes(spec: ModelSpec, batch: int, seq: int, attn_impl: str = "sdpa", dtype=torch.bfloat16) -> float:
    """Bytes of non-parameter tensors saved for backward by the decoder stack (excl. embedding/logits), unique storages."""
    from transformers import AutoModelForCausalLM
    cfg = hf_config(spec)
    cfg._attn_implementation = attn_impl
    torch.manual_seed(0)
    m = AutoModelForCausalLM.from_config(cfg, attn_implementation=attn_impl).to(dtype).train()
    params = {p.data_ptr() for p in m.parameters()}
    seen: Dict[int, int] = {}

    def pack(t: torch.Tensor):
        if t.data_ptr() not in params and t.numel() > 0:
            st = t.untyped_storage()
            seen[st.data_ptr()] = max(seen.get(st.data_ptr(), 0), st.nbytes())
        return t

    ids = torch.randint(0, spec.vocab, (batch, seq))
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        h = m.model(input_ids=ids).last_hidden_state
    h.sum()
    return float(sum(seen.values()))


def activation_scaling(spec: ModelSpec, seq: int = 64, batch: int = 2) -> Dict[str, Any]:
    """Measured bytes/token/layer (marginal: difference between L and L+2 layers) vs the closed-form `_act_per_layer_elems`*2."""
    import dataclasses
    out: Dict[str, Any] = {}
    for impl, flash in (("sdpa", True), ("eager", False)):
        a = measure_saved_bytes(dataclasses.replace(spec, layers=2), batch, seq, impl)
        b = measure_saved_bytes(dataclasses.replace(spec, layers=4), batch, seq, impl)
        meas = (b - a) / 2 / (batch * seq)
        pred = _act_per_layer_elems(spec, seq, flash, "none") * 2.0
        out[impl] = {"measured_B_per_tok_layer": meas, "formula_B_per_tok_layer": pred, "ratio": meas / pred,
                     "korthikanti_B": 34.0 * spec.hidden + (0 if flash else 5.0 * spec.heads * seq)}
    s2 = measure_saved_bytes(spec, batch, seq * 2, "sdpa")
    s1 = measure_saved_bytes(spec, batch, seq, "sdpa")
    out["seq_doubling_ratio_sdpa"] = s2 / s1
    return out
