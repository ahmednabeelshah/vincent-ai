"""Pinned GPT-OSS-20B architecture specification and exact parameter accounting.

All counts are derived from the vendored official ``config.json`` at the pinned
revision and cross-checked three ways (see ``verify_against_official``):

* the analytic per-component formulas below;
* the Hugging Face safetensors metadata (BF16 and U8 parameter totals);
* the index ``total_size`` in bytes, which pins the packed MXFP4 block and scale
  shapes (two FP4 values per byte, one E8M0 scale per 32-value block).

A meta-device instantiation of ``transformers.GptOssForCausalLM`` (see
``meta_model_counts``) gives a fourth, independent check without allocating memory.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from vincent.gptoss import PINNED_REPO, PINNED_REVISION

REPO_ROOT = Path(__file__).resolve().parents[2]
SPEC_DIR = REPO_ROOT / "configs" / "gptoss" / "gpt_oss_20b"
# Official value (pinned config.json). Some transformers releases drop it from GptOssConfig and hard-code it.
OFFICIAL_SWIGLU_LIMIT = 7.0

MXFP4_BLOCK = 32          # values per shared scale
MXFP4_BYTES_PER_BLOCK = 16  # 32 x 4-bit values
MXFP4_SCALE_BYTES = 1     # E8M0 exponent per block


@dataclass(frozen=True)
class GptOssSpec:
    num_hidden_layers: int
    hidden_size: int
    intermediate_size: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    num_local_experts: int
    num_experts_per_tok: int
    vocab_size: int
    sliding_window: int
    layer_types: tuple
    attention_bias: bool
    tie_word_embeddings: bool
    swiglu_limit: float
    rms_norm_eps: float
    router_aux_loss_coef: float
    max_position_embeddings: int
    rope_parameters: Dict[str, Any] = field(default_factory=dict)
    quantization_config: Dict[str, Any] = field(default_factory=dict)
    eos_token_id: int = 0
    pad_token_id: int = 0
    revision: str = PINNED_REVISION

    @classmethod
    def from_config(cls, cfg: Dict[str, Any], revision: str = PINNED_REVISION) -> "GptOssSpec":
        rope = dict(cfg.get("rope_scaling") or cfg.get("rope_parameters") or {})
        rope.setdefault("rope_theta", cfg.get("rope_theta"))
        return cls(
            num_hidden_layers=int(cfg["num_hidden_layers"]), hidden_size=int(cfg["hidden_size"]),
            intermediate_size=int(cfg["intermediate_size"]), num_attention_heads=int(cfg["num_attention_heads"]),
            num_key_value_heads=int(cfg["num_key_value_heads"]), head_dim=int(cfg["head_dim"]),
            num_local_experts=int(cfg["num_local_experts"]), num_experts_per_tok=int(cfg.get("num_experts_per_tok", cfg.get("experts_per_token"))),
            vocab_size=int(cfg["vocab_size"]), sliding_window=int(cfg["sliding_window"]),
            layer_types=tuple(cfg["layer_types"]), attention_bias=bool(cfg.get("attention_bias", True)),
            tie_word_embeddings=bool(cfg.get("tie_word_embeddings", False)), swiglu_limit=float(cfg.get("swiglu_limit", OFFICIAL_SWIGLU_LIMIT)),
            rms_norm_eps=float(cfg["rms_norm_eps"]), router_aux_loss_coef=float(cfg["router_aux_loss_coef"]),
            max_position_embeddings=int(cfg["max_position_embeddings"]), rope_parameters=rope,
            quantization_config=dict(cfg.get("quantization_config") or {}),
            eos_token_id=int(cfg.get("eos_token_id", 0)), pad_token_id=int(cfg.get("pad_token_id", 0)), revision=revision)

    # ---- per-component parameter counts (logical, unpacked values) ----
    def attention_params(self) -> Dict[str, int]:
        h, q, kv = self.hidden_size, self.num_attention_heads * self.head_dim, self.num_key_value_heads * self.head_dim
        b = 1 if self.attention_bias else 0
        return {"q_proj": h * q + b * q, "k_proj": h * kv + b * kv, "v_proj": h * kv + b * kv,
                "o_proj": q * h + b * h, "sinks": self.num_attention_heads}

    def expert_matrix_params(self) -> Dict[str, int]:
        """Per expert, weights only (these are the MXFP4-quantized tensors)."""
        h, i = self.hidden_size, self.intermediate_size
        return {"gate_up_proj": h * 2 * i, "down_proj": i * h}

    def expert_bias_params(self) -> Dict[str, int]:
        """Per expert, biases (kept in BF16 in the checkpoint)."""
        return {"gate_up_proj_bias": 2 * self.intermediate_size, "down_proj_bias": self.hidden_size}

    def router_params(self) -> int:
        return self.hidden_size * self.num_local_experts + self.num_local_experts

    def layer_norm_params(self) -> int:
        return 2 * self.hidden_size

    def embedding_params(self) -> int:
        return self.vocab_size * self.hidden_size

    def lm_head_params(self) -> int:
        return 0 if self.tie_word_embeddings else self.vocab_size * self.hidden_size

    def counts(self) -> Dict[str, Any]:
        L, E, k = self.num_hidden_layers, self.num_local_experts, self.num_experts_per_tok
        attn = sum(self.attention_params().values())
        exp_w = sum(self.expert_matrix_params().values())
        exp_b = sum(self.expert_bias_params().values())
        router = self.router_params()
        norms = self.layer_norm_params()
        per_layer_dense = attn + router + norms
        embed, head, final_norm = self.embedding_params(), self.lm_head_params(), self.hidden_size
        experts_weights = L * E * exp_w
        experts_bias = L * E * exp_b
        total = embed + head + final_norm + L * per_layer_dense + experts_weights + experts_bias
        bf16_in_checkpoint = total - experts_weights
        active_experts = L * k * (exp_w + exp_b)
        active_with_embed = embed + head + final_norm + L * per_layer_dense + active_experts
        return {
            "total_parameters": total,
            "bf16_parameters_in_checkpoint": bf16_in_checkpoint,
            "mxfp4_quantized_parameters": experts_weights,
            "breakdown": {
                "embed_tokens": embed, "lm_head": head, "final_norm": final_norm,
                "attention_per_layer": attn, "attention_total": L * attn,
                "attention_components_per_layer": self.attention_params(),
                "router_per_layer": router, "router_total": L * router,
                "norms_per_layer": norms, "norms_total": L * norms,
                "expert_weights_per_expert": exp_w, "expert_weights_total": experts_weights,
                "expert_biases_per_expert": exp_b, "expert_biases_total": experts_bias,
                "experts_total": experts_weights + experts_bias,
            },
            "active_per_token": {
                "including_input_embedding": active_with_embed,
                # The input embedding is a row lookup, not a matmul; the official model card
                # quotes active parameters this way (3.6B for this model).
                "excluding_input_embedding": active_with_embed - embed,
                "experts_active_per_token": active_experts,
                "experts_per_token": k, "experts_per_layer": E,
                "fraction_of_total": active_with_embed / total,
            },
        }

    # ---- packed MXFP4 storage ----
    def mxfp4_shapes(self) -> Dict[str, List[int]]:
        E, h, i = self.num_local_experts, self.hidden_size, self.intermediate_size
        if h % MXFP4_BLOCK or i % MXFP4_BLOCK:
            raise ValueError("MXFP4 requires the contraction dims to be multiples of 32")
        return {
            "gate_up_proj_blocks": [E, 2 * i, h // MXFP4_BLOCK, MXFP4_BYTES_PER_BLOCK],
            "gate_up_proj_scales": [E, 2 * i, h // MXFP4_BLOCK],
            "down_proj_blocks": [E, h, i // MXFP4_BLOCK, MXFP4_BYTES_PER_BLOCK],
            "down_proj_scales": [E, h, i // MXFP4_BLOCK],
        }

    def checkpoint_bytes(self) -> Dict[str, int]:
        shp = self.mxfp4_shapes()
        u8_per_layer = sum(math.prod(s) for s in shp.values())
        c = self.counts()
        bf16 = 2 * c["bf16_parameters_in_checkpoint"]
        return {"bf16_bytes": bf16, "u8_bytes": self.num_hidden_layers * u8_per_layer,
                "total_bytes": bf16 + self.num_hidden_layers * u8_per_layer}

    def tensor_count(self) -> int:
        # per layer: 2 norms, q/k/v/o weight+bias (8), sinks, router w+b (2), experts 6 (2 bias, 2 blocks, 2 scales)
        per_layer = 2 + (8 if self.attention_bias else 4) + 1 + 2 + 6
        return self.num_hidden_layers * per_layer + 2 + (0 if self.tie_word_embeddings else 1)

    def fingerprint(self) -> str:
        blob = json.dumps(asdict(self), sort_keys=True, default=list).encode()
        return hashlib.sha256(blob).hexdigest()


def load_official_config(spec_dir: Path = SPEC_DIR) -> Dict[str, Any]:
    return json.loads((spec_dir / "config.json").read_text())


def load_provenance(spec_dir: Path = SPEC_DIR) -> Dict[str, Any]:
    return json.loads((spec_dir / "PROVENANCE.json").read_text())


def verify_vendored_files(spec_dir: Path = SPEC_DIR) -> Dict[str, Any]:
    """Recompute sha256 of every vendored metadata file against PROVENANCE.json."""
    prov = load_provenance(spec_dir)
    bad = {}
    for rel, want in prov["vendored_files_sha256"].items():
        p = spec_dir / rel
        got = hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None
        if got != want:
            bad[rel] = {"want": want, "got": got}
    return {"ok": not bad and prov["revision"] == PINNED_REVISION and prov["repo_id"] == PINNED_REPO,
            "mismatches": bad, "revision": prov["revision"]}


def pinned_spec() -> GptOssSpec:
    return GptOssSpec.from_config(load_official_config())


def verify_against_official(spec: Optional[GptOssSpec] = None, spec_dir: Path = SPEC_DIR) -> Dict[str, Any]:
    """Cross-check analytic counts against the official safetensors metadata and index."""
    spec = spec or pinned_spec()
    prov = load_provenance(spec_dir)
    index = json.loads((spec_dir / "model.safetensors.index.json").read_text())
    c, b = spec.counts(), spec.checkpoint_bytes()
    hf = prov["safetensors_parameters"]
    weight_names = set(index["weight_map"])
    expected_layer0 = {
        "input_layernorm.weight", "post_attention_layernorm.weight", "self_attn.sinks",
        *(f"self_attn.{p}_proj.{t}" for p in "qkvo" for t in ("weight", "bias")),
        "mlp.router.weight", "mlp.router.bias",
        *(f"mlp.experts.{p}_{s}" for p in ("gate_up_proj", "down_proj") for s in ("bias", "blocks", "scales")),
    }
    got_layer0 = {n[len("model.layers.0."):] for n in weight_names if n.startswith("model.layers.0.")}
    checks = {
        # HF counts packed U8 tensors as two parameters per byte and does not count scales:
        # that equals the logical expert-weight count.
        "hf_bf16_parameters": (c["bf16_parameters_in_checkpoint"], hf["BF16"]),
        "hf_u8_logical_parameters": (c["mxfp4_quantized_parameters"], hf["U8"]),
        "hf_total_parameters": (c["total_parameters"], prov["safetensors_total"]),
        "index_total_size_bytes": (b["total_bytes"], index["metadata"]["total_size"]),
        "index_tensor_count": (spec.tensor_count(), len(weight_names)),
        "layer0_tensor_names": (sorted(expected_layer0), sorted(got_layer0)),
        "layer_count_in_index": (spec.num_hidden_layers,
                                  len({n.split(".")[2] for n in weight_names if n.startswith("model.layers.")})),
    }
    out = {k: {"analytic": a, "official": o, "ok": a == o} for k, (a, o) in checks.items()}
    return {"ok": all(v["ok"] for v in out.values()), "checks": out, "revision": prov["revision"]}


def hf_config(spec: Optional[GptOssSpec] = None, **overrides):
    """A transformers GptOssConfig for the pinned 20B architecture (defaults are the 120B)."""
    from transformers import GptOssConfig
    cfg = load_official_config()
    cfg = {k: v for k, v in cfg.items() if k not in ("architectures", "quantization_config", "transformers_version", "model_type")}
    cfg.update(overrides)
    return GptOssConfig(**cfg)


def meta_model_counts() -> Dict[str, int]:
    """Instantiate GptOssForCausalLM for the 20B config on the meta device and count parameters."""
    import torch
    from transformers import GptOssForCausalLM
    with torch.device("meta"):
        m = GptOssForCausalLM(hf_config())
    total = sum(p.numel() for p in m.parameters())
    experts_w = sum(p.numel() for n, p in m.named_parameters() if n.endswith(("experts.gate_up_proj", "experts.down_proj")))
    return {"total_parameters": total, "mxfp4_quantized_parameters": experts_w,
            "bf16_parameters_in_checkpoint": total - experts_w,
            "num_layers": len(m.model.layers), "num_experts": m.config.num_local_experts}


def tiny_config(layers: int = 2, hidden: int = 64, experts: int = 8, top_k: int = 2, vocab: int = 300,
                heads: int = 4, kv_heads: int = 2, intermediate: Optional[int] = None, sliding_window: int = 8,
                max_positions: int = 256, **kw):
    """Small GptOssConfig with the same structural features (sinks, alternating sliding/full,
    YaRN, biases, swiglu clamp, top-k softmax routing). Dims stay multiples of 32 so MXFP4 applies."""
    from transformers import GptOssConfig
    inter = intermediate or hidden
    rope = {"rope_type": "yarn", "factor": 4.0, "beta_fast": 32.0, "beta_slow": 1.0, "truncate": False,
            "original_max_position_embeddings": max_positions // 4, "rope_theta": 150000.0}
    return GptOssConfig(num_hidden_layers=layers, hidden_size=hidden, intermediate_size=inter,
                        num_attention_heads=heads, num_key_value_heads=kv_heads, head_dim=hidden // heads,
                        num_local_experts=experts, num_experts_per_tok=top_k, vocab_size=vocab,
                        sliding_window=sliding_window, max_position_embeddings=max_positions,
                        rope_parameters=rope, router_aux_loss_coef=0.9, tie_word_embeddings=False,
                        pad_token_id=0, eos_token_id=1, bos_token_id=2, attn_implementation="eager", **kw)
