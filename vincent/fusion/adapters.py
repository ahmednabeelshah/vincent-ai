"""Model adapter interface and registry for cross-architecture fusion.

A :class:`ModelAdapter` gives the fusion code a uniform view of one model family:
hidden size, depth, layer access, embedding / final norm / LM head access, per-layer
attention masks and position embeddings, a single-block forward, forward hooks, and an
architecture descriptor used by the compatibility analyzer.

Built-in adapters: ``qwen3``, ``gpt_oss``, ``llama`` and ``mistral``. All four follow
the Hugging Face decoder-only layout (``model.model.embed_tokens``,
``model.model.layers``, ``model.model.norm``, ``model.model.rotary_emb``,
``model.lm_head``), so they share :class:`HFDecoderAdapter` and override only the
architecture descriptor.

Adding a model family (see ``docs/gptoss/FUSION.md`` for the full checklist)::

    @register_adapter("gemma3")
    class Gemma3Adapter(HFDecoderAdapter):
        model_types = ("gemma3_text",)
        def describe(self, config):
            d = super().describe(config)
            d.update(norm="rmsnorm_plus_one", positional="rope_local_global", embed_scale=True)
            return d

Families whose layout differs (e.g. a fused QKV projection, a parallel attention/MLP
block, or an embedding multiplier) override ``embed``, ``block_forward`` or
``layer_masks``; the fused modules only call the methods defined on ``ModelAdapter``.
"""
from __future__ import annotations

import hashlib
import inspect
import json
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Type

import torch
from torch import nn

_REGISTRY: Dict[str, Type["ModelAdapter"]] = {}


class AdapterError(ValueError):
    """Raised when no adapter is registered for a model or a model is malformed."""


def register_adapter(family: str) -> Callable[[Type["ModelAdapter"]], Type["ModelAdapter"]]:
    """Class decorator registering an adapter under ``family``."""

    def deco(cls: Type["ModelAdapter"]) -> Type["ModelAdapter"]:
        if not issubclass(cls, ModelAdapter):
            raise TypeError("adapters must subclass ModelAdapter")
        cls.family = family
        _REGISTRY[family] = cls
        return cls

    return deco


def unregister_adapter(family: str) -> None:
    _REGISTRY.pop(family, None)


def registered_families() -> List[str]:
    return sorted(_REGISTRY)


def get_adapter(family_or_model: Any) -> "ModelAdapter":
    """Look up an adapter by family name, by HF ``model_type`` or by model instance."""
    if isinstance(family_or_model, str):
        if family_or_model in _REGISTRY:
            return _REGISTRY[family_or_model]()
        for cls in _REGISTRY.values():
            if family_or_model in cls.model_types:
                return cls()
        raise AdapterError(f"no adapter registered for {family_or_model!r}; known: {registered_families()}")
    config = getattr(family_or_model, "config", family_or_model)
    mt = getattr(config, "model_type", None)
    if mt is None:
        raise AdapterError("object has no config.model_type; pass a family name")
    return get_adapter(mt)


def config_dict(config: Any) -> Dict[str, Any]:
    if isinstance(config, dict):
        return dict(config)
    if hasattr(config, "to_dict"):
        return config.to_dict()
    raise AdapterError(f"cannot read config of type {type(config).__name__}")


def _cfg(config: Any, key: str, default: Any = None) -> Any:
    if isinstance(config, dict):
        return config.get(key, default)
    return getattr(config, key, default)


def state_dict_fingerprint(sd: Dict[str, torch.Tensor]) -> str:
    """SHA-256 over sorted tensor names, dtypes, shapes and raw bytes."""
    h = hashlib.sha256()
    for k in sorted(sd):
        t = sd[k].detach().contiguous().cpu()
        h.update(k.encode())
        h.update(str(t.dtype).encode())
        h.update(json.dumps(list(t.shape)).encode())
        h.update(t.view(torch.uint8).numpy().tobytes() if t.numel() else b"")
    return h.hexdigest()


def shape_signature(sd_or_model: Any) -> Dict[str, List[int]]:
    sd = sd_or_model.state_dict() if isinstance(sd_or_model, nn.Module) else sd_or_model
    return {k: list(v.shape) for k, v in sd.items()}


class ModelAdapter:
    """Uniform view of one model family. Subclasses implement the abstract accessors."""

    family: str = "abstract"
    model_types: Tuple[str, ...] = ()

    # ---- structural access ----
    def hidden_size(self, model: nn.Module) -> int:
        raise NotImplementedError

    def num_layers(self, model: nn.Module) -> int:
        return len(self.layers(model))

    def layers(self, model: nn.Module) -> nn.ModuleList:
        raise NotImplementedError

    def embedding(self, model: nn.Module) -> nn.Embedding:
        raise NotImplementedError

    def final_norm(self, model: nn.Module) -> nn.Module:
        raise NotImplementedError

    def lm_head(self, model: nn.Module) -> nn.Module:
        raise NotImplementedError

    def mlp(self, model: nn.Module, layer_idx: int) -> nn.Module:
        raise NotImplementedError

    def post_attention_norm(self, model: nn.Module, layer_idx: int) -> nn.Module:
        raise NotImplementedError

    def is_moe(self, model_or_config: Any) -> bool:
        return False

    # ---- forward pieces ----
    def embed(self, model: nn.Module, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embedding(model)(input_ids)

    def position_embeddings(self, model: nn.Module, hidden: torch.Tensor, position_ids: torch.Tensor):
        raise NotImplementedError

    def layer_masks(self, model: nn.Module, hidden: torch.Tensor, position_ids: torch.Tensor) -> List[Any]:
        raise NotImplementedError

    def block_forward(self, model: nn.Module, layer_idx: int, hidden: torch.Tensor, mask: Any,
                      position_embeddings: Any, position_ids: torch.Tensor) -> torch.Tensor:
        return self.call_block(self.layers(model)[layer_idx], hidden, mask, position_embeddings, position_ids)

    # ---- standalone block execution (used to run a donor block inside another stack) ----
    def rotary_module(self, model: nn.Module) -> nn.Module:
        raise NotImplementedError

    def layer_type(self, config: Any, layer_idx: int) -> str:
        return "full_attention"

    def mask_for(self, config: Any, layer_type: str, hidden: torch.Tensor, position_ids: torch.Tensor) -> Any:
        raise NotImplementedError

    def call_block(self, block: nn.Module, hidden: torch.Tensor, mask: Any, position_embeddings: Any,
                   position_ids: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def head(self, model: nn.Module, hidden: torch.Tensor) -> torch.Tensor:
        return self.lm_head(model)(self.final_norm(model)(hidden))

    def run(self, model: nn.Module, input_ids: torch.Tensor,
            after_layer: Optional[Callable[[int, torch.Tensor], torch.Tensor]] = None,
            return_hidden: bool = False):
        """Manual layer-by-layer forward. ``after_layer(i, h)`` may return a modified ``h``.

        Returns logits, or ``(logits, hidden_states)`` where ``hidden_states[0]`` is the
        embedding output and ``hidden_states[i + 1]`` is the output of layer ``i``.
        """
        h = self.embed(model, input_ids)
        pos = torch.arange(h.shape[1], device=h.device).unsqueeze(0)
        pe = self.position_embeddings(model, h, pos)
        masks = self.layer_masks(model, h, pos)
        hs = [h]
        for i in range(self.num_layers(model)):
            h = self.block_forward(model, i, h, masks[i], pe, pos)
            if after_layer is not None:
                h = after_layer(i, h)
            hs.append(h)
        logits = self.head(model, h)
        return (logits, hs) if return_hidden else logits

    def register_layer_hook(self, model: nn.Module, layer_idx: int,
                            fn: Callable[[torch.Tensor], Optional[torch.Tensor]]):
        """Forward hook on decoder layer ``layer_idx``; ``fn(output) -> new output or None``."""

        def hook(_mod, _inp, out):
            if isinstance(out, tuple):
                new = fn(out[0])
                return None if new is None else (new,) + tuple(out[1:])
            return fn(out)

        return self.layers(model)[layer_idx].register_forward_hook(hook)

    def build(self, config: Dict[str, Any]) -> nn.Module:
        """Instantiate a randomly initialised model from a config dict (used by checkpoint loading)."""
        raise NotImplementedError

    # ---- description for the compatibility analyzer ----
    def describe(self, config: Any) -> Dict[str, Any]:
        raise NotImplementedError

    def fingerprint(self, model: nn.Module) -> Dict[str, Any]:
        cfg = config_dict(model.config)
        cfg_json = json.dumps({k: v for k, v in sorted(cfg.items()) if not k.startswith("_")}, sort_keys=True, default=str)
        return {"family": self.family, "config_sha256": hashlib.sha256(cfg_json.encode()).hexdigest(),
                "state_dict_sha256": state_dict_fingerprint(model.state_dict()),
                "num_parameters": int(sum(p.numel() for p in model.parameters()))}


class HFDecoderAdapter(ModelAdapter):
    """Adapter for Hugging Face decoder-only causal LMs with the Llama-style layout."""

    def _base(self, model: nn.Module) -> nn.Module:
        base = getattr(model, "model", None)
        if base is None or not hasattr(base, "layers"):
            raise AdapterError(f"{type(model).__name__} does not expose .model.layers")
        return base

    def hidden_size(self, model):
        return int(model.config.hidden_size)

    def layers(self, model):
        return self._base(model).layers

    def embedding(self, model):
        return self._base(model).embed_tokens

    def final_norm(self, model):
        return self._base(model).norm

    def lm_head(self, model):
        return model.lm_head

    def mlp(self, model, layer_idx):
        return self.layers(model)[layer_idx].mlp

    def post_attention_norm(self, model, layer_idx):
        return self.layers(model)[layer_idx].post_attention_layernorm

    def position_embeddings(self, model, hidden, position_ids):
        return self._base(model).rotary_emb(hidden, position_ids)

    def layer_types(self, config) -> List[str]:
        lt = _cfg(config, "layer_types")
        n = int(_cfg(config, "num_hidden_layers"))
        return list(lt) if lt else ["full_attention"] * n

    def rotary_module(self, model):
        return self._base(model).rotary_emb

    def layer_type(self, config, layer_idx):
        return self.layer_types(config)[layer_idx]

    def mask_for(self, config, layer_type, hidden, position_ids):
        from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask
        fn = create_sliding_window_causal_mask if layer_type == "sliding_attention" else create_causal_mask
        kw = dict(config=config, inputs_embeds=hidden, attention_mask=None, position_ids=position_ids)
        params = inspect.signature(fn).parameters
        if "cache" in params:  # transformers >= 5.2x
            kw["cache"] = None
        else:  # earlier 5.x (e.g. the 5.8 Databricks pin): explicit cache positions, keyword-only past_key_values
            kw["past_key_values"] = None
            if "cache_position" in params:
                kw["cache_position"] = torch.arange(hidden.shape[1], device=hidden.device)
        return fn(**kw)

    def layer_masks(self, model, hidden, position_ids):
        cache: Dict[str, Any] = {}
        out = []
        for t in self.layer_types(model.config):
            if t not in cache:
                cache[t] = self.mask_for(model.config, t, hidden, position_ids)
            out.append(cache[t])
        return out

    def call_block(self, block, hidden, mask, position_embeddings, position_ids):
        out = block(hidden, attention_mask=mask, position_ids=position_ids, position_embeddings=position_embeddings)
        return out[0] if isinstance(out, tuple) else out

    def build(self, config: Dict[str, Any]) -> nn.Module:
        """Instantiate a randomly initialised model from a config dict (eager attention)."""
        import transformers
        cfg = {k: v for k, v in dict(config).items() if not k.startswith("_")}
        mt = cfg.pop("model_type")
        for k in ("transformers_version", "architectures", "quantization_config"):
            cfg.pop(k, None)
        hf_cfg = transformers.AutoConfig.for_model(mt, **cfg)
        hf_cfg._attn_implementation = "eager"
        return transformers.AutoModelForCausalLM.from_config(hf_cfg, attn_implementation="eager")

    def describe(self, config):
        heads = int(_cfg(config, "num_attention_heads"))
        hidden = int(_cfg(config, "hidden_size"))
        rope = dict(_cfg(config, "rope_parameters") or _cfg(config, "rope_scaling") or {})
        theta = rope.get("rope_theta", _cfg(config, "rope_theta"))
        return {
            "family": self.family,
            "model_type": _cfg(config, "model_type"),
            "hidden_size": hidden,
            "num_layers": int(_cfg(config, "num_hidden_layers")),
            "num_attention_heads": heads,
            "num_key_value_heads": int(_cfg(config, "num_key_value_heads") or heads),
            "head_dim": int(_cfg(config, "head_dim") or hidden // heads),
            "intermediate_size": int(_cfg(config, "intermediate_size")),
            "vocab_size": int(_cfg(config, "vocab_size")),
            "norm": "rmsnorm",
            "qk_norm": False,
            "positional": {"type": "rope", "rope_type": rope.get("rope_type", "default"), "theta": theta},
            "attention": {"sinks": False, "layer_types": sorted(set(self.layer_types(config))),
                          "sliding_window": _cfg(config, "sliding_window")},
            "mlp": {"kind": "dense_swiglu"},
            "attention_bias": bool(_cfg(config, "attention_bias", False)),
            "tie_word_embeddings": bool(_cfg(config, "tie_word_embeddings", False)),
        }


@register_adapter("qwen3")
class Qwen3Adapter(HFDecoderAdapter):
    model_types = ("qwen3",)

    def describe(self, config):
        d = super().describe(config)
        d["qk_norm"] = True
        return d


@register_adapter("gpt_oss")
class GptOssAdapter(HFDecoderAdapter):
    model_types = ("gpt_oss",)

    def is_moe(self, model_or_config):
        return True

    def describe(self, config):
        d = super().describe(config)
        d["attention"]["sinks"] = True
        d["mlp"] = {"kind": "moe_swiglu_clamped",
                    "num_experts": int(_cfg(config, "num_local_experts")),
                    "top_k": int(_cfg(config, "num_experts_per_tok", _cfg(config, "experts_per_token", 0)) or 0),
                    "router": "softmax_over_topk", "swiglu_limit": float(_cfg(config, "swiglu_limit", 7.0)),
                    "expert_bias": True}
        d["attention_bias"] = bool(_cfg(config, "attention_bias", True))
        return d


@register_adapter("llama")
class LlamaAdapter(HFDecoderAdapter):
    model_types = ("llama",)


@register_adapter("mistral")
class MistralAdapter(HFDecoderAdapter):
    model_types = ("mistral",)

    def layer_types(self, config):
        # Mistral has no per-layer types: a set ``sliding_window`` applies to every layer.
        n = int(_cfg(config, "num_hidden_layers"))
        return ["sliding_attention" if _cfg(config, "sliding_window") else "full_attention"] * n


@dataclass
class FusionMember:
    """One source model in a fusion: model + tokenizer + adapter + a role name."""

    name: str
    model: nn.Module
    tokenizer: Any
    adapter: ModelAdapter = None  # type: ignore[assignment]
    meta: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if self.adapter is None:
            self.adapter = get_adapter(self.model)

    @property
    def hidden_size(self) -> int:
        return self.adapter.hidden_size(self.model)

    @property
    def num_layers(self) -> int:
        return self.adapter.num_layers(self.model)

    def describe(self) -> Dict[str, Any]:
        d = self.adapter.describe(self.model.config)
        tok = self.tokenizer
        d["tokenizer"] = tok.fingerprint() if hasattr(tok, "fingerprint") else repr(type(tok))
        return d
