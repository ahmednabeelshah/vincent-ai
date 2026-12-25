"""Append-only, function-preserving global hidden-dimension growth.

Growth adds complete attention heads while retaining the original head dimension.
New-input connections to old outputs start at zero; added output subspaces are
trainable. RMSNorm is segment-local so original normalization remains unchanged.
Mutates only a disposable CPU model, never the immutable source checkpoint.
"""
from __future__ import annotations
import math
from typing import Iterable
import torch
from torch import nn
from torch.nn import functional as F


class SegmentedLinear(nn.Module):
    """Block-structured linear map preserving legacy weight/bias parameters."""
    def __init__(self, in_features: int, out_features: int, bias: bool = False):
        super().__init__()
        self.in_features, self.out_features = int(in_features), int(out_features)
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.empty(out_features)) if bias else None
        self.extra_weights, self.extra_biases = nn.ParameterDict(), nn.ParameterDict()
        self.input_segments, self.output_segments = [int(in_features)], [int(out_features)]
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            bound = 1 / math.sqrt(self.in_features)
            nn.init.uniform_(self.bias, -bound, bound)

    @classmethod
    def from_linear(cls, source: nn.Linear):
        obj = cls.__new__(cls)
        nn.Module.__init__(obj)
        obj.in_features, obj.out_features = source.in_features, source.out_features
        obj.weight, obj.bias = source.weight, source.bias
        obj.extra_weights, obj.extra_biases = nn.ParameterDict(), nn.ParameterDict()
        obj.input_segments, obj.output_segments = [source.in_features], [source.out_features]
        for key in ("_forward_hooks", "_forward_hooks_with_kwargs", "_forward_hooks_always_called",
                    "_forward_pre_hooks", "_forward_pre_hooks_with_kwargs", "_backward_hooks",
                    "_backward_pre_hooks", "_state_dict_hooks", "_load_state_dict_pre_hooks"):
            if hasattr(source, key):
                setattr(obj, key, getattr(source, key))
        obj.train(source.training)
        return obj

    def append_input_segment(self, size: int):
        if type(size) is not int or size <= 0:
            raise ValueError("INVALID_INPUT_SEGMENT")
        idx = len(self.input_segments)
        for oi, out_size in enumerate(self.output_segments):
            self.extra_weights[f"o{oi}_i{idx}"] = nn.Parameter(
                torch.zeros(out_size, size, dtype=self.weight.dtype, device=self.weight.device))
        self.input_segments.append(size)
        self.in_features += size

    def append_output_segment(self, size: int, generator: torch.Generator):
        if type(size) is not int or size <= 0:
            raise ValueError("INVALID_OUTPUT_SEGMENT")
        oi = len(self.output_segments)
        for ii, in_size in enumerate(self.input_segments):
            w = torch.empty(size, in_size, dtype=self.weight.dtype, device=self.weight.device)
            nn.init.xavier_uniform_(w, generator=generator)
            self.extra_weights[f"o{oi}_i{ii}"] = nn.Parameter(w)
        if self.bias is not None:
            self.extra_biases[f"o{oi}"] = nn.Parameter(
                torch.zeros(size, dtype=self.bias.dtype, device=self.bias.device))
        self.output_segments.append(size)
        self.out_features += size

    def forward(self, x):
        if x.shape[-1] != self.in_features:
            raise ValueError("SEGMENTED_LINEAR_INPUT_WIDTH")
        if len(self.input_segments) == len(self.output_segments) == 1:
            return F.linear(x, self.weight, self.bias)
        xs, ys = torch.split(x, self.input_segments, dim=-1), []
        for oi, _ in enumerate(self.output_segments):
            if oi == 0:
                y = F.linear(xs[0], self.weight, self.bias)
            else:
                bk = f"o{oi}"
                b = self.extra_biases[bk] if bk in self.extra_biases else None
                y = F.linear(xs[0], self.extra_weights[f"o{oi}_i0"], b)
            for ii in range(1, len(xs)):
                y = y + F.linear(xs[ii], self.extra_weights[f"o{oi}_i{ii}"], None)
            ys.append(y)
        return torch.cat(ys, dim=-1)


class SegmentedEmbedding(nn.Module):
    """Embedding with preserved legacy table and append-only trainable columns."""
    def __init__(self, source: nn.Embedding):
        super().__init__()
        if source.max_norm is not None or source.sparse:
            raise ValueError("UNSUPPORTED_EMBEDDING_OPTIONS")
        self.num_embeddings, self.embedding_dim = source.num_embeddings, source.embedding_dim
        self.weight, self.extra_weights = source.weight, nn.ParameterList()
        self.padding_idx, self.max_norm = source.padding_idx, source.max_norm
        self.norm_type, self.scale_grad_by_freq, self.sparse = source.norm_type, source.scale_grad_by_freq, source.sparse
        self.train(source.training)

    def append_segment(self, size: int, generator: torch.Generator):
        w = torch.empty(self.num_embeddings, size, dtype=self.weight.dtype, device=self.weight.device)
        nn.init.normal_(w, generator=generator)
        self.extra_weights.append(nn.Parameter(w))
        self.embedding_dim += size

    def forward(self, ids):
        parts = [F.embedding(ids, w, self.padding_idx, self.max_norm, self.norm_type,
                             self.scale_grad_by_freq, self.sparse)
                 for w in [self.weight, *self.extra_weights]]
        return torch.cat(parts, dim=-1) if len(parts) > 1 else parts[0]


class SegmentedRMSNorm(nn.Module):
    """Segment-local RMSNorm preserves the old denominator and learned scale."""
    def __init__(self, source: nn.Module):
        super().__init__()
        if not hasattr(source, "weight") or not hasattr(source, "eps"):
            raise ValueError("UNSUPPORTED_RMS_NORM")
        self.weight, self.eps = source.weight, float(source.eps)
        self.extra_weights = nn.ParameterList()
        self.segment_sizes = [source.weight.numel()]
        self.train(source.training)

    def append_segment(self, size: int):
        self.extra_weights.append(nn.Parameter(
            torch.ones(size, dtype=self.weight.dtype, device=self.weight.device)))
        self.segment_sizes.append(size)

    def forward(self, x):
        if x.shape[-1] != sum(self.segment_sizes):
            raise ValueError("SEGMENTED_RMS_NORM_WIDTH")
        if len(self.segment_sizes) == 1:
            return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps) * self.weight
        xs = torch.split(x, self.segment_sizes, dim=-1)
        return torch.cat([
            part * torch.rsqrt(part.pow(2).mean(dim=-1, keepdim=True) + self.eps) * w
            for part, w in zip(xs, [self.weight, *self.extra_weights])
        ], dim=-1)


def _linear(parent, name):
    m = getattr(parent, name)
    if not isinstance(m, SegmentedLinear):
        if not isinstance(m, nn.Linear):
            raise ValueError("GLOBAL_WIDTH_UNSUPPORTED_LINEAR")
        m = SegmentedLinear.from_linear(m)
        setattr(parent, name, m)
    return m


def _norm(parent, name):
    m = getattr(parent, name)
    if not isinstance(m, SegmentedRMSNorm):
        m = SegmentedRMSNorm(m)
        setattr(parent, name, m)
    return m


def _embedding(parent, name):
    m = getattr(parent, name)
    if not isinstance(m, SegmentedEmbedding):
        if not isinstance(m, nn.Embedding):
            raise ValueError("GLOBAL_WIDTH_UNSUPPORTED_EMBEDDING")
        m = SegmentedEmbedding(m)
        setattr(parent, name, m)
    return m


def extend_peer_hidden(peer: nn.Module, size: int, generator: torch.Generator):
    """Extend one native peer or every base/expert block in a routed bank."""
    if hasattr(peer, "base") and hasattr(peer, "blocks"):
        extend_peer_hidden(peer.base, size, generator)
        for block in peer.blocks:
            extend_peer_hidden(block, size, generator)
        return
    if not all(hasattr(peer, n) for n in ("in_bridge", "out_bridge", "branch_norm")):
        raise ValueError("GLOBAL_WIDTH_UNSUPPORTED_PEER")
    _linear(peer, "in_bridge").append_input_segment(size)
    _linear(peer, "out_bridge").append_output_segment(size, generator)
    _norm(peer, "branch_norm").append_segment(size)
    if hasattr(peer, "d_model"):
        peer.d_model += size


def _extend_model_segment(model, size: int, seed: int):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    _embedding(model, "embed").append_segment(size, gen)
    for layer in model.layers:
        _norm(layer, "attn_norm").append_segment(size)
        _norm(layer, "moe_norm").append_segment(size)
        attn = layer.attn
        _linear(attn, "q_proj").append_input_segment(size)
        _linear(attn, "q_proj").append_output_segment(size, gen)
        _linear(attn, "kv_down").append_input_segment(size)
        _linear(attn, "k_up").append_output_segment(size, gen)
        _linear(attn, "v_up").append_output_segment(size, gen)
        _linear(attn, "o_proj").append_input_segment(size)
        _linear(attn, "o_proj").append_output_segment(size, gen)
        _linear(layer, "router").append_input_segment(size)
        for peer in layer.peers:
            extend_peer_hidden(peer, size, gen)
    _norm(model, "final_norm").append_segment(size)
    _linear(model, "lm_head").append_input_segment(size)
    memory = getattr(model, "unified_memory", None)
    if memory is not None:
        extend = getattr(memory, "extend_hidden_segment", None)
        if not callable(extend):
            raise ValueError("GLOBAL_WIDTH_UNSUPPORTED_MEMORY_EXTENSION")
        extend(size, gen)
    for name, overlay in model.named_children():
        if name.startswith(("unified_growth_", "unified_residual_")):
            extend = getattr(overlay, "extend_hidden_segment", None)
            if not callable(extend):
                raise ValueError("GLOBAL_WIDTH_UNSUPPORTED_OVERLAY_ADAPTER")
            extend(size, gen)


def _set_peer_width(peer, width: int):
    if hasattr(peer, "base") and hasattr(peer, "blocks"):
        _set_peer_width(peer.base, width)
        for block in peer.blocks:
            _set_peer_width(block, width)
    elif hasattr(peer, "d_model"):
        peer.d_model = width


def restore_hidden_dimensions(model, segments: list[int], seeds: list[int]):
    """Rebuild append-only topology before strict checkpoint state loading."""
    if (type(segments) is not list or not segments or any(type(v) is not int or v <= 0 for v in segments)
            or type(seeds) is not list or len(seeds) != len(segments) - 1
            or any(type(v) is not int or not 0 <= v < 2**32 for v in seeds)):
        raise ValueError("INVALID_HIDDEN_DIMENSION_MANIFEST")
    base_width, base_heads = int(model.d_model), int(model.num_heads)
    if base_width % base_heads:
        raise ValueError("GLOBAL_WIDTH_HEAD_ALIGNMENT")
    head_dim = base_width // base_heads
    if segments[0] != base_width or any(v % head_dim for v in segments[1:]):
        raise ValueError("GLOBAL_WIDTH_BASE_MISMATCH")
    for size, seed in zip(segments[1:], seeds):
        _extend_model_segment(model, size, seed)
    model._base_d_model, model._base_num_heads = base_width, base_heads
    model._hidden_dim_segments, model._hidden_expansion_seeds = list(segments), list(seeds)
    model.d_model, model.num_heads = sum(segments), sum(segments) // head_dim
    for layer in model.layers:
        layer.d_model = model.d_model
        layer.attn.d_model, layer.attn.num_heads = model.d_model, model.num_heads
        for peer in layer.peers:
            _set_peer_width(peer, model.d_model)
    return model


@torch.no_grad()
def expand_global_hidden(model, additional_heads: int, *, seed: int, probe_ids: torch.Tensor,
                         atol: float = 1e-5, rtol: float = 1e-5) -> dict:
    """Append whole heads to a disposable CPU graph and assert old-function parity."""
    if (type(additional_heads) is not int or additional_heads <= 0 or type(seed) is not int or
            not 0 <= seed < 2**32 or not isinstance(probe_ids, torch.Tensor) or
            probe_ids.dtype != torch.long or probe_ids.device.type != "cpu" or
            probe_ids.ndim != 2 or probe_ids.numel() == 0):
        raise ValueError("INVALID_GLOBAL_WIDTH_REQUEST")
    if any(p.device.type != "cpu" or p.dtype != torch.float32 for p in model.parameters()):
        raise ValueError("GLOBAL_WIDTH_REQUIRES_FP32_CPU")
    if getattr(model, "unified_memory", None) is not None and not callable(
            getattr(model.unified_memory, "extend_hidden_segment", None)):
        raise ValueError("GLOBAL_WIDTH_UNSUPPORTED_MEMORY_EXTENSION")
    overlays = [module for name, module in model.named_children()
                if name.startswith(("unified_growth_", "unified_residual_"))]
    hooks = getattr(model.lm_head, "_forward_pre_hooks", {})
    if len(hooks) != len(overlays) or any(not callable(getattr(m, "extend_hidden_segment", None)) for m in overlays):
        raise ValueError("GLOBAL_WIDTH_OVERLAY_ADAPTER_REQUIRED")
    old_width, old_heads = int(model.d_model), int(model.num_heads)
    if old_width <= 0 or old_heads <= 0 or old_width % old_heads:
        raise ValueError("INVALID_NATIVE_HEAD_LAYOUT")
    head_dim, delta = old_width // old_heads, additional_heads * (old_width // old_heads)
    if old_width + delta > 2**20 or old_heads + additional_heads > 2**16:
        raise ValueError("GLOBAL_WIDTH_SHAPE_BOUND")
    if probe_ids.min().item() < 0 or probe_ids.max().item() >= int(model.vocab_size):
        raise ValueError("GLOBAL_WIDTH_PROBE_TOKEN_RANGE")
    was_training = model.training
    model.eval()
    before = model(probe_ids)
    old_params = list(model.named_parameters())
    old_ids, old_shapes = ({n: id(p) for n, p in old_params},
                           {n: tuple(p.shape) for n, p in old_params})
    try:
        _extend_model_segment(model, delta, seed)
        segments = list(getattr(model, "_hidden_dim_segments", [old_width])) + [delta]
        seeds = list(getattr(model, "_hidden_expansion_seeds", [])) + [seed]
        model._hidden_dim_segments, model._hidden_expansion_seeds = segments, seeds
        model._base_d_model = int(getattr(model, "_base_d_model", old_width))
        model._base_num_heads = int(getattr(model, "_base_num_heads", old_heads))
        model.d_model, model.num_heads = old_width + delta, old_heads + additional_heads
        model.config.update({"hidden_dim_segments": segments, "hidden_expansion_seeds": seeds,
            "base_d_model": model._base_d_model, "base_num_heads": model._base_num_heads,
            "d_model": model.d_model, "num_heads": model.num_heads})
        for layer in model.layers:
            layer.d_model = model.d_model
            layer.attn.d_model, layer.attn.num_heads = model.d_model, model.num_heads
            for peer in layer.peers:
                _set_peer_width(peer, model.d_model)
        current = dict(model.named_parameters())
        if any(n not in current or id(current[n]) != old_ids[n] or
               tuple(current[n].shape) != old_shapes[n] for n in old_ids):
            raise RuntimeError("GLOBAL_WIDTH_PARENT_PARAMETER_MIGRATION")
        after = model(probe_ids)
        oh, nh = before["hidden"], after["hidden"][..., :old_width]
        if (not torch.allclose(before["logits"], after["logits"], atol=atol, rtol=rtol) or
                not torch.allclose(oh, nh, atol=atol, rtol=rtol) or
                not torch.allclose(before["aux_loss"], after["aux_loss"], atol=atol, rtol=rtol)):
            raise RuntimeError("GLOBAL_WIDTH_FUNCTION_PRESERVATION_FAILED")
        old_r, new_r = before["routing_weights"], after["routing_weights"]
        if old_r.keys() != new_r.keys() or any(
                not math.isclose(old_r[k], new_r[k], rel_tol=rtol, abs_tol=atol) for k in old_r):
            raise RuntimeError("GLOBAL_WIDTH_ROUTING_PRESERVATION_FAILED")
        old_n = sum(p.numel() for _, p in old_params)
        new_n = sum(p.numel() for p in model.parameters())
        return {"status": "PARITY_PASS", "before_width": old_width, "after_width": model.d_model,
            "before_heads": old_heads, "after_heads": model.num_heads, "head_dim": head_dim,
            "segments": segments, "additional_trainable_parameters": new_n-old_n,
            "parameter_coefficients_before": old_n, "parameter_coefficients_after": new_n,
            "max_abs_logit_difference": float((before["logits"]-after["logits"]).abs().max().item()),
            "max_abs_old_hidden_difference": float((oh-nh).abs().max().item()),
            "aux_loss_difference": abs(float(before["aux_loss"])-float(after["aux_loss"])),
            "routing_preserved": True, "old_parameter_objects_preserved": True,
            "position_encoding": "same_per_head_rope_head_dimension",
            "training_performed": False, "checkpoint_written": False}
    finally:
        model.train(was_training)


def _branch_rows(peer: nn.Module) -> Iterable[nn.Module]:
    if hasattr(peer, "base") and hasattr(peer, "blocks"):
        yield from _branch_rows(peer.base)
        for block in peer.blocks:
            yield from _branch_rows(block)
    else:
        yield peer


def architecture_descriptor(model: nn.Module, *, max_added_parameters: int,
                            parent_parameter_coefficients: int | None = None,
                            parent_persistent_coefficients: int | None = None) -> dict:
    """Derive exact hidden-growth cost metadata from a live native graph."""
    if type(max_added_parameters) is not int or max_added_parameters <= 0:
        raise ValueError("INVALID_GLOBAL_WIDTH_BUDGET")
    branches = [b for l in model.layers for p in l.peers for b in _branch_rows(p)]
    if not branches or any(not all(hasattr(b, k) for k in ("in_bridge", "out_bridge", "branch_norm"))
                           for b in branches):
        raise ValueError("GLOBAL_WIDTH_GRAPH_INVENTORY_UNSUPPORTED")
    params, state = dict(model.named_parameters()), model.state_dict()
    persistent = sum(t.numel() for n, t in state.items() if n not in params and not n.endswith("_scale"))
    parameter_count = sum(p.numel() for p in params.values())
    if parent_parameter_coefficients is not None:
        if type(parent_parameter_coefficients) is not int or parent_parameter_coefficients <= 0:
            raise ValueError("INVALID_SEMANTIC_PARAMETER_INVENTORY")
        parameter_count = parent_parameter_coefficients
    if parent_persistent_coefficients is not None:
        if type(parent_persistent_coefficients) is not int or parent_persistent_coefficients < 0:
            raise ValueError("INVALID_SEMANTIC_PERSISTENT_INVENTORY")
        persistent = parent_persistent_coefficients
    return {"width": int(model.d_model), "heads": int(model.num_heads), "layers": len(model.layers),
        "parameter_coefficients": parameter_count,
        "persistent_coefficients": persistent, "max_added_parameters": max_added_parameters,
        "head_dim": int(model.d_model // model.num_heads), "kv_latent_dim": int(model.kv_latent_dim),
        "vocab_size": int(model.vocab_size),
        "router_width_total": sum(l.router.out_features for l in model.layers),
        "peer_in_features": sum(b.in_bridge.out_features for b in branches),
        "peer_out_features": sum(b.out_bridge.in_features for b in branches),
        "peer_branch_norms": len(branches)}
