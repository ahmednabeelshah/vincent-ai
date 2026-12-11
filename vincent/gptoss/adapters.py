"""Fine-tuning adapters for GPT-OSS: attention LoRA, router adaptation, sinks, and
low-rank adapters on the fused 3-D expert weights.

Why custom code: GPT-OSS experts are single parameters ``gate_up_proj [E, H, 2I]`` and
``down_proj [E, I, H]`` (or packed MXFP4 buffers), not ``nn.Linear`` modules, so PEFT
LoRA and bitsandbytes wrappers cannot target them. Attention projections are
``nn.Linear`` with biases and are wrapped here with a plain LoRA that keeps the frozen
bias.

Scopes (``AdapterConfig.scope``):
  attention   LoRA on q/k/v/o of every layer (optionally sinks trainable)
  experts     per-expert LoRA on gate_up and down of every MoE layer
  shared      one LoRA pair per layer shared by all experts (applied to every routed token)
  router      router weight/bias trainable (full; 92k params per layer)
  combined    attention + experts (+ router if ``train_router``)
All adapters start as an exact no-op: B matrices are zero, router deltas are zero.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence

import torch
from torch import nn
from torch.nn import functional as F

from vincent.gptoss.mxfp4 import MXFP4Experts, swiglu_gate

SCOPES = ("attention", "experts", "shared", "router", "combined")
ATTN_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj")


@dataclass
class AdapterConfig:
    scope: str = "attention"
    rank: int = 16
    alpha: float = 32.0
    expert_rank: int = 8
    expert_alpha: float = 16.0
    dropout: float = 0.0
    attn_targets: Sequence[str] = ATTN_TARGETS
    train_router: bool = False
    train_sinks: bool = False
    layers: Optional[Sequence[int]] = None        # None = all layers
    experts: Optional[Sequence[int]] = None       # restrict expert adapters to these experts
    seed: int = 0

    def __post_init__(self):
        if self.scope not in SCOPES:
            raise ValueError(f"unknown scope {self.scope!r}; choose from {SCOPES}")
        if self.rank <= 0 or self.expert_rank <= 0:
            raise ValueError("ranks must be positive")

    @property
    def wants_attention(self) -> bool:
        return self.scope in ("attention", "combined")

    @property
    def wants_experts(self) -> bool:
        return self.scope in ("experts", "combined")

    @property
    def wants_router(self) -> bool:
        return self.scope == "router" or self.train_router

    def to_json(self) -> Dict:
        d = asdict(self)
        d["attn_targets"] = list(self.attn_targets)
        return d


class LoRALinear(nn.Module):
    """Frozen ``nn.Linear`` (bias kept) + scaled low-rank update; exact no-op at init."""

    def __init__(self, base: nn.Linear, rank: int, alpha: float, dropout: float = 0.0, generator=None):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.rank, self.scaling = rank, alpha / rank
        dev, dt = base.weight.device, torch.float32
        self.lora_A = nn.Parameter(torch.empty(rank, base.in_features, device=dev, dtype=dt))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank, device=dev, dtype=dt))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5), generator=generator)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    @property
    def weight(self):
        return self.base.weight

    @property
    def bias(self):
        return self.base.bias

    @property
    def in_features(self):
        return self.base.in_features

    @property
    def out_features(self):
        return self.base.out_features

    def forward(self, x):
        y = self.base(x)
        d = F.linear(F.linear(self.dropout(x).to(self.lora_A.dtype), self.lora_A), self.lora_B) * self.scaling
        return y + d.to(y.dtype)

    def delta_weight(self) -> torch.Tensor:
        return (self.lora_B @ self.lora_A) * self.scaling

    @torch.no_grad()
    def merged(self) -> nn.Linear:
        lin = nn.Linear(self.in_features, self.out_features, bias=self.base.bias is not None,
                        device=self.base.weight.device, dtype=self.base.weight.dtype)
        lin.weight.copy_((self.base.weight.float() + self.delta_weight()).to(lin.weight.dtype))
        if self.base.bias is not None:
            lin.bias.copy_(self.base.bias)
        return lin


class ExpertLoRA(nn.Module):
    """Low-rank deltas for fused expert projections.

    gate_up delta for expert e: x @ A_gu[e] @ B_gu[e] * s   (A_gu [n,H,r], B_gu [n,r,2I])
    down    delta for expert e: h @ A_d[e]  @ B_d[e]  * s   (A_d  [n,I,r], B_d  [n,r,H])
    ``shared`` uses n=1 for all experts. ``experts`` restricts adaptation to a subset.
    """

    def __init__(self, num_experts: int, hidden: int, inter: int, rank: int, alpha: float, shared: bool = False,
                 experts: Optional[Sequence[int]] = None, generator=None, device=None):
        super().__init__()
        self.shared = shared
        self.num_experts = num_experts
        sel = list(range(num_experts)) if experts is None else sorted(set(int(e) for e in experts))
        if any(e < 0 or e >= num_experts for e in sel):
            raise ValueError("expert index out of range")
        self.adapted = sel
        slot = {e: (0 if shared else i) for i, e in enumerate(sel)}
        self.register_buffer("slot", torch.tensor([slot.get(e, -1) for e in range(num_experts)], dtype=torch.long), persistent=True)
        n = 1 if shared else len(sel)
        self.rank, self.scaling = rank, alpha / rank
        self.A_gu = nn.Parameter(torch.empty(n, hidden, rank, device=device))
        self.B_gu = nn.Parameter(torch.zeros(n, rank, 2 * inter, device=device))
        self.A_d = nn.Parameter(torch.empty(n, inter, rank, device=device))
        self.B_d = nn.Parameter(torch.zeros(n, rank, hidden, device=device))
        for a, fan_in in ((self.A_gu, hidden), (self.A_d, inter)):
            bound = 1.0 / math.sqrt(fan_in)
            with torch.no_grad():
                a.uniform_(-bound, bound, generator=generator)

    def forward(self, kind: str, e: int, x: torch.Tensor):
        k = int(self.slot[e])
        if k < 0:
            return torch.zeros((), dtype=x.dtype, device=x.device)
        A, B = (self.A_gu, self.B_gu) if kind == "gate_up" else (self.A_d, self.B_d)
        return ((x.to(A.dtype) @ A[k]) @ B[k] * self.scaling).to(x.dtype)

    def delta(self, kind: str, e: int) -> Optional[torch.Tensor]:
        k = int(self.slot[e])
        if k < 0:
            return None
        A, B = (self.A_gu, self.B_gu) if kind == "gate_up" else (self.A_d, self.B_d)
        return A[k] @ B[k] * self.scaling


class AdaptedDenseExperts(nn.Module):
    """Replacement for GptOssExperts (dense weights, frozen) with an ExpertLoRA hook.
    Forward math is identical to transformers' eager GptOssExperts."""

    def __init__(self, experts: nn.Module):
        super().__init__()
        self.gate_up_proj = experts.gate_up_proj
        self.gate_up_proj_bias = experts.gate_up_proj_bias
        self.down_proj = experts.down_proj
        self.down_proj_bias = experts.down_proj_bias
        for p in (self.gate_up_proj, self.gate_up_proj_bias, self.down_proj, self.down_proj_bias):
            p.requires_grad_(False)
        self.num_experts = experts.gate_up_proj.shape[0]
        self.hidden_size = experts.gate_up_proj.shape[1]
        self.intermediate_size = experts.down_proj.shape[1]
        self.alpha = getattr(experts, "alpha", 1.702)
        self.limit = getattr(experts, "limit", 7.0)
        self.adapter: Optional[ExpertLoRA] = None

    def forward(self, hidden_states, router_indices=None, routing_weights=None):
        out = torch.zeros_like(hidden_states)
        with torch.no_grad():
            mask = F.one_hot(router_indices, num_classes=self.num_experts).permute(2, 1, 0)
            hit = torch.greater(mask.sum(dim=(-1, -2)), 0).nonzero()
        for e_t in hit:
            e = int(e_t[0])
            pos, tok = torch.where(mask[e])
            x = hidden_states[tok]
            gu = x @ self.gate_up_proj[e] + self.gate_up_proj_bias[e]
            if self.adapter is not None:
                gu = gu + self.adapter("gate_up", e, x)
            h = swiglu_gate(gu, self.alpha, self.limit)
            y = h @ self.down_proj[e] + self.down_proj_bias[e]
            if self.adapter is not None:
                y = y + self.adapter("down", e, h)
            out.index_add_(0, tok, (y * routing_weights[tok, pos, None]).to(hidden_states.dtype))
        return out


def _layers(model) -> List[nn.Module]:
    return list(model.model.layers)


def apply_adapters(model: nn.Module, cfg: AdapterConfig) -> Dict[str, object]:
    """Freeze the model and attach adapters in place. Returns a summary with trainable counts."""
    for p in model.parameters():
        p.requires_grad_(False)
    gen = torch.Generator().manual_seed(cfg.seed)
    layers = _layers(model)
    idx = range(len(layers)) if cfg.layers is None else cfg.layers
    added: Dict[str, int] = {"attention_lora": 0, "expert_lora": 0, "router": 0, "sinks": 0}
    for i in idx:
        layer = layers[i]
        attn = layer.self_attn
        if cfg.wants_attention:
            for t in cfg.attn_targets:
                base = getattr(attn, t)
                if isinstance(base, LoRALinear):
                    raise RuntimeError(f"layer {i} {t} already adapted")
                lora = LoRALinear(base, cfg.rank, cfg.alpha, cfg.dropout, generator=gen)
                setattr(attn, t, lora)
                added["attention_lora"] += lora.lora_A.numel() + lora.lora_B.numel()
        if cfg.train_sinks:
            attn.sinks.requires_grad_(True)
            added["sinks"] += attn.sinks.numel()
        mlp = layer.mlp
        if cfg.wants_experts or cfg.scope == "shared":
            ex = mlp.experts
            if not isinstance(ex, (AdaptedDenseExperts, MXFP4Experts)):
                ex = AdaptedDenseExperts(ex)
                mlp.experts = ex
            if ex.adapter is not None:
                raise RuntimeError(f"layer {i} experts already adapted")
            ad = ExpertLoRA(ex.num_experts, ex.hidden_size, ex.intermediate_size, cfg.expert_rank, cfg.expert_alpha,
                            shared=(cfg.scope == "shared"), experts=cfg.experts, generator=gen,
                            device=ex.gate_up_proj_bias.device)
            ex.adapter = ad
            added["expert_lora"] += sum(p.numel() for p in ad.parameters())
        if cfg.wants_router:
            mlp.router.weight.requires_grad_(True)
            mlp.router.bias.requires_grad_(True)
            added["router"] += mlp.router.weight.numel() + mlp.router.bias.numel()
    # remember pre-training values of base tensors made trainable (router, sinks) for adapters_disabled
    model._vincent_base_trainables = {n: p.detach().clone() for n, p in model.named_parameters()
                                      if p.requires_grad and (n.endswith(("router.weight", "router.bias", "sinks")))}
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return {"config": cfg.to_json(), "added": added, "trainable": trainable, "total": total,
            "trainable_fraction": trainable / max(total, 1)}


class adapters_disabled:
    """Context manager: run the frozen base model (adapter scaling 0, router/sinks restored
    to their pre-training values). Exact: the base weights are never modified."""

    def __init__(self, model: nn.Module):
        self.model = model
        self._saved = []

    def __enter__(self):
        for m in self.model.modules():
            if isinstance(m, (LoRALinear, ExpertLoRA)):
                self._saved.append((m, "scaling", m.scaling))
                m.scaling = 0.0
        base = getattr(self.model, "_vincent_base_trainables", {})
        params = dict(self.model.named_parameters())
        self._swapped = {}
        with torch.no_grad():
            for n, t in base.items():
                self._swapped[n] = params[n].detach().clone()
                params[n].copy_(t)
        return self.model

    def __exit__(self, *exc):
        for m, attr, v in self._saved:
            setattr(m, attr, v)
        params = dict(self.model.named_parameters())
        with torch.no_grad():
            for n, t in self._swapped.items():
                params[n].copy_(t)
        return False


def adapter_state_dict(model: nn.Module) -> Dict[str, torch.Tensor]:
    """Only trainable tensors (adapters, and router/sinks when trained) plus expert slot maps."""
    sd = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
    for n, b in model.named_buffers():
        if n.endswith("adapter.slot"):
            sd[n] = b.clone()
    return sd


def load_adapter_state_dict(model: nn.Module, sd: Dict[str, torch.Tensor], strict: bool = True) -> None:
    params = dict(model.named_parameters())
    bufs = dict(model.named_buffers())
    want = {n for n, p in params.items() if p.requires_grad} | {n for n in bufs if n.endswith("adapter.slot")}
    if strict and set(sd) != want:
        missing, extra = sorted(want - set(sd)), sorted(set(sd) - want)
        raise KeyError(f"adapter state mismatch: missing={missing[:5]} extra={extra[:5]}")
    with torch.no_grad():
        for n, t in sd.items():
            tgt = params.get(n, bufs.get(n))
            if tgt is None or tgt.shape != t.shape:
                raise KeyError(f"cannot load {n}")
            tgt.copy_(t)


def _retention(old: torch.Tensor, new: torch.Tensor, d: torch.Tensor, acc: Dict[str, list], kind: str) -> None:
    """Relative part of the intended delta lost to rounding: ||(new - old) - d|| / ||d||."""
    dn = float(d.norm())
    if dn > 0:
        acc.setdefault(kind, []).append(float(((new.float() - old.float()) - d).norm()) / dn)


@torch.no_grad()
def merge_adapters(model: nn.Module) -> Dict[str, object]:
    """Fold attention LoRA into nn.Linear and expert LoRA into dense expert weights (in place).

    Every merged weight is rounded once: ``(W.float() + delta).to(W.dtype)``. In BF16 a delta element smaller than
    half a BF16 step of its weight is partly or wholly lost; ``delta_lost`` reports ||applied - delta|| / ||delta||
    per merged tensor (max and mean per kind), so the loss is measured, not assumed. The FP32 adapter export keeps
    the exact update. Packed MXFP4 experts cannot absorb a delta without requantizing; they are refused."""
    merged: Dict[str, object] = {"attention": 0, "experts": 0}
    lost: Dict[str, list] = {}
    for layer in _layers(model):
        attn = layer.self_attn
        for t in ATTN_TARGETS:
            m = getattr(attn, t)
            if isinstance(m, LoRALinear):
                new = m.merged()
                _retention(m.base.weight, new.weight, m.delta_weight(), lost, "attention")
                setattr(attn, t, new)
                merged["attention"] += 1
        ex = layer.mlp.experts
        if getattr(ex, "adapter", None) is not None:
            if isinstance(ex, MXFP4Experts):
                raise TypeError("merge into packed MXFP4 experts would requantize; dequantize to BF16 first")
            for e in range(ex.num_experts):
                d = ex.adapter.delta("gate_up", e)
                if d is None:
                    continue
                for name, delta in (("gate_up_proj", d), ("down_proj", ex.adapter.delta("down", e))):
                    w = getattr(ex, name)
                    old = w[e].clone()
                    w[e].copy_((w[e].float() + delta).to(w.dtype))
                    _retention(old, w[e], delta, lost, "experts")
            ex.adapter = None
            merged["experts"] += 1
    merged["delta_lost"] = {k: {"max": max(v), "mean": sum(v) / len(v), "tensors": len(v)} for k, v in lost.items()}
    return merged


def to_hf_experts(model: nn.Module) -> None:
    """After merging, swap AdaptedDenseExperts back to transformers GptOssExperts so the model
    saves/loads with the stock architecture."""
    from transformers.models.gpt_oss.modeling_gpt_oss import GptOssExperts
    for layer in _layers(model):
        ex = layer.mlp.experts
        if isinstance(ex, AdaptedDenseExperts):
            if ex.adapter is not None:
                raise RuntimeError("merge adapters before converting back")
            new = GptOssExperts(model.config)
            new.gate_up_proj, new.gate_up_proj_bias = ex.gate_up_proj, ex.gate_up_proj_bias
            new.down_proj, new.down_proj_bias = ex.down_proj, ex.down_proj_bias
            layer.mlp.experts = new


def trainable_parameter_plan(spec, cfg: AdapterConfig) -> Dict[str, int]:
    """Analytic trainable-parameter count for the full model (no allocation)."""
    L = spec.num_hidden_layers if cfg.layers is None else len(cfg.layers)
    h, q, kv = spec.hidden_size, spec.num_attention_heads * spec.head_dim, spec.num_key_value_heads * spec.head_dim
    io = {"q_proj": (h, q), "k_proj": (h, kv), "v_proj": (h, kv), "o_proj": (q, h)}
    attn = sum(cfg.rank * (i + o) for t, (i, o) in io.items() if t in cfg.attn_targets) if cfg.wants_attention else 0
    n_exp = spec.num_local_experts if cfg.experts is None else len(cfg.experts)
    I = spec.intermediate_size
    per_pair = cfg.expert_rank * (h + 2 * I) + cfg.expert_rank * (I + h)
    experts = 0
    if cfg.scope == "shared":
        experts = per_pair
    elif cfg.wants_experts:
        experts = n_exp * per_pair
    router = (h * spec.num_local_experts + spec.num_local_experts) if cfg.wants_router else 0
    sinks = spec.num_attention_heads if cfg.train_sinks else 0
    per_layer = attn + experts + router + sinks
    return {"attention": L * attn, "experts": L * experts, "router": L * router, "sinks": L * sinks,
            "total": L * per_layer}
