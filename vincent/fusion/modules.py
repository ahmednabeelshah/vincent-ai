"""Fused architectures: one ``nn.Module``, one state dict, trainable end to end.

* **Bridge** (``BridgeSpec``): at chosen receiver layers the residual stream receives the
  donor's hidden states through a gated additive adapter (causally gathered donor state
  -> RMSNorm -> projection) or gated cross-attention (receiver queries, donor keys and
  values, character-offset causal mask). Gates start at 0, so the fused model computes
  exactly the receiver's function at initialisation.
* **Expert transplantation** (``TransplantSpec``): a receiver MoE layer gains donor dense
  MLP blocks as extra experts behind in/out projections. ``gated`` mode adds a separate
  router head over the new experts and a zero-initialised output gate; ``joint_topk``
  mode extends the router matrix so new experts compete in the same top-k, with new rows
  initialised (zero weights, large negative bias) so routing is unchanged at init.
* **Layer interleaving** (``InterleaveSpec``): a donor decoder block (with its own norm,
  attention variant and positional scheme) runs inside the receiver stack between
  projections, added through a zero-initialised residual gate.
"""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch import nn

from vincent.fusion.adapters import FusionMember, ModelAdapter, config_dict, get_adapter
from vincent.fusion.tokenization import causal_alignment, encode_batch


class FusionSpecError(ValueError):
    """Invalid fusion specification (unknown member, bad layer index, dimension mismatch)."""


class ProjectionDimError(FusionSpecError):
    """A projection's shape does not match the hidden sizes it connects."""


@dataclass
class BridgeSpec:
    recv_layer: int
    donor: str
    donor_layer: int
    kind: str = "additive"        # "additive" | "xattn"
    heads: int = 4
    gate_init: float = 0.0


@dataclass
class TransplantSpec:
    recv_layer: int
    donor: str
    donor_layers: List[int]
    mode: str = "gated"           # "gated" | "joint_topk"
    new_top_k: int = 1
    bias_init: float = -30.0
    gate_init: float = 0.0


@dataclass
class InterleaveSpec:
    after_recv_layer: int
    donor: str
    donor_layer: int
    gate_init: float = 0.0


@dataclass
class FusionSpec:
    receiver: str
    bridges: List[BridgeSpec] = field(default_factory=list)
    transplants: List[TransplantSpec] = field(default_factory=list)
    interleaves: List[InterleaveSpec] = field(default_factory=list)

    def runtime_donors(self) -> List[str]:
        return sorted({b.donor for b in self.bridges})

    def all_donors(self) -> List[str]:
        return sorted({b.donor for b in self.bridges} | {t.donor for t in self.transplants}
                      | {i.donor for i in self.interleaves})

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "FusionSpec":
        try:
            return cls(receiver=d["receiver"], bridges=[BridgeSpec(**b) for b in d.get("bridges", [])],
                       transplants=[TransplantSpec(**t) for t in d.get("transplants", [])],
                       interleaves=[InterleaveSpec(**i) for i in d.get("interleaves", [])])
        except (KeyError, TypeError) as e:
            raise FusionSpecError(f"malformed fusion spec: {e}") from e


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        xf = x.float()
        return (self.weight * xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)).to(x.dtype)


def _check_linear(lin: nn.Linear, d_in: int, d_out: int, what: str) -> None:
    if lin.in_features != d_in or lin.out_features != d_out:
        raise ProjectionDimError(f"{what}: projection is {lin.in_features}->{lin.out_features}, "
                                 f"expected {d_in}->{d_out}")


def set_linear(lin: nn.Linear, w: torch.Tensor, b: Optional[torch.Tensor] = None, what: str = "projection") -> None:
    """Copy (W, b) into ``lin`` after validating shapes."""
    if tuple(w.shape) != (lin.out_features, lin.in_features):
        raise ProjectionDimError(f"{what}: weight {tuple(w.shape)} does not fit {lin.in_features}->{lin.out_features}")
    if b is not None and lin.bias is not None and tuple(b.shape) != (lin.out_features,):
        raise ProjectionDimError(f"{what}: bias {tuple(b.shape)} does not fit {lin.out_features}")
    with torch.no_grad():
        lin.weight.copy_(w)
        if b is not None and lin.bias is not None:
            lin.bias.copy_(b)


class GatedAdditiveBridge(nn.Module):
    """h_recv <- h_recv + tanh(gate) * W(RMSNorm(donor state of the last causally visible donor token))."""

    def __init__(self, d_donor: int, d_recv: int, gate_init: float = 0.0):
        super().__init__()
        self.d_donor, self.d_recv = d_donor, d_recv
        self.norm = RMSNorm(d_donor)
        self.proj = nn.Linear(d_donor, d_recv)
        nn.init.normal_(self.proj.weight, std=d_donor ** -0.5)
        nn.init.zeros_(self.proj.bias)
        self.gate = nn.Parameter(torch.full((1,), float(gate_init)))

    def forward(self, h: torch.Tensor, donor_h: torch.Tensor, index: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        if donor_h.shape[-1] != self.d_donor or h.shape[-1] != self.d_recv:
            raise ProjectionDimError(f"bridge expects donor {self.d_donor} / receiver {self.d_recv}, got "
                                     f"{donor_h.shape[-1]} / {h.shape[-1]}")
        valid = (index >= 0).unsqueeze(-1)
        g = torch.gather(donor_h, 1, index.clamp(min=0).unsqueeze(-1).expand(-1, -1, donor_h.shape[-1]))
        delta = self.proj(self.norm(g)) * valid.to(h.dtype)
        return h + torch.tanh(self.gate) * delta


class GatedCrossAttentionBridge(nn.Module):
    """Receiver queries attend over donor states under the char-offset causal mask."""

    def __init__(self, d_donor: int, d_recv: int, heads: int = 4, gate_init: float = 0.0):
        super().__init__()
        if d_recv % heads:
            raise ProjectionDimError(f"receiver width {d_recv} not divisible by {heads} heads")
        self.d_donor, self.d_recv, self.heads, self.hd = d_donor, d_recv, heads, d_recv // heads
        self.q_norm, self.kv_norm = RMSNorm(d_recv), RMSNorm(d_donor)
        self.q = nn.Linear(d_recv, d_recv, bias=False)
        self.k = nn.Linear(d_donor, d_recv, bias=False)
        self.v = nn.Linear(d_donor, d_recv, bias=False)
        self.o = nn.Linear(d_recv, d_recv, bias=False)
        self.gate = nn.Parameter(torch.full((1,), float(gate_init)))

    def forward(self, h, donor_h, index, mask):
        if donor_h.shape[-1] != self.d_donor or h.shape[-1] != self.d_recv:
            raise ProjectionDimError(f"cross-attention expects donor {self.d_donor} / receiver {self.d_recv}, got "
                                     f"{donor_h.shape[-1]} / {h.shape[-1]}")
        B, T, _ = h.shape
        Td = donor_h.shape[1]
        q = self.q(self.q_norm(h)).view(B, T, self.heads, self.hd).transpose(1, 2)
        kv = self.kv_norm(donor_h)
        k = self.k(kv).view(B, Td, self.heads, self.hd).transpose(1, 2)
        v = self.v(kv).view(B, Td, self.heads, self.hd).transpose(1, 2)
        att = (q @ k.transpose(-1, -2)) * self.hd ** -0.5
        m = mask.unsqueeze(1)
        att = att.masked_fill(~m, torch.finfo(att.dtype).min)
        p = torch.softmax(att, -1) * m.any(-1, keepdim=True).to(att.dtype)
        out = (p @ v).transpose(1, 2).reshape(B, T, self.d_recv)
        return h + torch.tanh(self.gate) * self.o(out)


class TransplantedExpert(nn.Module):
    """in_proj -> donor post-attention RMSNorm -> donor dense MLP -> out_proj."""

    def __init__(self, donor_norm: nn.Module, donor_mlp: nn.Module, d_recv: int, d_donor: int):
        super().__init__()
        self.in_proj = nn.Linear(d_recv, d_donor)
        self.norm = donor_norm
        self.mlp = donor_mlp
        self.out_proj = nn.Linear(d_donor, d_recv)
        nn.init.normal_(self.in_proj.weight, std=d_recv ** -0.5)
        nn.init.zeros_(self.in_proj.bias)
        nn.init.normal_(self.out_proj.weight, std=d_donor ** -0.5)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, x):
        y = self.mlp(self.norm(self.in_proj(x)))
        return self.out_proj(y[0] if isinstance(y, tuple) else y)


class TransplantedMoE(nn.Module):
    """Receiver MoE block extended with transplanted dense experts. Returns ``(out, router_scores)``
    like the original MoE block so it drops into the receiver's decoder layer unchanged."""

    def __init__(self, base_mlp: nn.Module, experts: Sequence[TransplantedExpert], d_recv: int, mode: str = "gated",
                 new_top_k: int = 1, bias_init: float = -30.0, gate_init: float = 0.0):
        super().__init__()
        if mode not in ("gated", "joint_topk"):
            raise FusionSpecError(f"unknown transplant mode {mode!r}")
        self.base, self.new_experts, self.mode = base_mlp, nn.ModuleList(experts), mode
        K = len(experts)
        self.num_base = int(base_mlp.router.num_experts)
        self.top_k = int(base_mlp.router.top_k)
        self.new_top_k = min(new_top_k, K)
        self.router_ext = nn.Linear(d_recv, K)
        nn.init.zeros_(self.router_ext.weight)
        nn.init.constant_(self.router_ext.bias, bias_init if mode == "joint_topk" else 0.0)
        self.gate = nn.Parameter(torch.full((1,), float(gate_init)))
        self.last_router_logits: Optional[torch.Tensor] = None
        self.last_new_usage: Optional[torch.Tensor] = None

    def forward(self, x):
        B, T, H = x.shape
        flat = x.reshape(-1, H)
        if self.mode == "gated":
            out, scores = self.base(x)
            lg = self.router_ext(flat)
            tv, ti = torch.topk(lg, self.new_top_k, dim=-1)
            w = torch.zeros_like(lg).scatter(1, ti, torch.softmax(tv, -1))
            new = sum(w[:, k:k + 1] * e(flat) for k, e in enumerate(self.new_experts))
            self.last_router_logits = lg
            self.last_new_usage = (w > 0).float().mean(0).detach()
            return out + torch.tanh(self.gate) * new.view(B, T, H), scores
        router = self.base.router
        base_logits = F.linear(flat, router.weight, router.bias)
        logits = torch.cat([base_logits, self.router_ext(flat)], -1)
        tv, ti = torch.topk(logits, self.top_k, dim=-1)
        w = torch.softmax(tv, dim=1, dtype=tv.dtype)
        is_base = ti < self.num_base
        out = self.base.experts(flat, torch.where(is_base, ti, torch.zeros_like(ti)),
                                torch.where(is_base, w, torch.zeros_like(w)))
        self.last_router_logits = logits
        usage = []
        for k, e in enumerate(self.new_experts):
            wk = (w * (ti == self.num_base + k).to(w.dtype)).sum(-1)
            usage.append((wk > 0).float().mean())
            if bool((wk > 0).any()):
                out = out + wk.unsqueeze(-1) * e(flat)
        self.last_new_usage = torch.stack(usage).detach()
        return out.view(B, T, H), w


class InterleavedBlock(nn.Module):
    """h <- h + tanh(gate) * P_out(block(P_in h) - P_in h), donor block in its own scheme."""

    def __init__(self, donor: FusionMember, donor_layer: int, d_recv: int, gate_init: float = 0.0):
        super().__init__()
        a = donor.adapter
        self.adapter_family = a.family
        self.block = copy.deepcopy(a.layers(donor.model)[donor_layer])
        self.rotary = copy.deepcopy(a.rotary_module(donor.model))
        self.donor_config = copy.deepcopy(donor.model.config)
        self.layer_type = a.layer_type(donor.model.config, donor_layer)
        d_donor = donor.hidden_size
        self.p_in = nn.Linear(d_recv, d_donor)
        self.p_out = nn.Linear(d_donor, d_recv)
        nn.init.normal_(self.p_in.weight, std=d_recv ** -0.5)
        nn.init.zeros_(self.p_in.bias)
        nn.init.normal_(self.p_out.weight, std=d_donor ** -0.5)
        nn.init.zeros_(self.p_out.bias)
        self.gate = nn.Parameter(torch.full((1,), float(gate_init)))

    def forward(self, h, position_ids):
        a = get_adapter(self.adapter_family)
        x = self.p_in(h)
        pe = self.rotary(x, position_ids)
        mask = a.mask_for(self.donor_config, self.layer_type, x, position_ids)
        y = a.call_block(self.block, x, mask, pe, position_ids)
        return h + torch.tanh(self.gate) * self.p_out(y - x)


@dataclass
class FusionInputs:
    recv_ids: torch.Tensor
    recv_ends: torch.Tensor
    donor_ids: Dict[str, torch.Tensor]
    align_index: Dict[str, torch.Tensor]
    align_mask: Dict[str, torch.Tensor]


class FusedModel(nn.Module):
    """Single network built from a receiver and donors according to a ``FusionSpec``.

    The receiver's tokenizer and LM head define the fused model's input/output space.
    Donors referenced by bridges stay resident and run on their own tokenization of the
    same text; donors used only for transplantation/interleaving contribute copied blocks.
    """

    def __init__(self, members: Dict[str, FusionMember], spec: FusionSpec, copy_sources: bool = True):
        super().__init__()
        if spec.receiver not in members:
            raise FusionSpecError(f"receiver {spec.receiver!r} not among members {sorted(members)}")
        for d in spec.all_donors():
            if d not in members:
                raise FusionSpecError(f"donor {d!r} not among members {sorted(members)}")
            if d == spec.receiver:
                raise FusionSpecError("a model cannot be its own donor")
        self.spec = spec
        self.member_info = {n: {"family": m.adapter.family, "config": config_dict(m.model.config),
                                "hidden_size": m.hidden_size, "num_layers": m.num_layers} for n, m in members.items()}
        self.source_fingerprints = {n: m.adapter.fingerprint(m.model) for n, m in members.items()}
        self.tokenizers = {n: m.tokenizer for n, m in members.items()}
        self.adapters: Dict[str, ModelAdapter] = {n: m.adapter for n, m in members.items()}
        cp = copy.deepcopy if copy_sources else (lambda x: x)
        recv = members[spec.receiver]
        self.receiver = cp(recv.model)
        self.donors = nn.ModuleDict({d: cp(members[d].model) for d in spec.runtime_donors()})
        ra = recv.adapter
        d_recv, n_recv = recv.hidden_size, recv.num_layers

        self.bridges = nn.ModuleDict()
        for k, b in enumerate(spec.bridges):
            dm = members[b.donor]
            self._check_layer(b.recv_layer, n_recv, "bridge receiver layer")
            self._check_layer(b.donor_layer, dm.num_layers, "bridge donor layer")
            if b.kind == "additive":
                mod = GatedAdditiveBridge(dm.hidden_size, d_recv, b.gate_init)
            elif b.kind == "xattn":
                mod = GatedCrossAttentionBridge(dm.hidden_size, d_recv, b.heads, b.gate_init)
            else:
                raise FusionSpecError(f"unknown bridge kind {b.kind!r}")
            self.bridges[str(k)] = mod

        for k, t in enumerate(spec.transplants):
            self._check_layer(t.recv_layer, n_recv, "transplant receiver layer")
            if not ra.is_moe(self.receiver):
                raise FusionSpecError(f"expert transplantation needs an MoE receiver; {ra.family} is dense")
            dm = members[t.donor]
            experts = []
            for dl in t.donor_layers:
                self._check_layer(dl, dm.num_layers, "transplant donor layer")
                experts.append(TransplantedExpert(copy.deepcopy(dm.adapter.post_attention_norm(dm.model, dl)),
                                                  copy.deepcopy(dm.adapter.mlp(dm.model, dl)), d_recv, dm.hidden_size))
            layer = ra.layers(self.receiver)[t.recv_layer]
            moe = TransplantedMoE(layer.mlp, experts, d_recv, t.mode, t.new_top_k, t.bias_init, t.gate_init)
            layer.mlp = moe   # lives inside the receiver stack; reached via transplant_modules()

        self.interleaves = nn.ModuleDict()
        for k, il in enumerate(spec.interleaves):
            self._check_layer(il.after_recv_layer, n_recv, "interleave receiver layer")
            dm = members[il.donor]
            self._check_layer(il.donor_layer, dm.num_layers, "interleave donor layer")
            self.interleaves[str(k)] = InterleavedBlock(dm, il.donor_layer, d_recv, il.gate_init)

    @staticmethod
    def _check_layer(i: int, n: int, what: str) -> None:
        if not 0 <= i < n:
            raise FusionSpecError(f"{what} {i} out of range [0, {n})")

    def transplant_modules(self) -> Dict[str, TransplantedMoE]:
        ra = self.adapters[self.spec.receiver]
        return {str(k): ra.layers(self.receiver)[t.recv_layer].mlp for k, t in enumerate(self.spec.transplants)}

    # ---- inputs ----
    def encode(self, texts: Sequence[str]) -> FusionInputs:
        r = encode_batch(self.tokenizers[self.spec.receiver], texts)
        ids, idx, msk = {}, {}, {}
        for d in self.spec.runtime_donors():
            e = encode_batch(self.tokenizers[d], texts)
            ids[d] = e.ids
            idx[d], msk[d] = causal_alignment(r.ends, e.ends)
        return FusionInputs(recv_ids=r.ids, recv_ends=r.ends, donor_ids=ids, align_index=idx, align_mask=msk)

    # ---- forward ----
    def forward(self, inputs: FusionInputs, return_donor_logits: bool = False):
        donor_hs, donor_logits = {}, {}
        for d, m in self.donors.items():
            lg, hs = self.adapters[d].run(m, inputs.donor_ids[d], return_hidden=True)
            donor_hs[d], donor_logits[d] = hs, lg
        ra = self.adapters[self.spec.receiver]
        by_layer: Dict[int, List[Tuple[str, BridgeSpec]]] = {}
        for k, b in enumerate(self.spec.bridges):
            by_layer.setdefault(b.recv_layer, []).append((str(k), b))
        il_by_layer: Dict[int, List[str]] = {}
        for k, il in enumerate(self.spec.interleaves):
            il_by_layer.setdefault(il.after_recv_layer, []).append(str(k))
        pos_holder = {}

        def after_layer(i, h):
            for k in il_by_layer.get(i, []):
                h = self.interleaves[k](h, pos_holder["pos"])
            for k, b in by_layer.get(i, []):
                h = self.bridges[k](h, donor_hs[b.donor][b.donor_layer + 1], inputs.align_index[b.donor],
                                    inputs.align_mask[b.donor])
            return h

        pos_holder["pos"] = torch.arange(inputs.recv_ids.shape[1]).unsqueeze(0)
        logits = ra.run(self.receiver, inputs.recv_ids, after_layer=after_layer)
        return (logits, donor_logits) if return_donor_logits else logits

    # ---- parameter groups ----
    def fusion_parameters(self) -> List[nn.Parameter]:
        """Parameters that did not exist in any source model (adapters, projections, gates, router rows)."""
        seen, out = set(), []
        mods: List[nn.Module] = list(self.bridges.values())
        for t in self.transplant_modules().values():
            mods += [t.router_ext] + [e.in_proj for e in t.new_experts] + [e.out_proj for e in t.new_experts]
            out.append(t.gate)
        for il in self.interleaves.values():
            mods += [il.p_in, il.p_out]
            out.append(il.gate)
        for m in mods:
            out += list(m.parameters())
        res = []
        for p in out:
            if id(p) not in seen:
                seen.add(id(p))
                res.append(p)
        return res

    def parameter_groups(self) -> Dict[str, List[nn.Parameter]]:
        fusion = {id(p) for p in self.fusion_parameters()}
        transplanted = set()
        for t in self.transplant_modules().values():
            for e in t.new_experts:
                transplanted |= {id(p) for p in list(e.norm.parameters()) + list(e.mlp.parameters())}
        for il in self.interleaves.values():
            transplanted |= {id(p) for p in il.block.parameters()}
        groups: Dict[str, List[nn.Parameter]] = {"receiver": [], "donor": [], "fusion": [], "donor_copies": []}
        for p in self.receiver.parameters():
            if id(p) in fusion:
                continue
            (groups["donor_copies"] if id(p) in transplanted else groups["receiver"]).append(p)
        for m in self.donors.values():
            groups["donor"] += list(m.parameters())
        groups["fusion"] = self.fusion_parameters()
        for il in self.interleaves.values():
            groups["donor_copies"] += list(il.block.parameters())
        return groups

    def gates(self) -> Dict[str, float]:
        out = {}
        for k, b in self.bridges.items():
            out[f"bridge{k}"] = float(torch.tanh(b.gate.detach()).abs().max())
        for k, t in self.transplant_modules().items():
            out[f"transplant{k}"] = float(torch.tanh(t.gate.detach()).abs().max())
        for k, il in self.interleaves.items():
            out[f"interleave{k}"] = float(torch.tanh(il.gate.detach()).abs().max())
        return out

    def router_aux_loss(self) -> torch.Tensor:
        """Switch-style load-balancing loss over extended routers (``joint_topk`` mode).
        Its full softmax gives gradient to new router rows even before they win a top-k slot."""
        losses = []
        for t in self.transplant_modules().values():
            if t.mode == "joint_topk" and t.last_router_logits is not None:
                lg = t.last_router_logits
                probs = torch.softmax(lg, -1)
                sel = torch.topk(lg, t.top_k, -1).indices
                frac = F.one_hot(sel, lg.shape[-1]).float().sum(1).mean(0)
                losses.append(lg.shape[-1] * (frac * probs.mean(0)).sum())
        return torch.stack(losses).sum() if losses else torch.zeros(())

    def init_from_alignment(self, alignment) -> Dict[str, Any]:
        """Initialise projections from ``alignment.AlignmentResult`` (receiver layer -> donor layer maps).

        Additive bridges get the ridge least-squares map from RMS-normalised donor states to
        receiver states (matching the bridge's own norm-then-project forward). Transplant
        in/out projections get the recv->donor / donor->recv maps.
        """
        used = {}
        for k, b in enumerate(self.spec.bridges):
            mod = self.bridges[str(k)]
            proj = alignment.projections.get(b.recv_layer)
            if isinstance(mod, GatedAdditiveBridge) and proj is not None and alignment.matching[b.recv_layer] == b.donor_layer:
                w, bias = proj["donor_norm_to_recv"]
                set_linear(mod.proj, w, bias, f"bridge{k}")
                used[f"bridge{k}"] = "lstsq rmsnorm(donor)->recv"
        for k, t in enumerate(self.spec.transplants):
            proj = alignment.projections.get(t.recv_layer)
            if proj is None:
                continue
            for e in self.transplant_modules()[str(k)].new_experts:
                set_linear(e.in_proj, *proj["recv_to_donor"], what=f"transplant{k}.in_proj")
                set_linear(e.out_proj, *proj["donor_to_recv"], what=f"transplant{k}.out_proj")
            used[f"transplant{k}"] = "lstsq recv<->donor"
        return used
