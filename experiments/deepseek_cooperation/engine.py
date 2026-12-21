"""Research-only same-layer peer communication; no checkpoint loader or writer."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from vincent.neural_fusion.vincent_native.architecture import HeterogeneousPeerMoELayer


class LowRankBridge(nn.Module):
    def __init__(self, source, target, rank, generator):
        super().__init__()
        self.in_map = nn.Parameter(torch.randn(rank, source, generator=generator) * .02)
        self.out_map = nn.Parameter(torch.randn(target, rank, generator=generator) * .02)
        self.register_buffer("center", torch.zeros(source))
        self.register_buffer("offset", torch.zeros(target))

    def forward(self, x):
        return F.linear(F.linear(x - self.center, self.in_map), self.out_map) + self.offset

    @torch.no_grad()
    def align(self, source, target):
        """Centered paired-probe partial orthogonal alignment, not an inverse or LS fit."""
        if (source.ndim != 2 or target.ndim != 2 or source.shape[0] != target.shape[0]
            or source.shape[0] < 2 or source.shape[1] != self.center.numel()
            or target.shape[1] != self.offset.numel()):
            raise ValueError("invalid paired probes")
        x, y = source.detach().float(), target.detach().float()
        if not torch.isfinite(x).all() or not torch.isfinite(y).all():
            raise ValueError("nonfinite probes")
        xm, ym = x.mean(0), y.mean(0)
        u, s, vh = torch.linalg.svd((x-xm).T @ (y-ym), full_matrices=False)
        tol = torch.finfo(s.dtype).eps * max(x.shape[1], y.shape[1]) * s.max()
        r = min(self.in_map.shape[0], int((s > tol).sum()), x.shape[0]-1)
        if r == 0:
            raise ValueError("paired probes have no cross-covariance signal")
        self.in_map.zero_()
        self.out_map.zero_()
        self.in_map[:r].copy_(u[:, :r].T)
        self.out_map[:, :r].copy_(vh[:r].T)
        self.center.copy_(xm)
        self.offset.copy_(ym)


class SuppressionGate(nn.Module):
    def __init__(self, width, workspace, hidden, generator):
        super().__init__()
        # Explicit generator for every trainable tensor, without advancing global RNG.
        self.first = nn.Parameter(torch.randn(hidden, width+workspace, generator=generator)*.02)
        self.bias = nn.Parameter(torch.zeros(hidden))
        self.last = nn.Parameter(torch.randn(width, hidden, generator=generator)*.02)
        self.last_bias = nn.Parameter(torch.full((width,), -2.))

    def forward(self, h, z):
        return torch.sigmoid(F.linear(F.silu(F.linear(torch.cat((h,z), -1),
                                                      self.first, self.bias)),
                                      self.last, self.last_bias))


class CooperationEngine(nn.Module):
    MODES = ("full", "self_only", "no_comm", "random_message", "shuffled_example", "random_independent")

    def __init__(self, widths, workspace=32, rank=8, gate_hidden=16, seed=0):
        super().__init__()
        self.widths = tuple(widths)
        self.workspace = workspace
        # Evaluation-only nuisance scale; caller must calibrate on training inputs.
        self.register_buffer("random_reference_rms", torch.full((len(widths),), float("nan")), persistent=False)
        if not widths or min(*widths, workspace, rank, gate_hidden) <= 0:
            raise ValueError("invalid dimensions")
        gen = torch.Generator().manual_seed(seed)
        ranks = [min(rank, d, workspace) for d in widths]
        self.send = nn.ModuleList(LowRankBridge(d, workspace, r, gen) for d,r in zip(widths,ranks))
        self.receive = nn.ModuleList(LowRankBridge(workspace, d, r, gen) for d,r in zip(widths,ranks))
        self.gates = nn.ModuleList(SuppressionGate(d,workspace,gate_hidden,gen) for d in widths)
        self.gain = nn.ParameterList(nn.Parameter(torch.tensor(.1)) for _ in widths)

    @torch.no_grad()
    def init_from_probes(self, probes, workspace_probes):
        """Caller supplies one shared, train-only paired workspace target. No inverse assumed."""
        if len(probes) != len(self.widths):
            raise ValueError("one probe matrix per branch required")
        for i, x in enumerate(probes):
            self.send[i].align(x, workspace_probes)
            self.receive[i].align(workspace_probes, x)

    def forward(self, states, mask, *, mode="full", seed=0):
        if mode not in self.MODES:
            raise ValueError("unknown cooperation mode")
        if mask.ndim != 3 or mask.dtype != torch.bool or mask.shape[-1] != len(self.widths):
            raise ValueError("expected boolean [batch,time,peer] route mask")
        if len(states) != len(self.widths):
            raise ValueError("state count mismatch")
        for i, h in enumerate(states):
            if h is None:
                if mask[...,i].any():
                    raise ValueError("active state absent")
            elif (h.shape != (*mask.shape[:2],self.widths[i]) or h.device != mask.device
                  or not h.is_floating_point()):
                raise ValueError("state shape/device/type mismatch")
        if mode == "no_comm":
            return tuple(states)
        if self.training and mode in ("random_message","shuffled_example","random_independent"):
            raise ValueError("message interventions are evaluation-only")
        count = mask.sum(-1, keepdim=True)
        eligible = [mask[...,i] & (count[...,0]>=2) for i in range(len(states))]
        active = [i for i,e in enumerate(eligible) if e.any()]
        if not active:
            return tuple(states)
        # FP32 reference; no precision/speed claim. Gather only communicating tokens.
        messages = {}
        for i in active:
            h = states[i]
            if h.dtype != torch.float32 or self.send[i].in_map.dtype != torch.float32:
                raise ValueError("FP32 reference required")
            z = self.send[i](h[eligible[i]])
            messages[i] = z.new_zeros((*mask.shape[:2], self.workspace)).masked_scatter(
                eligible[i].unsqueeze(-1).expand(-1,-1,self.workspace), z.reshape(-1))
        result = list(states)
        for i in active:
            if mode == "self_only":
                z = messages[i]
            else:
                # Sum original peer messages, excluding self without subtractive cancellation.
                z = sum(messages[j] for j in active if j != i) / (count-1).clamp_min(1)
            if mode in ("random_message", "random_independent"):
                # Legacy RMS-matched control leaks example-specific magnitude. The
                # independent arm substitutes a fixed training-panel scale instead.
                selected = z[eligible[i]]
                gen = torch.Generator(device=z.device).manual_seed(seed + i)
                noise = torch.randn(z.shape, generator=gen, device=z.device, dtype=z.dtype)[eligible[i]]
                scale = selected.square().mean(-1, keepdim=True).sqrt()
                if mode == "random_independent":
                    scale = self.random_reference_rms[i]
                    if not torch.isfinite(scale) or scale < 0:
                        raise ValueError("independent noise requires train-only RMS calibration")
                z_selected = noise * scale / noise.square().mean(-1, keepdim=True).sqrt().clamp_min(1e-12)
            elif mode == "shuffled_example":
                # Only interchange distinct examples at identical time AND routing signature.
                # Fail closed if any eligible token has no valid partner: never use future tokens.
                swapped = z.clone()
                gen = torch.Generator(device=z.device).manual_seed(seed + i)
                for t in range(mask.shape[1]):
                    rows = eligible[i][:,t].nonzero().flatten()
                    if rows.numel() == 0:
                        continue
                    for signature in mask[rows,t].unique(dim=0):
                        group = rows[(mask[rows,t] == signature).all(-1)]
                        if group.numel() < 2:
                            raise ValueError("shuffle requires matched routing groups with >=2 examples")
                        order = group[torch.randperm(group.numel(), generator=gen, device=z.device)]
                        swapped[order,t] = z[order.roll(1),t]
                z_selected = swapped[eligible[i]]
            else:
                z_selected = z[eligible[i]]
            h = states[i]
            selected = h[eligible[i]]
            update = selected + self.gain[i] * self.gates[i](selected,z_selected) * self.receive[i](z_selected)
            if not torch.isfinite(update).all():
                raise FloatingPointError("nonfinite cooperation update")
            # No writes to source tensors and bit-exact unchanged inactive positions.
            result[i] = h.clone()
            result[i][eligible[i]] = update
        return tuple(result)


class CooperativeMoELayer(nn.Module):
    """Disposable frozen native layer + overlay; not a canonical checkpoint schema."""
    def __init__(self, layer, *, workspace=32, rank=8, gate_hidden=16, seed=0,
                 mode="no_comm"):
        super().__init__()
        if not isinstance(layer, HeterogeneousPeerMoELayer):
            raise TypeError("requires actual native MoE layer")
        if any(p.requires_grad for p in layer.parameters()):
            raise ValueError("caller must supply a frozen disposable layer")
        if mode not in CooperationEngine.MODES:
            raise ValueError("unknown cooperation mode")
        self.layer = layer
        self.engine = CooperationEngine([layer.d_model]*layer.num_peers, workspace, rank, gate_hidden, seed)
        self.mode = mode
        self.intervention_seed = seed

    def forward(self, x, *, omit_peer=None):
        layer = self.layer
        if any(p.requires_grad for p in layer.parameters()):
            raise ValueError("native parent must remain frozen")
        if self.mode == "no_comm":
            return layer(x, omit_peer=omit_peer)
        # Mirror the pinned native routing math; CI compares telemetry, omissions and
        # output with the native layer. The same router/branches execute exactly once.
        x = x + layer.attn(layer.attn_norm(x))
        h = layer.moe_norm(x)
        logits = layer.router(h)
        if layer.num_peers == 1:
            gates = torch.sigmoid(logits)
            aux = gates.new_zeros(())
        else:
            probs = F.softmax(logits, dim=-1)
            if layer.top_k < layer.num_peers:
                vals, idx = torch.topk(probs, layer.top_k, dim=-1)
                selected = torch.zeros_like(probs).scatter_(-1, idx, vals)
                gates = selected / selected.sum(-1, keepdim=True).clamp_min(1e-8)
            else:
                gates = probs
            top1 = F.one_hot(probs.argmax(-1), num_classes=layer.num_peers).float().mean((0,1))
            aux = layer.num_peers * torch.sum(probs.mean((0,1))*top1)
        routing, states = {}, []
        mask = gates > 0
        for i, (repo, peer) in enumerate(zip(layer.peer_ids, layer.peers)):
            w = gates[...,i:i+1]
            routing[repo] = float(w.mean().item())
            if repo == omit_peer:
                mask[...,i] = False
                states.append(None)
            elif layer.top_k < layer.num_peers and float(w.max().item()) == 0.:
                states.append(None)
            else:
                states.append(peer(h))
        states = self.engine(states,mask,mode=self.mode,seed=self.intervention_seed)
        mixed = torch.zeros_like(h)
        for i, state in enumerate(states):
            if state is not None:
                mixed = mixed + gates[...,i:i+1]*state
        return x+mixed, aux, routing
