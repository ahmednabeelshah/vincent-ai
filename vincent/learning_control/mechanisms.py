"""Checkpoint-compatible mechanisms around the real VincentNativeLM. Each one is an exact no-op at initialization.

Why each exists (measured on the real architecture, see docs/research_intelligence/LEARNING_CONTROL_20261221.md):
* head_bias   - lm_head has no bias, so the output unigram prior is learned through the full d_model x vocab matrix; it also
                dominated the gradient norm (about 3.2 against under 0.7 elsewhere at initialization).
* head_tie    - lm_head and embedding are independent matrices (cosine 0.006 at init); a zero-initialized tied path adds
                logits += s * h @ E^T / sqrt(d) so output rows can be learned through the embedding that the input already trained.
* embed_gain  - the embedding has rms 1.0 while attention and peer contributions are 0.15 and 0.25: the residual stream is
                dominated by the raw token embedding. A zero-initialized log-gain lets the model re-balance without touching weights.
* layer_gain  - per layer log-gains for the attention and the peer-mixture outputs (same reason, per layer).
* fusion_gate - token-dependent gate 1 + tanh(w.h + b) on the peer mixture (w, b zero) so the model can suppress or amplify
                the foreign banks per token instead of only through softmax weights that must sum to one.
With every flag off, ControlLM.forward equals VincentNativeLM.forward bitwise (tested).
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from vincent.neural_fusion.vincent_native.architecture import VincentNativeLM

MECHANISMS = ("head_bias", "head_tie", "embed_gain", "layer_gain", "fusion_gate")


def _layer_forward(layer, x: torch.Tensor, attn_gain: Optional[torch.Tensor], peer_gain: Optional[torch.Tensor],
                   gate: Optional[nn.Linear], omit: Optional[str] = None):
    """HeterogeneousPeerMoELayer.forward with optional zero-initialized gains; identical arithmetic when they are None."""
    a = layer.attn(layer.attn_norm(x))
    if attn_gain is not None:
        a = a * torch.exp(attn_gain)
    x = x + a
    h = layer.moe_norm(x)
    logits = layer.router(h)
    if layer.num_peers == 1:
        probs = torch.sigmoid(logits)
        gates = probs
        aux = probs.new_zeros(())
    else:
        probs = F.softmax(logits, dim=-1)
        if layer.top_k < layer.num_peers:
            topk_vals, topk_idx = torch.topk(probs, layer.top_k, dim=-1)
            mask = torch.zeros_like(probs)
            mask.scatter_(-1, topk_idx, topk_vals)
            gates = mask / mask.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        else:
            gates = probs
        mean_prob = probs.mean(dim=(0, 1))
        top1 = F.one_hot(probs.argmax(dim=-1), num_classes=layer.num_peers).float().mean(dim=(0, 1))
        aux = layer.num_peers * torch.sum(mean_prob * top1)
    mixed = torch.zeros_like(h)
    for idx, (repo, peer) in enumerate(zip(layer.peer_ids, layer.peers)):
        if repo == omit:
            continue
        mixed = mixed + gates[..., idx:idx + 1] * peer(h)
    if gate is not None:
        mixed = mixed * (1.0 + torch.tanh(gate(h)))
    if peer_gain is not None:
        mixed = mixed * torch.exp(peer_gain)
    return x + mixed, aux


class ControlLM(nn.Module):
    def __init__(self, base: VincentNativeLM, mechanisms: Sequence[str] = ()):
        super().__init__()
        bad = set(mechanisms) - set(MECHANISMS)
        if bad:
            raise ValueError(f"unknown mechanisms {sorted(bad)}")
        self.base = base
        self.mechanisms = tuple(sorted(set(mechanisms)))
        self.vocab_size, self.max_seq_len = base.vocab_size, base.max_seq_len
        d, n = base.d_model, len(base.layers)
        self.head_bias = nn.Parameter(torch.zeros(self.vocab_size)) if "head_bias" in self.mechanisms else None
        self.head_tie = nn.Parameter(torch.zeros(())) if "head_tie" in self.mechanisms else None
        self.embed_gain = nn.Parameter(torch.zeros(())) if "embed_gain" in self.mechanisms else None
        self.attn_gain = nn.Parameter(torch.zeros(n)) if "layer_gain" in self.mechanisms else None
        self.peer_gain = nn.Parameter(torch.zeros(n)) if "layer_gain" in self.mechanisms else None
        if "fusion_gate" in self.mechanisms:
            self.gates = nn.ModuleList(nn.Linear(d, 1) for _ in range(n))
            for g in self.gates:
                nn.init.zeros_(g.weight)
                nn.init.zeros_(g.bias)
        else:
            self.gates = None

    def forward(self, input_ids: torch.Tensor, *, labels: Optional[torch.Tensor] = None, aux_loss_coef: float = 0.01,
                token_weights: Optional[torch.Tensor] = None, omit_peer: Optional[str] = None):
        b = self.base
        if input_ids.shape[1] > self.max_seq_len:
            raise ValueError("sequence longer than max_seq_len")
        h = b.embed(input_ids)
        if self.embed_gain is not None:
            h = h * torch.exp(self.embed_gain)
        aux = h.new_zeros(())
        for i, layer in enumerate(b.layers):
            h, a = _layer_forward(layer, h,
                                  None if self.attn_gain is None else self.attn_gain[i],
                                  None if self.peer_gain is None else self.peer_gain[i],
                                  None if self.gates is None else self.gates[i], omit_peer)
            aux = aux + a
        h = b.final_norm(h)
        logits = b.lm_head(h)
        if self.head_tie is not None:
            logits = logits + self.head_tie * (h @ b.embed.weight.t()) / math.sqrt(h.shape[-1])
        if self.head_bias is not None:
            logits = logits + self.head_bias
        out = {"logits": logits, "hidden": h, "aux_loss": aux / max(len(b.layers), 1)}
        if labels is not None:
            tgt = labels[:, 1:].reshape(-1)
            lg = logits[:, :-1].reshape(-1, self.vocab_size)
            if token_weights is None:
                ce = F.cross_entropy(lg, tgt, ignore_index=-100)
            else:
                per = F.cross_entropy(lg, tgt, ignore_index=-100, reduction="none")
                w = token_weights[:, 1:].reshape(-1) * (tgt != -100)
                ce = (per * w).sum() / w.sum().clamp_min(1e-8)
            out["ce_loss"] = ce
            out["loss"] = ce + aux_loss_coef * out["aux_loss"]
        return out


def trainable_report(model: nn.Module) -> Dict[str, int]:
    return {"trainable_fp32": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "frozen_int8": sum(b.numel() for b in model.buffers() if b.dtype == torch.int8)}
