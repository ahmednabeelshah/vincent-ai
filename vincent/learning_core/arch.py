"""Native architecture variants built from the real VincentNativeLM.

LearningCoreLM wraps an unchanged VincentNativeLM and adds optional mechanisms that are exact
no-ops at initialization (zero-initialized), so a candidate starts with logits bitwise equal to
the original model and only deviates through training:

* place_value: adds a learned embedding indexed by a digit's place within its number. Digits in
  the prompt are indexed from the right (the number is fully known, so this is causal-safe);
  digits generated after the assistant marker are indexed from the left, which is causal and,
  for least-significant-first answers, equals the place value.
* loops: re-applies the same layer stack more than once (weight tied) with a zero-initialized
  per-loop embedding, giving more sequential computation per token without more parameters.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from vincent.neural_fusion.vincent_native.architecture import CHECKPOINT_SCHEMA, VincentNativeLM


def place_index(ids: torch.Tensor, digit_ids: torch.Tensor, assistant_id: int, max_pos: int) -> torch.Tensor:
    """0 for non-digits, else 1..max_pos place index (see module docstring)."""
    n = ids.shape[1]
    is_digit = (ids[..., None] == digit_ids).any(-1)
    ar = torch.arange(n, device=ids.device).expand_as(ids)

    def run_pos(flag: torch.Tensor) -> torch.Tensor:
        last_non = torch.where(~flag, ar, torch.full_like(ar, -1)).cummax(1).values
        return torch.where(flag, ar - last_non, torch.zeros_like(ar))

    left = run_pos(is_digit)
    right = run_pos(is_digit.flip(1)).flip(1)
    in_answer = (ids == assistant_id).cumsum(1) > 0
    idx = torch.where(in_answer, left, right)
    return idx.clamp(max=max_pos)


class LearningCoreLM(nn.Module):
    def __init__(self, base: VincentNativeLM, *, digit_ids: Sequence[int], assistant_id: int,
                 place_value: bool = False, loops: int = 1, max_pos: int = 12):
        super().__init__()
        if loops < 1 or loops > 4:
            raise ValueError("loops must be 1..4")
        self.base = base
        self.vocab_size = base.vocab_size
        self.max_seq_len = base.max_seq_len
        self.loops, self.max_pos = loops, max_pos
        self.register_buffer("digit_ids", torch.tensor(list(digit_ids), dtype=torch.long), persistent=False)
        self.assistant_id = assistant_id
        self.pv = nn.Embedding(max_pos + 1, base.d_model) if place_value else None
        if self.pv is not None:
            nn.init.zeros_(self.pv.weight)
        self.loop_embed = nn.Parameter(torch.zeros(loops - 1, base.d_model)) if loops > 1 else None

    def forward(self, input_ids: torch.Tensor, *, labels: Optional[torch.Tensor] = None, aux_loss_coef: float = 0.01):
        b = self.base
        h = b.embed(input_ids)
        if self.pv is not None:
            h = h + self.pv(place_index(input_ids, self.digit_ids, self.assistant_id, self.max_pos))
        aux = h.new_zeros(())
        for r in range(self.loops):
            if r > 0:
                h = h + self.loop_embed[r - 1]
            for layer in b.layers:
                h, a, _ = layer(h)
                aux = aux + a
        h = b.final_norm(h)
        logits = b.lm_head(h)
        out = {"logits": logits, "hidden": h, "aux_loss": aux / max(len(b.layers) * self.loops, 1)}
        if labels is not None:
            ce = F.cross_entropy(logits[:, :-1].reshape(-1, self.vocab_size), labels[:, 1:].reshape(-1), ignore_index=-100)
            out["ce_loss"] = ce
            out["loss"] = ce + aux_loss_coef * out["aux_loss"]
        return out


def testbed_config(vocab: int, *, d_model: int = 128, layers: int = 3, max_seq_len: int = 128) -> Dict:
    """Same shared core as the native model (3 layers, d_model 128, 4 heads, kv latent 64) with small frozen int8 peers."""
    def specs(i):
        return [dict(repo=f"tb/swiglu{i}", revision="r", kind="swiglu_expert", in_dim=256, mid_dim=256, out_dim=256),
                dict(repo=f"tb/proj{i}", revision="r", kind="matrix_proj", in_dim=256, mid_dim=128, out_dim=128),
                dict(repo=f"tb/norm{i}", revision="r", kind="norm_spectral", in_dim=256, mid_dim=256, out_dim=256)]
    return {"schema": CHECKPOINT_SCHEMA, "architecture": "VincentNativeLM", "source_backbone": None,
            "external_model_routing": False, "vocab_size": vocab, "d_model": d_model, "num_heads": 4,
            "kv_latent_dim": 64, "num_layers": layers, "max_seq_len": max_seq_len, "use_int8_peer_weights": True,
            "top_k": None, "peer_count": 3 * layers, "layer_peer_specs": [specs(i) for i in range(layers)]}


def build_testbed(tok, digit_ids: Sequence[int], *, seed: int, place_value: bool = False, loops: int = 1,
                  max_seq_len: int = 128) -> LearningCoreLM:
    from experiments.v9b_r3.cpu_inference_bench import _fill_branch
    torch.manual_seed(seed)
    base = VincentNativeLM(testbed_config(tok.vocab_size, max_seq_len=max_seq_len))
    gen = torch.Generator().manual_seed(seed + 17)
    with torch.no_grad():
        for _, peer in base.iter_peers():
            _fill_branch(peer, gen)  # frozen random int8 peers, as bridge-reached foreign weights
    for name, buf in list(base.named_buffers()):
        buf.requires_grad_(False)
    return LearningCoreLM(base, digit_ids=digit_ids, assistant_id=tok.special_to_id["<|vincent_assistant|>"],
                          place_value=place_value, loops=loops)


def trainable_report(model: nn.Module) -> Dict[str, int]:
    tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen = sum(b.numel() for b in model.buffers() if b.dtype == torch.int8)
    return {"trainable_fp32": tr, "frozen_int8": frozen}
