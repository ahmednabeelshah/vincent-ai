"""Vincent-native standalone heterogeneous neural architecture and sharded checkpointing.

No existing source model serves as the backbone. All peer models enter as
first-class neural branches inside native Multi-Head Latent Attention +
Heterogeneous Peer MoE layers, with end-to-end differentiable routing,
ablation support, transactional sharded safetensors persistence, and standalone
autoregressive text generation.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from torch import nn
from torch.nn import functional as F

from .alignment_and_compression import (
    dequantize_int8_per_channel,
    norm_spectral_bridge,
    quantize_int8_per_channel,
    spectral_bridge_basis,
)
from .tokenizer import VincentNeutralTokenizer

CHECKPOINT_SCHEMA = "vincent-native-heterogeneous-lm-v1"


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * rms * self.weight


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


class VincentLatentAttention(nn.Module):
    """Native compressed-KV attention with QK-RMSNorm and RoPE."""

    def __init__(
        self,
        d_model: int,
        num_heads: int = 4,
        kv_latent_dim: int = 64,
        max_seq_len: int = 1024,
    ) -> None:
        super().__init__()
        if d_model % num_heads != 0 or (d_model // num_heads) % 2 != 0:
            raise ValueError("d_model must be divisible by num_heads with even head_dim")
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.kv_latent_dim = kv_latent_dim

        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.kv_down = nn.Linear(d_model, kv_latent_dim, bias=False)
        self.kv_norm = RMSNorm(kv_latent_dim)
        self.k_up = nn.Linear(kv_latent_dim, d_model, bias=False)
        self.v_up = nn.Linear(kv_latent_dim, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)

        inv_freq = 1.0 / (
            10000.0 ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32) / self.head_dim)
        )
        t = torch.arange(max_seq_len, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)
        self.register_buffer("rope_cos", freqs.cos()[None, None, :, :], persistent=False)
        self.register_buffer("rope_sin", freqs.sin()[None, None, :, :], persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seqlen, _ = x.shape
        q = self.q_proj(x).view(bsz, seqlen, self.num_heads, self.head_dim).transpose(1, 2)
        kv_lat = self.kv_norm(self.kv_down(x))
        k = self.k_up(kv_lat).view(bsz, seqlen, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_up(kv_lat).view(bsz, seqlen, self.num_heads, self.head_dim).transpose(1, 2)

        q = self.q_norm(q)
        k = self.k_norm(k)
        cos = self.rope_cos[:, :, :seqlen, :].to(q.dtype)
        sin = self.rope_sin[:, :, :seqlen, :].to(q.dtype)
        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)

        attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seqlen, self.d_model)
        return self.o_proj(attn_out)


class HeterogeneousPeerBranch(nn.Module):
    """Differentiable native wrapper for one heterogeneous peer model's neural weights."""

    def __init__(self, spec: Dict[str, Any], d_model: int, *, use_int8: bool = True) -> None:
        super().__init__()
        self.repo: str = spec["repo"]
        self.revision: str = spec["revision"]
        self.kind: str = spec["kind"]
        self.use_int8: bool = bool(use_int8)
        self.d_model: int = d_model
        self.in_dim: int = int(spec["in_dim"])
        self.out_dim: int = int(spec["out_dim"])
        self.mid_dim: int = int(spec.get("mid_dim", self.out_dim))
        self.activation_limit: float = float(spec.get("swiglu_limit", 0.0))
        if self.activation_limit < 0:
            raise ValueError("swiglu_limit must be non-negative")

        self.in_bridge = nn.Linear(d_model, self.in_dim, bias=False)
        self.out_bridge = nn.Linear(self.out_dim, d_model, bias=False)
        self.branch_norm = RMSNorm(d_model)
        self.branch_scale = nn.Parameter(torch.tensor(0.25, dtype=torch.float32))
        if self.kind == "swiglu_expert_paired":
            # New-only offsets: legacy peer state_dict schemas remain unchanged.
            self.in_bridge_offset = nn.Parameter(torch.zeros(self.in_dim))
            self.out_bridge_offset = nn.Parameter(torch.zeros(d_model))

        if self.kind in ("swiglu_expert", "swiglu_expert_paired"):
            self._register_weight("gate", (self.mid_dim, self.in_dim))
            self._register_weight("up", (self.mid_dim, self.in_dim))
            self._register_weight("down", (self.out_dim, self.mid_dim))
        elif self.kind == "matrix_proj":
            self._register_weight("weight", (self.out_dim, self.in_dim))
        elif self.kind == "norm_spectral":
            self._register_weight("norm_weight", (self.in_dim,))
        else:
            raise ValueError(f"Unsupported peer kind: {self.kind}")

    def _register_weight(self, name: str, shape: Tuple[int, ...]) -> None:
        if self.use_int8:
            self.register_buffer(f"{name}_q", torch.zeros(shape, dtype=torch.int8))
            scale_shape = (shape[0],) if len(shape) == 2 else (1,)
            self.register_buffer(f"{name}_scale", torch.ones(scale_shape, dtype=torch.float32))
        else:
            self.register_buffer(name, torch.zeros(shape, dtype=torch.float32))

    def _get_weight(self, name: str, dtype: torch.dtype) -> torch.Tensor:
        if self.use_int8:
            return dequantize_int8_per_channel(
                getattr(self, f"{name}_q"), getattr(self, f"{name}_scale"), dtype=dtype
            )
        return getattr(self, name).to(dtype)

    def load_peer_tensors(
        self,
        tensors: Dict[str, torch.Tensor],
        *,
        seed: int = 261213,
        paired_activations: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Load source weights; paired expert branches require held-out activation calibration."""
        quant_stats: Dict[str, Any] = {}
        spectral_stats: Dict[str, float] = {}

        with torch.no_grad():
            if self.kind in ("swiglu_expert", "swiglu_expert_paired"):
                gate = tensors["gate_proj.weight"]
                up = tensors["up_proj.weight"]
                down = tensors["down_proj.weight"]
                if gate.shape != (self.mid_dim, self.in_dim) or up.shape != gate.shape or down.shape != (self.out_dim, self.mid_dim):
                    raise ValueError("Peer SwiGLU tensor dimensions do not match branch spec")
                self._assign_weight("gate", gate, quant_stats)
                self._assign_weight("up", up, quant_stats)
                self._assign_weight("down", down, quant_stats)

                if self.kind == "swiglu_expert_paired":
                    if paired_activations is None:
                        raise ValueError("Paired activation calibration is mandatory for this peer kind")
                    from vincent.model_ingestion.native_ingestion import fit_paired_bridge
                    args = {k: paired_activations[k] for k in ("train_count", "train_ids", "heldout_ids")}
                    input_args, output_args = dict(args), dict(args)
                    if "input_sample_weights" in paired_activations:
                        input_args["sample_weights"] = paired_activations["input_sample_weights"]
                    if "output_sample_weights" in paired_activations:
                        output_args["sample_weights"] = paired_activations["output_sample_weights"]
                    input_fit = fit_paired_bridge(paired_activations["vincent_input"],
                        paired_activations["source_input"], **input_args)
                    output_fit = fit_paired_bridge(paired_activations["source_output"],
                        paired_activations["vincent_output"], **output_args)
                    if input_fit.weight.shape != self.in_bridge.weight.shape or output_fit.weight.shape != self.out_bridge.weight.shape:
                        raise ValueError("Paired calibration dimensions do not match branch bridges")
                    self.in_bridge.weight.copy_(input_fit.weight)
                    self.in_bridge_offset.copy_(input_fit.bias)
                    self.out_bridge.weight.copy_(output_fit.weight)
                    self.out_bridge_offset.copy_(output_fit.bias)
                    return {"quantization": quant_stats, "paired_alignment": {
                        "input_train_mse": input_fit.train_mse, "input_heldout_mse": input_fit.heldout_mse,
                        "input_heldout_cosine": input_fit.heldout_cosine, "input_solver": input_fit.solver,
                        "output_train_mse": output_fit.train_mse, "output_heldout_mse": output_fit.heldout_mse,
                        "output_heldout_cosine": output_fit.heldout_cosine, "output_solver": output_fit.solver,
                        "train_ids": list(paired_activations["train_ids"]),
                        "heldout_ids": list(paired_activations["heldout_ids"])}}
                if paired_activations is not None:
                    raise ValueError("Legacy spectral peer kind does not accept paired calibration")
                in_basis, e_in = spectral_bridge_basis(gate, self.d_model, side="input", seed=seed)
                out_basis, e_out = spectral_bridge_basis(down, self.d_model, side="output", seed=seed + 1)
                self.in_bridge.weight.copy_(in_basis.T)
                self.out_bridge.weight.copy_(out_basis)
                spectral_stats = {"input_svd_energy": e_in, "output_svd_energy": e_out}

            elif self.kind == "matrix_proj":
                w = tensors["weight"]
                self._assign_weight("weight", w, quant_stats)
                in_basis, e_in = spectral_bridge_basis(w, self.d_model, side="input", seed=seed)
                out_basis, e_out = spectral_bridge_basis(w, self.d_model, side="output", seed=seed + 1)
                self.in_bridge.weight.copy_(in_basis.T)
                self.out_bridge.weight.copy_(out_basis)
                spectral_stats = {"input_svd_energy": e_in, "output_svd_energy": e_out}

            elif self.kind == "norm_spectral":
                nw = tensors["norm_weight"]
                self._assign_weight("norm_weight", nw, quant_stats)
                in_basis = norm_spectral_bridge(nw, self.d_model, seed=seed)
                out_basis = norm_spectral_bridge(nw, self.d_model, seed=seed + 3)
                self.in_bridge.weight.copy_(in_basis.T)
                self.out_bridge.weight.copy_(out_basis)
                spectral_stats = {"norm_l2": float(torch.linalg.vector_norm(nw).item())}

        return {"quantization": quant_stats, "spectral_alignment": spectral_stats}

    def _assign_weight(self, name: str, tensor: torch.Tensor, stats: Dict[str, Any]) -> None:
        if self.use_int8:
            q, s, info = quantize_int8_per_channel(tensor)
            getattr(self, f"{name}_q").copy_(q)
            getattr(self, f"{name}_scale").copy_(s)
            stats[name] = info
        else:
            getattr(self, name).copy_(tensor.to(torch.float32))
            stats[name] = {"rel_l2_error": 0.0, "max_abs_error": 0.0, "fp32_bytes": tensor.numel() * 4}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        v = self.in_bridge(x)
        if self.kind == "swiglu_expert_paired":
            v = v + self.in_bridge_offset.to(v.dtype)
        if self.kind in ("swiglu_expert", "swiglu_expert_paired"):
            gate = self._get_weight("gate", x.dtype)
            up = self._get_weight("up", x.dtype)
            down = self._get_weight("down", x.dtype)
            gate_values, up_values = F.linear(v, gate), F.linear(v, up)
            if self.activation_limit > 0:
                gate_values = gate_values.clamp(max=self.activation_limit)
                up_values = up_values.clamp(min=-self.activation_limit, max=self.activation_limit)
            hidden = F.silu(gate_values) * up_values
            peer_out = F.linear(hidden, down)
        elif self.kind == "matrix_proj":
            w = self._get_weight("weight", x.dtype)
            peer_out = F.silu(F.linear(v, w))
        elif self.kind == "norm_spectral":
            nw = self._get_weight("norm_weight", x.dtype)
            peer_out = F.silu(v * nw)
        else:
            raise ValueError(f"Unsupported peer kind: {self.kind}")
        projected = self.out_bridge(peer_out)
        if self.kind == "swiglu_expert_paired":
            projected = projected + self.out_bridge_offset.to(projected.dtype)
        return self.branch_scale * self.branch_norm(projected)


def apply_training_exploration_floor(
    gates: torch.Tensor,
    probs: torch.Tensor,
    target_idx: int,
    epsilon: float,
) -> torch.Tensor:
    """Give one newly appended peer a differentiable minimum route during training.

    Existing sparse gates are renormalized over non-target peers. The target's
    route is epsilon + (1-epsilon)*softmax_probability, so the target always
    receives a gradient-bearing path even when top-k initially excludes it.
    """
    if gates.shape != probs.shape or gates.ndim < 2:
        raise ValueError("gates and probs must have the same [..., peers] shape")
    if not 0 <= target_idx < gates.shape[-1]:
        raise ValueError("target_idx is outside the peer dimension")
    if not 0.0 <= epsilon < 1.0:
        raise ValueError("epsilon must be in [0, 1)")
    if epsilon == 0.0:
        return gates

    target_mask = F.one_hot(
        torch.full(gates.shape[:-1], target_idx, device=gates.device, dtype=torch.long),
        num_classes=gates.shape[-1],
    ).to(dtype=gates.dtype)
    other_gates = gates * (1.0 - target_mask)
    other_mass = other_gates.sum(dim=-1, keepdim=True)
    target_prob = probs[..., target_idx : target_idx + 1].clamp(0.0, 1.0)
    target_gate = epsilon + (1.0 - epsilon) * target_prob
    redistributed = other_gates / other_mass.clamp_min(1e-8) * (1.0 - target_gate)
    explored = redistributed + target_mask * target_gate
    # If top-k=1 already selected the target, preserve the original unit gate.
    return torch.where(other_mass > 1e-8, explored, gates)


class HeterogeneousPeerMoELayer(nn.Module):
    """Native Transformer block: VincentLatentAttention + Learned Peer MoE Routing."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        kv_latent_dim: int,
        peer_specs: Sequence[Dict[str, Any]],
        *,
        use_int8: bool = True,
        max_seq_len: int = 1024,
        top_k: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.attn_norm = RMSNorm(d_model)
        self.attn = VincentLatentAttention(
            d_model=d_model,
            num_heads=num_heads,
            kv_latent_dim=kv_latent_dim,
            max_seq_len=max_seq_len,
        )
        self.moe_norm = RMSNorm(d_model)
        self.peer_ids: Tuple[str, ...] = tuple(s["repo"] for s in peer_specs)
        self.peers = nn.ModuleList(
            HeterogeneousPeerBranch(s, d_model, use_int8=use_int8) for s in peer_specs
        )
        self.num_peers = len(self.peers)
        self.top_k = min(top_k, self.num_peers) if top_k is not None else self.num_peers
        self.router = nn.Linear(d_model, self.num_peers, bias=False)
        self.training_exploration_peer_idx: Optional[int] = None
        self.training_exploration_eps = 0.0

    def set_training_exploration(self, peer_idx: Optional[int], epsilon: float = 0.0) -> None:
        """Configure a route floor that is active only while this layer is training."""
        if peer_idx is not None and not 0 <= peer_idx < self.num_peers:
            raise ValueError("training exploration peer index is outside the layer")
        if not 0.0 <= epsilon < 1.0:
            raise ValueError("training exploration epsilon must be in [0, 1)")
        self.training_exploration_peer_idx = peer_idx
        self.training_exploration_eps = float(epsilon) if peer_idx is not None else 0.0

    def forward(
        self,
        x: torch.Tensor,
        *,
        omit_peer: Optional[str] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, float]]:
        x = x + self.attn(self.attn_norm(x))
        h = self.moe_norm(x)

        logits = self.router(h)
        if self.num_peers == 1:
            probs = torch.sigmoid(logits)
            gates = probs
            aux_loss = probs.new_zeros(())
        else:
            probs = F.softmax(logits, dim=-1)
            if self.top_k < self.num_peers:
                topk_vals, topk_idx = torch.topk(probs, self.top_k, dim=-1)
                mask = torch.zeros_like(probs)
                mask.scatter_(-1, topk_idx, topk_vals)
                gates = mask / mask.sum(dim=-1, keepdim=True).clamp_min(1e-8)
            else:
                gates = probs
            mean_prob = probs.mean(dim=(0, 1))
            top1_frac = F.one_hot(probs.argmax(dim=-1), num_classes=self.num_peers).float().mean(dim=(0, 1))
            aux_loss = self.num_peers * torch.sum(mean_prob * top1_frac)

        target_idx = self.training_exploration_peer_idx
        if (
            self.training
            and target_idx is not None
            and self.training_exploration_eps > 0.0
            and (omit_peer is None or self.peer_ids[target_idx] != omit_peer)
        ):
            gates = apply_training_exploration_floor(
                gates, probs, target_idx, self.training_exploration_eps
            )

        mixed = torch.zeros_like(h)
        routing_weights: Dict[str, float] = {}
        for idx, (repo, peer) in enumerate(zip(self.peer_ids, self.peers)):
            w = gates[..., idx : idx + 1]
            routing_weights[repo] = float(w.mean().item())
            if repo == omit_peer:
                continue
            if self.top_k < self.num_peers and float(w.max().item()) == 0.0:
                continue
            mixed = mixed + w * peer(h)

        return x + mixed, aux_loss, routing_weights


class VincentNativeLM(nn.Module):
    """Standalone Vincent-native language model integrating all peer contributors."""

    def __init__(self, config: Dict[str, Any]) -> None:
        super().__init__()
        if config.get("schema") != CHECKPOINT_SCHEMA or config.get("source_backbone") is not None:
            raise ValueError("VincentNativeLM requires model-neutral config (source_backbone=None)")
        self.config = json.loads(json.dumps(config))
        self.vocab_size = int(config["vocab_size"])
        hidden_segments = config.get("hidden_dim_segments")
        if hidden_segments is not None:
            if (type(hidden_segments) is not list or not hidden_segments or
                    any(type(v) is not int or v <= 0 for v in hidden_segments)):
                raise ValueError("Invalid hidden-dimension segment manifest")
            base_width = hidden_segments[0]
            base_heads = int(config.get("base_num_heads", 0))
            if (base_heads <= 0 or base_width % base_heads or
                    sum(hidden_segments) != int(config["d_model"]) or
                    int(config["num_heads"]) != sum(hidden_segments) // (base_width // base_heads)):
                raise ValueError("Hidden-dimension checkpoint topology mismatch")
            self.d_model, self.num_heads = base_width, base_heads
        else:
            self.d_model, self.num_heads = int(config["d_model"]), int(config["num_heads"])
        self.kv_latent_dim = int(config["kv_latent_dim"])
        self.max_seq_len = int(config["max_seq_len"])
        self.use_int8 = bool(config.get("use_int8_peer_weights", True))
        self.top_k = config.get("top_k")

        self.embed = nn.Embedding(self.vocab_size, self.d_model)
        self.layers = nn.ModuleList(
            HeterogeneousPeerMoELayer(
                d_model=self.d_model,
                num_heads=self.num_heads,
                kv_latent_dim=self.kv_latent_dim,
                peer_specs=layer_specs,
                use_int8=self.use_int8,
                max_seq_len=self.max_seq_len,
                top_k=self.top_k,
            )
            for layer_specs in config["layer_peer_specs"]
        )
        if config.get("rope_yarn_scale", 1.0) > 1.0:
            from ...fusion_research.unified_training import apply_yarn_rope_scaling
            apply_yarn_rope_scaling(self, self.max_seq_len, original_max_seq_len=int(config["rope_yarn_original_length"]), beta_fast=float(config["rope_yarn_beta_fast"]), beta_slow=float(config["rope_yarn_beta_slow"]))
        self.final_norm = RMSNorm(self.d_model)
        self.lm_head = nn.Linear(self.d_model, self.vocab_size, bias=False)

        self.peer_ids: Tuple[str, ...] = tuple(
            repo for layer in self.layers for repo in layer.peer_ids
        )
        if len(set(self.peer_ids)) != len(self.peer_ids):
            raise ValueError("Duplicate peer across VincentNativeLM layers")
        self._base_d_model, self._base_num_heads = self.d_model, self.num_heads
        self._hidden_dim_segments, self._hidden_expansion_seeds = [self.d_model], []
        if hidden_segments is not None:
            from .global_width import restore_hidden_dimensions
            restore_hidden_dimensions(self, hidden_segments, config.get("hidden_expansion_seeds", []))

    def iter_peers(self):
        for layer_idx, layer in enumerate(self.layers):
            for peer in layer.peers:
                yield layer_idx, peer

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        labels: Optional[torch.Tensor] = None,
        omit_peer: Optional[str] = None,
        aux_loss_coef: float = 0.01,
        memory_enabled: bool = False,
    ) -> Dict[str, Any]:
        if omit_peer is not None and omit_peer not in self.peer_ids:
            raise ValueError(f"Unknown peer for ablation: {omit_peer}")
        if input_ids.shape[1] > self.max_seq_len:
            raise ValueError(
                f"Sequence length {input_ids.shape[1]} exceeds max_seq_len {self.max_seq_len}"
            )

        h = self.embed(input_ids)
        total_aux = h.new_zeros(())
        routing_weights: Dict[str, float] = {}
        for layer in self.layers:
            h, layer_aux, layer_rw = layer(h, omit_peer=omit_peer)
            total_aux = total_aux + layer_aux
            routing_weights.update(layer_rw)

        h = self.final_norm(h)
        if memory_enabled:
            memory = getattr(self, "unified_memory", None)
            if memory is None:
                raise ValueError("native memory extension not attached")
            h = memory(h)
        logits = self.lm_head(h)

        out: Dict[str, Any] = {
            "logits": logits,
            "hidden": h,
            "aux_loss": total_aux / max(len(self.layers), 1),
            "routing_weights": routing_weights,
        }
        if labels is not None:
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            ce = F.cross_entropy(
                shift_logits.view(-1, self.vocab_size),
                shift_labels.view(-1),
                ignore_index=-100,
            )
            out["ce_loss"] = ce
            out["loss"] = ce + aux_loss_coef * out["aux_loss"]
        return out

    @torch.no_grad()
    def generate(
        self,
        tokenizer: VincentNeutralTokenizer,
        prompt: str,
        *,
        max_new_tokens: int = 32,
        temperature: float = 0.0,
        memory_enabled: bool = False,
    ) -> Dict[str, Any]:
        """Standalone autoregressive generation using Vincent-native weights & tokenizer."""
        self.eval()
        rendered = tokenizer.render_chat(
            [{"role": "user", "content": prompt}], add_generation_prompt=True
        )
        ids = tokenizer.encode(rendered)
        if len(ids) >= self.max_seq_len:
            ids = ids[-(self.max_seq_len - max_new_tokens - 1) :]
        generated: List[int] = []
        stop_ids = {tokenizer.eos_token_id, tokenizer.special_to_id["<|vincent_end|>"]}

        device = next(self.parameters()).device
        cur = torch.tensor([ids], dtype=torch.long, device=device)
        for _ in range(max_new_tokens):
            if cur.shape[1] >= self.max_seq_len:
                break
            logits = (self.forward(cur, memory_enabled=True) if memory_enabled else self.forward(cur))["logits"][:, -1, :]
            if temperature <= 0.0:
                next_tok = int(logits.argmax(dim=-1).item())
            else:
                probs = F.softmax(logits / temperature, dim=-1)
                next_tok = int(torch.multinomial(probs, num_samples=1).item())
            generated.append(next_tok)
            cur = torch.cat([cur, torch.tensor([[next_tok]], dtype=torch.long, device=device)], dim=1)
            if next_tok in stop_ids:
                break

        return {
            "prompt_tokens": len(ids),
            "generated_tokens": len(generated),
            "generated_ids": generated,
            "generated_text": tokenizer.decode(generated, skip_special_tokens=True),
        }


def build_vincent_native_model(
    payloads: Sequence[Any],
    *,
    vocab_size: int,
    d_model: int = 128,
    num_heads: int = 4,
    kv_latent_dim: int = 64,
    num_layers: int = 3,
    max_seq_len: int = 512,
    use_int8_peer_weights: bool = True,
    top_k: Optional[int] = None,
    seed: int = 261213,
) -> Tuple[VincentNativeLM, Dict[str, Any]]:
    """Construct VincentNativeLM with balanced multi-peer routing per layer."""
    if not payloads:
        raise ValueError("At least one peer payload is required")
    torch.manual_seed(seed)

    ordered = sorted(payloads, key=lambda p: (p.kind, p.repo))
    # Guarantee competitive multi-peer routing (>=2 peers/layer) whenever >=2 peers exist
    max_multi_layers = max(1, len(ordered) // 2)
    actual_layers = max(1, min(num_layers, max_multi_layers))
    layer_buckets: List[List[Any]] = [[] for _ in range(actual_layers)]
    for idx, p in enumerate(ordered):
        layer_buckets[idx % actual_layers].append(p)

    layer_peer_specs: List[List[Dict[str, Any]]] = []
    for bucket in layer_buckets:
        specs = []
        for p in bucket:
            if p.kind == "swiglu_expert":
                gate = p.tensors["gate_proj.weight"]
                in_dim, mid_dim, out_dim = int(gate.shape[1]), int(gate.shape[0]), int(gate.shape[1])
            elif p.kind == "matrix_proj":
                w = p.tensors["weight"]
                in_dim, mid_dim, out_dim = int(w.shape[1]), int(w.shape[0]), int(w.shape[0])
            elif p.kind == "norm_spectral":
                nw = p.tensors["norm_weight"]
                in_dim, mid_dim, out_dim = int(nw.shape[0]), int(nw.shape[0]), int(nw.shape[0])
            else:
                raise ValueError(f"Unknown peer kind: {p.kind}")
            specs.append(
                {
                    "repo": p.repo,
                    "revision": p.revision,
                    "kind": p.kind,
                    "quant_format": p.quant_format,
                    "in_dim": in_dim,
                    "mid_dim": mid_dim,
                    "out_dim": out_dim,
                    "rights_category": p.rights.get("resolution_category"),
                    "source_hashes": p.source_hashes,
                }
            )
        layer_peer_specs.append(specs)

    config = {
        "schema": CHECKPOINT_SCHEMA,
        "architecture": "VincentNativeLM",
        "source_backbone": None,
        "external_model_routing": False,
        "vocab_size": int(vocab_size),
        "d_model": int(d_model),
        "num_heads": int(num_heads),
        "kv_latent_dim": int(kv_latent_dim),
        "num_layers": actual_layers,
        "max_seq_len": int(max_seq_len),
        "use_int8_peer_weights": bool(use_int8_peer_weights),
        "top_k": top_k,
        "peer_count": len(ordered),
        "layer_peer_specs": layer_peer_specs,
    }

    model = VincentNativeLM(config)
    payload_by_repo = {p.repo: p for p in ordered}
    integration_stats: Dict[str, Any] = {}
    for idx, (_, peer_mod) in enumerate(model.iter_peers()):
        p = payload_by_repo[peer_mod.repo]
        integration_stats[p.repo] = peer_mod.load_peer_tensors(p.tensors, seed=seed + idx * 31)

    total_params = sum(t.numel() for t in model.parameters())
    total_buffers = sum(t.numel() for t in model.buffers())
    build_report = {
        "peer_count": len(ordered),
        "num_layers": actual_layers,
        "trainable_parameters": int(total_params),
        "frozen_peer_elements": int(total_buffers),
        "use_int8_peer_weights": bool(use_int8_peer_weights),
        "per_peer_alignment_and_quant": integration_stats,
    }
    return model, build_report


def save_vincent_checkpoint(
    model: VincentNativeLM,
    tokenizer: VincentNeutralTokenizer,
    output_dir: Path,
    *,
    max_shard_bytes: int = 128 * 1024 * 1024,
    extra_provenance: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Transactionally save a standalone sharded safetensors Vincent-native checkpoint."""
    from safetensors.torch import save_file

    out = Path(output_dir)
    if out.exists() or out.is_symlink():
        raise FileExistsError(f"Checkpoint destination already exists: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=".vincent-ckpt-", dir=out.parent))

    try:
        state = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
        weight_map: Dict[str, str] = {}
        shard_hashes: Dict[str, str] = {}
        buf: Dict[str, torch.Tensor] = {}
        buf_bytes = 0
        total_bytes = 0

        def flush() -> None:
            nonlocal buf, buf_bytes
            if not buf:
                return
            name = f"model-{len(shard_hashes) + 1:05d}.safetensors"
            fpath = tmp / name
            save_file(buf, str(fpath), metadata={"format": "pt", "schema": CHECKPOINT_SCHEMA})
            with fpath.open("rb") as fh:
                os.fsync(fh.fileno())
            shard_hashes[name] = _file_sha256(fpath)
            for k in buf:
                weight_map[k] = name
            buf = {}
            buf_bytes = 0

        for k in sorted(state):
            t = state[k]
            t_bytes = int(t.numel() * t.element_size())
            if buf and buf_bytes + t_bytes > max_shard_bytes:
                flush()
            buf[k] = t
            buf_bytes += t_bytes
            total_bytes += t_bytes
        flush()

        index_doc = {
            "metadata": {"total_size": total_bytes, "schema": CHECKPOINT_SCHEMA},
            "weight_map": weight_map,
        }
        index_path = tmp / "model.safetensors.index.json"
        index_path.write_text(json.dumps(index_doc, sort_keys=True, indent=2), encoding="utf-8")

        cfg_path = tmp / "config.json"
        cfg_path.write_text(json.dumps(model.config, sort_keys=True, indent=2), encoding="utf-8")

        tok_sha = tokenizer.save(tmp / "tokenizer.json")

        manifest = {
            "schema": CHECKPOINT_SCHEMA,
            "source_backbone": None,
            "peer_count": len(model.peer_ids),
            "peer_ids": list(model.peer_ids),
            "tensor_count": len(weight_map),
            "payload_bytes": total_bytes,
            "shard_sha256": shard_hashes,
            "index_sha256": _file_sha256(index_path),
            "config_sha256": _file_sha256(cfg_path),
            "tokenizer_file_sha256": tok_sha,
            "extra_provenance": extra_provenance or {},
        }
        manifest_path = tmp / "provenance_manifest.json"
        manifest_path.write_text(json.dumps(manifest, sort_keys=True, indent=2), encoding="utf-8")

        os.replace(tmp, out)
        return manifest
    finally:
        if tmp.exists():
            shutil.rmtree(tmp)


def load_vincent_checkpoint(ckpt_dir: Path) -> Tuple[VincentNativeLM, VincentNeutralTokenizer, Dict[str, Any]]:
    """Verify every shard SHA-256 and restore a standalone VincentNativeLM from disk."""
    from safetensors.torch import load_file

    root = Path(ckpt_dir)
    manifest = json.loads((root / "provenance_manifest.json").read_text(encoding="utf-8"))
    if manifest.get("schema") != CHECKPOINT_SCHEMA or manifest.get("source_backbone") is not None:
        raise ValueError("Invalid Vincent checkpoint manifest")

    if _file_sha256(root / "config.json") != manifest["config_sha256"]:
        raise ValueError("Checkpoint config.json checksum mismatch")
    if _file_sha256(root / "model.safetensors.index.json") != manifest["index_sha256"]:
        raise ValueError("Checkpoint index checksum mismatch")
    if _file_sha256(root / "tokenizer.json") != manifest["tokenizer_file_sha256"]:
        raise ValueError("Checkpoint tokenizer checksum mismatch")

    config = json.loads((root / "config.json").read_text(encoding="utf-8"))
    tokenizer = VincentNeutralTokenizer.load(root / "tokenizer.json")
    index = json.loads((root / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]

    state: Dict[str, torch.Tensor] = {}
    for shard_name, expected_sha in manifest["shard_sha256"].items():
        shard_path = root / shard_name
        if _file_sha256(shard_path) != expected_sha:
            raise ValueError(f"Checkpoint shard corrupted: {shard_name}")
        loaded = load_file(str(shard_path), device="cpu")
        for k, v in loaded.items():
            if index.get(k) != shard_name:
                raise ValueError(f"Index/shard mismatch on tensor {k}")
            state[k] = v

    if set(state) != set(index):
        raise ValueError("Restored tensor keys do not match checkpoint index")

    model = VincentNativeLM(config)
    model.load_state_dict(state, strict=True)
    return model, tokenizer, manifest
