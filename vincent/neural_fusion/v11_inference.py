"""Vincent AI V11 — Integrated Latent KV Caching, Quantization & Memory-Efficient Inference.

Connects directly to ``VincentNativeLM`` and ``VincentLatentAttention``:
1. ``CompressedLatentKVCache``: caches compressed ``kv_latent`` [B, T, kv_latent_dim]
   tensors instead of uncompressed K+V (2*d_model / kv_latent_dim reduction), with
   optional per-token INT8 KV quantization and attention-sink sliding window eviction.
2. ``QuantizedLinearInt8`` & ``quantize_model_trunk_int8``: symmetric per-channel
   INT8 post-training quantization on trunk ``nn.Linear`` layers with measured
   weight/logit distortion audit (never mutates parent).
3. ``V11InferenceEngine``: verified causal KV-cache forward parity, sparse top-k
   peer routing, top-p/temperature/repetition-penalty streaming decode, optional
   ``PersistentSemanticMemory`` injection, and latency/memory telemetry.
"""
from __future__ import annotations

import copy
import time
from dataclasses import dataclass
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .v11_context_memory import PersistentSemanticMemory, StreamingContextWindow
from .vincent_native.alignment_and_compression import dequantize_int8_per_channel, quantize_int8_per_channel
from .vincent_native.architecture import (
    VincentLatentAttention,
    VincentNativeLM,
    _apply_rope,
    load_vincent_checkpoint,
)
from .vincent_native.tokenizer import VincentNeutralTokenizer

__all__ = [
    "CompressedLatentKVCache",
    "QuantizedLinearInt8",
    "quantize_model_trunk_int8",
    "V11InferenceConfig",
    "V11InferenceEngine",
]


class CompressedLatentKVCache:
    """Stores compressed kv_latent tensors (FP32 or per-token INT8) with sink-window bounds."""

    def __init__(
        self,
        num_layers: int,
        d_model: int,
        kv_latent_dim: int,
        *,
        quantize_int8: bool = False,
        max_cache_tokens: Optional[int] = None,
        num_sink_tokens: int = 4,
    ) -> None:
        self.num_layers = int(num_layers)
        self.d_model = int(d_model)
        self.kv_latent_dim = int(kv_latent_dim)
        self.quantize_int8 = bool(quantize_int8)
        self.max_cache_tokens = int(max_cache_tokens) if max_cache_tokens is not None else None
        self.num_sink_tokens = int(num_sink_tokens)
        if self.num_sink_tokens < 0:
            raise ValueError("num_sink_tokens must be >= 0")
        # tail = max_cache_tokens - sinks must be >= 1: a zero tail makes ``x[:, -0:]`` return the
        # WHOLE tensor (silently disabling eviction) and a negative tail corrupts the window.
        if self.max_cache_tokens is not None and self.max_cache_tokens <= self.num_sink_tokens:
            raise ValueError("max_cache_tokens must exceed num_sink_tokens")
        self._latents: List[Optional[torch.Tensor]] = [None] * self.num_layers
        self._scales: List[Optional[torch.Tensor]] = [None] * self.num_layers
        self._total_seen_tokens: int = 0
        self.evicted_tokens: int = 0

    @property
    def cached_tokens(self) -> int:
        t = self._latents[0]
        return int(t.shape[1]) if t is not None else 0

    @property
    def total_seen_tokens(self) -> int:
        return self._total_seen_tokens

    def _quantize_chunk(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        xf = x.detach().float()
        max_abs = xf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
        scale = (max_abs / 127.0).contiguous()
        q = torch.clamp(torch.round(xf / scale), -127, 127).to(torch.int8).contiguous()
        return q, scale

    def update(self, layer_idx: int, new_kv_latent: torch.Tensor) -> torch.Tensor:
        if layer_idx == 0:
            self._total_seen_tokens += int(new_kv_latent.shape[1])

        if self.quantize_int8:
            q_new, s_new = self._quantize_chunk(new_kv_latent)
            if self._latents[layer_idx] is None:
                q_all, s_all = q_new, s_new
            else:
                q_all = torch.cat([self._latents[layer_idx], q_new], dim=1)
                s_all = torch.cat([self._scales[layer_idx], s_new], dim=1)
            if self.max_cache_tokens is not None and q_all.shape[1] > self.max_cache_tokens:
                drop = q_all.shape[1] - self.max_cache_tokens
                tail = self.max_cache_tokens - self.num_sink_tokens
                q_all = torch.cat([q_all[:, : self.num_sink_tokens, :], q_all[:, -tail:, :]], dim=1)
                s_all = torch.cat([s_all[:, : self.num_sink_tokens, :], s_all[:, -tail:, :]], dim=1)
                if layer_idx == 0:
                    self.evicted_tokens += drop
            self._latents[layer_idx] = q_all
            self._scales[layer_idx] = s_all
            return (q_all.to(new_kv_latent.dtype) * s_all.to(new_kv_latent.dtype)).contiguous()

        prev = self._latents[layer_idx]
        all_lat = new_kv_latent if prev is None else torch.cat([prev, new_kv_latent], dim=1)
        if self.max_cache_tokens is not None and all_lat.shape[1] > self.max_cache_tokens:
            drop = all_lat.shape[1] - self.max_cache_tokens
            tail = self.max_cache_tokens - self.num_sink_tokens
            all_lat = torch.cat([all_lat[:, : self.num_sink_tokens, :], all_lat[:, -tail:, :]], dim=1)
            if layer_idx == 0:
                self.evicted_tokens += drop
        self._latents[layer_idx] = all_lat
        return all_lat

    def memory_report(self) -> Dict[str, Any]:
        lat_bytes = sum(int(t.numel() * t.element_size()) for t in self._latents if t is not None)
        sc_bytes = sum(int(s.numel() * s.element_size()) for s in self._scales if s is not None)
        actual_bytes = lat_bytes + sc_bytes
        t_first = self._latents[0]
        bsz = int(t_first.shape[0]) if t_first is not None else 1
        uncompressed_bytes = self.num_layers * bsz * self.cached_tokens * 2 * self.d_model * 4
        ratio = uncompressed_bytes / max(actual_bytes, 1) if actual_bytes > 0 else 1.0
        return {
            "cached_tokens": self.cached_tokens,
            "total_seen_tokens": self._total_seen_tokens,
            "evicted_tokens": self.evicted_tokens,
            "quantize_int8": self.quantize_int8,
            "actual_cache_bytes": actual_bytes,
            "equivalent_uncompressed_fp32_kv_bytes": uncompressed_bytes,
            "kv_compression_ratio": round(ratio, 2),
        }


class QuantizedLinearInt8(nn.Module):
    """Inference-only per-output-channel symmetric INT8 replacement for ``nn.Linear``."""

    def __init__(self, linear: nn.Linear) -> None:
        super().__init__()
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        q, s, info = quantize_int8_per_channel(linear.weight.detach())
        self.register_buffer("weight_q", q)
        self.register_buffer("weight_scale", s)
        if linear.bias is not None:
            self.register_buffer("bias", linear.bias.detach().clone())
        else:
            self.bias = None
        self.quant_info = info

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = dequantize_int8_per_channel(self.weight_q, self.weight_scale, dtype=x.dtype)
        b = self.bias.to(x.dtype) if self.bias is not None else None
        return F.linear(x, w, b)


def quantize_model_trunk_int8(
    model: VincentNativeLM,
    *,
    quantize_lm_head: bool = False,
    min_elements: int = 64,
) -> Tuple[VincentNativeLM, Dict[str, Any]]:
    """Return a deep-copied ``VincentNativeLM`` with trunk ``nn.Linear`` weights quantized to INT8."""
    q_model = copy.deepcopy(model).eval()
    fp32_bytes_before = 0
    int8_bytes_after = 0
    replaced: List[str] = []
    rel_errors: List[float] = []

    def _replace_children(parent_mod: nn.Module, prefix: str = "") -> None:
        nonlocal fp32_bytes_before, int8_bytes_after
        for child_name, child in list(parent_mod.named_children()):
            full_name = f"{prefix}.{child_name}" if prefix else child_name
            if isinstance(child, nn.Linear):
                if child_name == "lm_head" and not quantize_lm_head:
                    continue
                if child_name == "router":
                    continue
                if child.weight.numel() < min_elements:
                    continue
                qlin = QuantizedLinearInt8(child).to(child.weight.device)
                setattr(parent_mod, child_name, qlin)
                fp32_bytes_before += int(qlin.quant_info["fp32_bytes"])
                int8_bytes_after += int(qlin.quant_info["int8_bytes"])
                rel_errors.append(float(qlin.quant_info["rel_l2_error"]))
                replaced.append(full_name)
            else:
                _replace_children(child, full_name)

    _replace_children(q_model)
    report = {
        "layers_quantized": len(replaced),
        "quantized_modules": replaced,
        "fp32_bytes_before": fp32_bytes_before,
        "int8_bytes_after": int8_bytes_after,
        "compression_ratio": round(fp32_bytes_before / max(int8_bytes_after, 1), 2) if fp32_bytes_before else 1.0,
        "max_weight_rel_l2_error": round(max(rel_errors), 6) if rel_errors else 0.0,
        "mean_weight_rel_l2_error": round(sum(rel_errors) / len(rel_errors), 6) if rel_errors else 0.0,
    }
    return q_model, report


def _attn_forward_cached(
    attn: VincentLatentAttention,
    x: torch.Tensor,
    cache: CompressedLatentKVCache,
    layer_idx: int,
) -> torch.Tensor:
    bsz, q_len, _ = x.shape
    past_len = cache.cached_tokens if layer_idx == 0 else (
        int(cache._latents[layer_idx].shape[1]) if cache._latents[layer_idx] is not None else 0
    )

    q = attn.q_proj(x).view(bsz, q_len, attn.num_heads, attn.head_dim).transpose(1, 2)
    kv_new = attn.kv_norm(attn.kv_down(x))
    kv_all = cache.update(layer_idx, kv_new)
    total_len = int(kv_all.shape[1])

    k = attn.k_up(kv_all).view(bsz, total_len, attn.num_heads, attn.head_dim).transpose(1, 2)
    v = attn.v_up(kv_all).view(bsz, total_len, attn.num_heads, attn.head_dim).transpose(1, 2)

    q = attn.q_norm(q)
    k = attn.k_norm(k)

    rope_cap = int(attn.rope_cos.shape[2])
    if total_len > rope_cap or q_len > rope_cap:
        # Clamping positions to the table end would silently alias distinct positions.
        raise ValueError(
            f"Cached context ({total_len}) exceeds RoPE table ({rope_cap}); set max_cache_tokens <= {rope_cap}"
        )
    if q_len <= total_len:
        q_start = total_len - q_len
        q_idx = torch.arange(q_start, total_len, device=x.device).clamp_max(rope_cap - 1)
        k_idx = torch.arange(0, total_len, device=x.device).clamp_max(rope_cap - 1)
    else:
        q_idx = torch.arange(0, q_len, device=x.device).clamp_max(rope_cap - 1)
        sink = min(cache.num_sink_tokens, total_len)
        tail = total_len - sink
        k_idx = torch.cat(
            [
                torch.arange(0, sink, device=x.device),
                torch.arange(q_len - tail, q_len, device=x.device),
            ],
            dim=0,
        ).clamp_max(rope_cap - 1)

    q_cos = attn.rope_cos[:, :, q_idx, :].to(q.dtype)
    q_sin = attn.rope_sin[:, :, q_idx, :].to(q.dtype)
    k_cos = attn.rope_cos[:, :, k_idx, :].to(k.dtype)
    k_sin = attn.rope_sin[:, :, k_idx, :].to(k.dtype)

    q = _apply_rope(q, q_cos, q_sin)
    k = _apply_rope(k, k_cos, k_sin)

    if past_len == 0 and total_len == q_len:
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    elif q_len == 1:
        out = F.scaled_dot_product_attention(q, k, v, is_causal=False)
    else:
        mask = k_idx[None, :] <= q_idx[:, None]
        mask[:, 0] = True
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)

    return attn.o_proj(out.transpose(1, 2).contiguous().view(bsz, q_len, attn.d_model))


@dataclass(frozen=True)
class V11InferenceConfig:
    quantize_kv_int8: bool = False
    sparse_top_k: Optional[int] = None
    max_cache_tokens: Optional[int] = None
    num_sink_tokens: int = 4
    prefill_chunk_size: int = 128
    repetition_penalty: float = 1.0
    top_p: float = 1.0


class V11InferenceEngine:
    """Memory-efficient standalone inference engine for ``VincentNativeLM``."""

    def __init__(
        self,
        model: VincentNativeLM,
        tokenizer: VincentNeutralTokenizer,
        *,
        config: Optional[V11InferenceConfig] = None,
        memory: Optional[PersistentSemanticMemory] = None,
    ) -> None:
        if model.config.get("source_backbone") is not None:
            raise ValueError("Model-neutral VincentNativeLM required (source_backbone=None)")
        self.model = model.eval()
        self.tokenizer = tokenizer
        self.config = config or V11InferenceConfig()
        self.memory = memory
        self.device = next(model.parameters()).device
        self._window = StreamingContextWindow(
            window_size=self.config.max_cache_tokens or self.model.max_seq_len,
            num_sink_tokens=self.config.num_sink_tokens,
        )
        if self.config.sparse_top_k is not None:
            for layer in self.model.layers:
                layer.top_k = min(int(self.config.sparse_top_k), layer.num_peers)

    @classmethod
    def from_checkpoint(
        cls,
        ckpt_dir: Any,
        *,
        device: str = "cpu",
        quantize_trunk_int8: bool = False,
        config: Optional[V11InferenceConfig] = None,
        memory: Optional[PersistentSemanticMemory] = None,
    ) -> Tuple["V11InferenceEngine", Dict[str, Any]]:
        t0 = time.perf_counter()
        model, tok, manifest = load_vincent_checkpoint(ckpt_dir)
        q_report = None
        if quantize_trunk_int8:
            model, q_report = quantize_model_trunk_int8(model)
        model = model.to(device).eval()
        engine = cls(model, tok, config=config, memory=memory)
        return engine, {
            "load_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "peer_count": len(model.peer_ids),
            "index_sha256": manifest.get("index_sha256"),
            "trunk_quantization": q_report,
        }

    @torch.no_grad()
    def forward_cached(
        self, input_ids: torch.Tensor, cache: CompressedLatentKVCache, *, last_only: bool = False
    ) -> torch.Tensor:
        h = self.model.embed(input_ids.to(self.device))
        for idx, layer in enumerate(self.model.layers):
            h = h + _attn_forward_cached(layer.attn, layer.attn_norm(h), cache, idx)
            m = layer.moe_norm(h)
            logits = layer.router(m)
            if layer.num_peers == 1:
                gates = torch.sigmoid(logits)
            else:
                probs = F.softmax(logits, dim=-1)
                if layer.top_k < layer.num_peers:
                    vals, top_idx = torch.topk(probs, layer.top_k, dim=-1)
                    mask = torch.zeros_like(probs)
                    mask.scatter_(-1, top_idx, vals)
                    gates = mask / mask.sum(dim=-1, keepdim=True).clamp_min(1e-8)
                else:
                    gates = probs
            mixed = torch.zeros_like(m)
            if layer.top_k < layer.num_peers:
                active = gates.amax(dim=(0, 1)).nonzero(as_tuple=True)[0].tolist()
            else:
                active = range(layer.num_peers)
            for p_idx in active:
                mixed = mixed + gates[..., p_idx : p_idx + 1] * layer.peers[p_idx](m)
            h = h + mixed
        out = self.model.lm_head(self.model.final_norm(h[:, -1:, :] if last_only else h))
        if not torch.isfinite(out).all():
            raise FloatingPointError("Non-finite logits emitted during cached inference")
        return out

    def _sample_next_token(
        self,
        logits: torch.Tensor,
        generated: Sequence[int],
        *,
        temperature: float,
        top_p: float,
        repetition_penalty: float,
    ) -> int:
        vec = logits.squeeze(0).float().clone()
        if repetition_penalty != 1.0 and generated:
            for tid in set(generated):
                if vec[tid] > 0:
                    vec[tid] /= repetition_penalty
                else:
                    vec[tid] *= repetition_penalty
        if temperature <= 0.0:
            return int(vec.argmax(dim=-1).item())
        probs = F.softmax(vec / temperature, dim=-1)
        if 0.0 < top_p < 1.0:
            sorted_p, sorted_idx = torch.sort(probs, descending=True)
            cdf = torch.cumsum(sorted_p, dim=-1)
            keep = cdf <= top_p
            keep[0] = True
            filtered = torch.where(keep, sorted_p, torch.zeros_like(sorted_p))
            filtered = filtered / filtered.sum().clamp_min(1e-8)
            pick = int(torch.multinomial(filtered, num_samples=1).item())
            return int(sorted_idx[pick].item())
        return int(torch.multinomial(probs, num_samples=1).item())

    @torch.no_grad()
    def generate_stream(
        self,
        prompt: str,
        *,
        max_new_tokens: int = 32,
        temperature: float = 0.0,
        use_memory: bool = False,
        memory_exclude_splits: Sequence[str] = ("heldout",),
    ) -> Iterator[Dict[str, Any]]:
        effective_prompt = prompt
        retrieved_memories: List[Dict[str, Any]] = []
        if use_memory and self.memory is not None:
            effective_prompt, retrieved_memories = self.memory.build_memory_augmented_prompt(
                prompt,
                self.tokenizer,
                max_memory_tokens=max(64, self.model.max_seq_len // 2),
                exclude_splits=memory_exclude_splits,
            )

        rendered = self.tokenizer.render_chat(
            [{"role": "user", "content": effective_prompt}], add_generation_prompt=True
        )
        raw_ids = self.tokenizer.encode(rendered)
        max_prompt_budget = max(8, (self.config.max_cache_tokens or self.model.max_seq_len) - max_new_tokens - 1)
        if len(raw_ids) > max_prompt_budget:
            win = StreamingContextWindow(
                window_size=max_prompt_budget,
                num_sink_tokens=min(self.config.num_sink_tokens, max_prompt_budget // 4),
            )
            prompt_ids, _ = win.compact_ids(raw_ids)
        else:
            prompt_ids = raw_ids

        for event in self.generate_tokens(prompt_ids, max_new_tokens=max_new_tokens, temperature=temperature):
            yield {
                **event,
                "delta": self.tokenizer.decode([event["token_id"]], skip_special_tokens=True),
                "retrieved_memory_count": len(retrieved_memories),
            }

    @torch.no_grad()
    def generate_tokens(
        self,
        prompt_ids: Sequence[int],
        *,
        max_new_tokens: int,
        temperature: float,
        report_each: bool = True,
        check_budget=None,
    ) -> Iterator[Dict[str, Any]]:
        """Decode an already rendered chat without wrapping it in a second user turn."""
        context = min(self.config.max_cache_tokens or self.model.max_seq_len, self.model.max_seq_len)
        if not prompt_ids or len(prompt_ids) >= context or max_new_tokens < 1:
            raise ValueError("Invalid inference token budget")
        limit = min(max_new_tokens, context - len(prompt_ids))
        cache = CompressedLatentKVCache(
            len(self.model.layers),
            self.model.d_model,
            self.model.kv_latent_dim,
            quantize_int8=self.config.quantize_kv_int8,
            max_cache_tokens=context,
            num_sink_tokens=self.config.num_sink_tokens,
        )
        stops = {self.tokenizer.eos_token_id, self.tokenizer.special_to_id["<|vincent_end|>"]}
        t0 = time.perf_counter()
        for offset in range(0, len(prompt_ids), self.config.prefill_chunk_size):
            if check_budget is not None:
                check_budget()
            chunk = prompt_ids[offset : offset + self.config.prefill_chunk_size]
            logits = self.forward_cached(torch.tensor([chunk], dtype=torch.long, device=self.device),
                                         cache, last_only=True)[:, -1, :]

        generated: List[int] = []
        for step in range(limit):
            if check_budget is not None:
                check_budget()
            token = self._sample_next_token(logits, generated, temperature=temperature, top_p=self.config.top_p,
                                            repetition_penalty=self.config.repetition_penalty)
            generated.append(token)
            done = token in stops
            final = done or step + 1 == limit
            yield {
                "token_id": token,
                "step": step,
                "ttft_ms": round((time.perf_counter() - t0) * 1000, 2) if step == 0 else None,
                "prompt_tokens": len(prompt_ids),
                "completion_tokens": len(generated),
                "finished": done,
                "kv_cache": cache.memory_report() if report_each or final else {},
            }
            if final:
                break
            if check_budget is not None:
                check_budget()
            logits = self.forward_cached(torch.tensor([[token]], dtype=torch.long, device=self.device),
                                         cache, last_only=True)[:, -1, :]

    def generate(
        self,
        prompt: str,
        *,
        max_new_tokens: int = 32,
        temperature: float = 0.0,
        use_memory: bool = False,
        memory_exclude_splits: Sequence[str] = ("heldout",),
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        chunks = list(
            self.generate_stream(
                prompt,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                use_memory=use_memory,
                memory_exclude_splits=memory_exclude_splits,
            )
        )
        elapsed = max(time.perf_counter() - t0, 1e-6)
        ids = [c["token_id"] for c in chunks]
        return {
            "generated_text": self.tokenizer.decode(ids, skip_special_tokens=True),
            "generated_ids": ids,
            "prompt_tokens": chunks[0]["prompt_tokens"] if chunks else 0,
            "generated_tokens": len(ids),
            "ttft_ms": chunks[0]["ttft_ms"] if chunks else 0.0,
            "total_ms": round(elapsed * 1000.0, 2),
            "tokens_per_second": round(len(ids) / elapsed, 2),
            "kv_cache": chunks[-1]["kv_cache"] if chunks else {},
            "retrieved_memory_count": chunks[0]["retrieved_memory_count"] if chunks else 0,
        }
