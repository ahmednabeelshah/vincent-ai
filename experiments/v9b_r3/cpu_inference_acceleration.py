"""Exact CPU runtime acceleration for frozen Vincent evaluation.

No GPU, no reduced precision, no approximate kernels, no model mutation.

exact_batch_greedy
    Drop-in for paired_checkpoint_eval.batch_greedy with identical generated
    token ids. Each prompt is prefilled once; afterwards every unfinished
    prompt advances one token per step using per-row attention K/V caches
    (stored after QK-RMSNorm and RoPE), Mamba2 recurrent states and MLA latent
    caches. The prefix is never recomputed and the per-forward int8
    dequantization is shared by all decoded rows instead of one 4-row group.
    CPU GEMM results depend on matrix shape (measured: about 1e-5 absolute
    logit drift), so cached logits are not bitwise equal to full recompute.
    Tokens stay exact through a margin guard: a row whose top-1/top-2 logit
    margin is not far above the tolerance is recomputed exactly the way the
    reference computes it (same length-sorted group, same right-padded batch,
    same full forward) and the reference argmax is used. Audits recompute
    reference steps and fail closed on any token mismatch.

AblationCache
    Captures intermediate tensors of ONE real forward with hooks, then
    evaluates peer omissions and block mutes by reusing every unchanged layer,
    attention output and peer/block output, recomputing only the changed
    mixture sum (same operands, same order) and the later layers with their
    real modules. Results are bitwise equal to a full forward; the model's
    gains are never edited.

Unsupported module types make exact_batch_greedy fall back to the unchanged
reference batch_greedy (reported), never to an unverified path.
"""
from __future__ import annotations

import time
from contextlib import contextmanager
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
from torch.nn import functional as F

# Position-wise peer forwards that may be called on new positions only.
_POSITIONWISE = {
    ("vincent.neural_fusion.vincent_native.architecture", "HeterogeneousPeerBranch.forward"),
    ("vincent.fusion_research.quant_adapters", "ClampedSwiGLUBranch.forward"),
    ("vincent.fusion_research.quant_adapters", "unified_branch_factory.<locals>._SiTUBranch.forward"),
    ("vincent.fusion_research.quant_adapters", "unified_branch_factory.<locals>._LinearSliceBranch.forward"),
    ("vincent.neural_fusion.kimi_situ_expansion", "branch_factory.<locals>.SiTUBranch.forward"),
    ("vincent.neural_fusion.kimi_situ_expansion", "branch_factory.<locals>.LinearSliceBranch.forward"),
}
_MAMBA = ("vincent.fusion_research.quant_adapters", "Mamba2SSMBranch.forward")
_MLA = ("vincent.fusion_research.quant_adapters", "MLALatentAttentionBranch.forward")
_BANK = ("vincent.neural_fusion.expanded_fusion", "PeerBlockBank.forward")
_CORE = {
    "VincentNativeLM": ("vincent.neural_fusion.vincent_native.architecture", "VincentNativeLM.forward"),
    "HeterogeneousPeerMoELayer": ("vincent.neural_fusion.vincent_native.architecture", "HeterogeneousPeerMoELayer.forward"),
    "VincentLatentAttention": ("vincent.neural_fusion.vincent_native.architecture", "VincentLatentAttention.forward"),
    "RMSNorm": ("vincent.neural_fusion.vincent_native.architecture", "RMSNorm.forward"),
}


def _sig(module) -> Tuple[str, str]:
    f = type(module).forward
    return (getattr(f, "__module__", ""), getattr(f, "__qualname__", ""))


def _branch_kind(module) -> str:
    s = _sig(module)
    if s in _POSITIONWISE:
        return "pos"
    if s == _MAMBA:
        return "mamba"
    if s == _MLA:
        return "mla"
    raise NotImplementedError(f"Unverified peer forward {s}")


def decode_plan(model) -> List[List[Tuple[str, Any]]]:
    """Validate the exact module graph; raise NotImplementedError for anything unverified."""
    if _sig(model) != _CORE["VincentNativeLM"] or model.training:
        raise NotImplementedError("Frozen VincentNativeLM required")
    for name in ("final_norm",):
        if _sig(getattr(model, name)) != _CORE["RMSNorm"]:
            raise NotImplementedError("Unverified final norm")
    plan = []
    for layer in model.layers:
        if _sig(layer) != _CORE["HeterogeneousPeerMoELayer"] or _sig(layer.attn) != _CORE["VincentLatentAttention"]:
            raise NotImplementedError("Unverified layer")
        for norm in (layer.attn_norm, layer.moe_norm, layer.attn.kv_norm, layer.attn.q_norm, layer.attn.k_norm):
            if _sig(norm) != _CORE["RMSNorm"]:
                raise NotImplementedError("Unverified norm")
        peers = []
        for peer in layer.peers:
            if _sig(peer) == _BANK:
                kinds = [_branch_kind(peer.base)] + [_branch_kind(b) for b in peer.blocks]
                if kinds[0] != "pos":
                    raise NotImplementedError("Sequence-mixing bank base")
                peers.append(("bank_pos" if set(kinds) == {"pos"} else "bank_mixed", kinds))
            else:
                peers.append((_branch_kind(peer), None))
        plan.append(peers)
    return plan


def _gates(layer, m):
    """Exactly the gate computation of HeterogeneousPeerMoELayer.forward."""
    logits = layer.router(m)
    if layer.num_peers == 1:
        return torch.sigmoid(logits)
    probs = F.softmax(logits, dim=-1)
    if layer.top_k < layer.num_peers:
        topk_vals, topk_idx = torch.topk(probs, layer.top_k, dim=-1)
        mask = torch.zeros_like(probs)
        mask.scatter_(-1, topk_idx, topk_vals)
        return mask / mask.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    return probs


class _DecodeState:
    """Per-row caches for one wave; LVPA stores latent values instead of expanded values."""

    def __init__(self, model, plan, rows: int, capacity: int, *, lvpa: bool = False) -> None:
        a = model.layers[0].attn
        self.capacity = capacity
        self.lvpa = bool(lvpa)
        self.k = [torch.zeros(rows, layer.attn.num_heads, capacity, layer.attn.head_dim)
                  for layer in model.layers]
        if self.lvpa:
            self.v = []
            self.z = [torch.zeros(rows, capacity, layer.attn.kv_latent_dim)
                      for layer in model.layers]
        else:
            self.v = [torch.zeros(rows, layer.attn.num_heads, capacity, layer.attn.head_dim)
                      for layer in model.layers]
            self.z = []
        self.seq: Dict[Tuple[int, int, int], torch.Tensor] = {}
        for li, (layer, peers) in enumerate(zip(model.layers, plan)):
            for pi, (kind, kinds) in enumerate(peers):
                mods = ([(-1, layer.peers[pi])] if kinds is None else
                        [(bi, b) for bi, b in enumerate(layer.peers[pi].blocks)])
                for bi, mod in mods:
                    k = kind if kinds is None else kinds[bi + 1]
                    if k == "mamba":
                        self.seq[(li, pi, bi)] = torch.zeros(rows, mod.state_dim)
                    elif k == "mla":
                        self.seq[(li, pi, bi)] = torch.zeros(rows, capacity, mod.latent_rank)

    def compact(self, keep: torch.Tensor) -> None:
        self.k = [t.index_select(0, keep) for t in self.k]
        if self.lvpa:
            self.z = [t.index_select(0, keep) for t in self.z]
        else:
            self.v = [t.index_select(0, keep) for t in self.v]
        self.seq = {key: t.index_select(0, keep) for key, t in self.seq.items()}

    def nbytes(self) -> int:
        values = self.z if self.lvpa else self.v
        ts = [*self.k, *values, *self.seq.values()]
        return sum(t.numel() * t.element_size() for t in ts)


def _rope_rows(attn, pos: torch.Tensor, dtype):
    cos = attn.rope_cos[0, 0].index_select(0, pos).to(dtype)[:, None, None, :]
    sin = attn.rope_sin[0, 0].index_select(0, pos).to(dtype)[:, None, None, :]
    return cos, sin


def _lvpa_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    latent_values: torch.Tensor,
    value_weight: torch.Tensor,
    *,
    mask: Optional[torch.Tensor] = None,
    is_causal: bool = False,
) -> torch.Tensor:
    """Exact latent-value pullback: softmax(QKᵀ)V becomes (softmax(QKᵀ)C)Wvᵀ.

    q/k: [batch, heads, query/key, head_dim]
    latent_values: [batch, key, latent_dim]
    value_weight: [heads * head_dim, latent_dim]
    """
    if q.ndim != 4 or k.ndim != 4 or latent_values.ndim != 3 or value_weight.ndim != 2:
        raise ValueError("LVPA tensor ranks")
    batch, heads, query_len, head_dim = q.shape
    key_len = k.shape[-2]
    latent_dim = latent_values.shape[-1]
    if (k.shape[:2] != (batch, heads) or k.shape[-1] != head_dim or
            latent_values.shape[:2] != (batch, key_len) or
            value_weight.shape != (heads * head_dim, latent_dim)):
        raise ValueError("LVPA tensor dimensions")
    if is_causal and query_len != key_len:
        raise ValueError("LVPA causal prefill requires equal query/key lengths")
    scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * (head_dim ** -0.5)
    if is_causal:
        allowed = torch.ones((query_len, key_len), dtype=torch.bool, device=q.device).tril()
        scores = scores.masked_fill(~allowed[None, None, :, :], float("-inf"))
    if mask is not None:
        scores = scores.masked_fill(~mask.to(device=q.device, dtype=torch.bool), float("-inf"))
    probabilities = torch.softmax(scores, dim=-1).to(latent_values.dtype)
    latent_context = torch.matmul(probabilities, latent_values.unsqueeze(1))
    per_head_value = value_weight.reshape(heads, head_dim, latent_dim).transpose(-1, -2)
    return torch.matmul(latent_context, per_head_value[None, :, :, :])


def _supports_lvpa(model) -> bool:
    try:
        for layer in model.layers:
            a = layer.attn
            w = a.v_up.weight
            if (getattr(a.v_up, "bias", None) is not None or w.ndim != 2 or
                    w.shape[0] != a.num_heads * a.head_dim or
                    w.shape[1] != a.kv_latent_dim or
                    a.kv_down.out_features != a.kv_latent_dim):
                return False
        return bool(len(model.layers))
    except (AttributeError, TypeError, ValueError):
        return False


def _mamba_full(blk, x, last):
    v = blk.in_bridge(x)
    proj = F.linear(v, blk._get("in_proj", x.dtype))
    u, z = proj.chunk(2, dim=-1)
    decay = torch.sigmoid(blk.decay_logits.to(x.dtype))
    bsz, seqlen, sdim = u.shape
    state = u.new_zeros((bsz, sdim))
    ys = []
    for t in range(seqlen):
        state = decay * state + (1.0 - decay) * u[:, t, :]
        ys.append(state)
    states = torch.stack(ys, dim=1)
    final = states[torch.arange(bsz), last]
    scan = states + u * blk.skip_d.to(x.dtype)
    gated = scan * F.silu(z)
    out = F.linear(gated, blk._get("out_proj", x.dtype))
    return blk.branch_scale * blk.branch_norm(blk.out_bridge(out)), final


def _mamba_step(blk, x, state):
    v = blk.in_bridge(x)
    proj = F.linear(v, blk._get("in_proj", x.dtype))
    u, z = proj.chunk(2, dim=-1)
    decay = torch.sigmoid(blk.decay_logits.to(x.dtype))
    state = decay * state + (1.0 - decay) * u[:, 0, :]
    scan = state[:, None, :] + u * blk.skip_d.to(x.dtype)
    gated = scan * F.silu(z)
    out = F.linear(gated, blk._get("out_proj", x.dtype))
    return blk.branch_scale * blk.branch_norm(blk.out_bridge(out)), state


def _mla_latent(blk, x):
    v = blk.in_bridge(x)
    return blk.kv_norm(F.linear(v, blk._get("kv_a", x.dtype)))


def _mla_finish(blk, attn):
    out = F.linear(attn, blk._get("kv_b", attn.dtype))
    return blk.branch_scale * blk.branch_norm(blk.out_bridge(out))


class _Runner:
    def __init__(self, model, plan, operator_compiler=None, *, lvpa: bool = False) -> None:
        self.model = model
        self.plan = plan
        self.operator_compiler = operator_compiler
        self.lvpa = bool(lvpa)

    def _positionwise(self, mod, x):
        if self.operator_compiler is not None:
            return self.operator_compiler.forward_branch(mod, x)
        return mod(x)

    def _branch(self, kind, mod, key, x, st, rows, pos, mask, last, prefill):
        if kind == "pos":
            return self._positionwise(mod, x)
        if kind == "mamba":
            if prefill:
                out, final = _mamba_full(mod, x, last)
            else:
                out, final = _mamba_step(mod, x, st.seq[key])
            st.seq[key][rows if prefill else slice(None)] = final
            return out
        if kind == "mla":
            lat = _mla_latent(mod, x)
            cache = st.seq[key]
            if prefill:
                cache[rows, : lat.shape[1]] = lat
                q = lat.unsqueeze(1)
                attn = F.scaled_dot_product_attention(q, q, q, is_causal=True).squeeze(1)
            else:
                cache[torch.arange(cache.shape[0]), pos] = lat[:, 0]
                keys = cache[:, : mask.shape[-1]].unsqueeze(1)
                attn = F.scaled_dot_product_attention(lat.unsqueeze(1), keys, keys, attn_mask=mask).squeeze(1)
            return _mla_finish(mod, attn)
        raise NotImplementedError(kind)

    def forward(self, ids, st, rows, pos, last, prefill, *, hidden_all=False):
        """prefill: ids [C,W] padded, rows = state rows, last = last valid index per row.
        decode: ids [R,1], pos = write position per row (all state rows)."""
        model = self.model
        if self.operator_compiler is not None:
            self.operator_compiler.begin_forward()
        h = model.embed(ids)
        mask = None
        if not prefill:
            width = int(pos.max()) + 1
            mask = (torch.arange(width)[None, :] <= pos[:, None])[:, None, None, :]
        for li, (layer, peers) in enumerate(zip(model.layers, self.plan)):
            attn = layer.attn
            a = layer.attn_norm(h)
            n, length, _ = a.shape
            q = attn.q_proj(a).view(n, length, attn.num_heads, attn.head_dim).transpose(1, 2)
            kv_lat = attn.kv_norm(attn.kv_down(a))
            k = attn.k_up(kv_lat).view(n, length, attn.num_heads, attn.head_dim).transpose(1, 2)
            v = None if self.lvpa else attn.v_up(kv_lat).view(n, length, attn.num_heads, attn.head_dim).transpose(1, 2)
            q = attn.q_norm(q)
            k = attn.k_norm(k)
            if prefill:
                cos = attn.rope_cos[:, :, :length, :].to(q.dtype)
                sin = attn.rope_sin[:, :, :length, :].to(q.dtype)
            else:
                cos, sin = _rope_rows(attn, pos, q.dtype)
            from vincent.neural_fusion.vincent_native.architecture import _apply_rope
            q = _apply_rope(q, cos, sin)
            k = _apply_rope(k, cos, sin)
            if prefill:
                st.k[li][rows, :, :length] = k
                if self.lvpa:
                    st.z[li][rows, :length] = kv_lat
                    out = _lvpa_attention(q, k, kv_lat, attn.v_up.weight, is_causal=True)
                else:
                    st.v[li][rows, :, :length] = v
                    out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            else:
                ar = torch.arange(n)
                st.k[li][ar, :, pos] = k[:, :, 0]
                width = mask.shape[-1]
                if self.lvpa:
                    st.z[li][ar, pos] = kv_lat[:, 0]
                    out = _lvpa_attention(q, st.k[li][:, :, :width], st.z[li][:, :width],
                                          attn.v_up.weight, mask=mask)
                else:
                    st.v[li][ar, :, pos] = v[:, :, 0]
                    out = F.scaled_dot_product_attention(q, st.k[li][:, :, :width],
                                                         st.v[li][:, :, :width], attn_mask=mask)
            out = out.transpose(1, 2).contiguous().view(n, length, attn.d_model)
            x = h + attn.o_proj(out)
            m = layer.moe_norm(x)
            gates = _gates(layer, m)
            mixed = torch.zeros_like(m)
            for pi, (peer, (kind, kinds)) in enumerate(zip(layer.peers, peers)):
                w = gates[..., pi: pi + 1]
                if layer.top_k < layer.num_peers and float(w.max().item()) == 0.0:
                    continue
                if kind == "pos":
                    y = self._branch("pos", peer, (li, pi, -1), m, st, rows, pos, mask, last, prefill)
                elif kind in ("bank_pos", "bank_mixed"):
                    y = self._branch("pos", peer.base, (li, pi, -1), m, st, rows, pos, mask, last, prefill)
                    for bi, (gain, block) in enumerate(zip(peer.gains, peer.blocks)):
                        block_kind = "pos" if kind == "bank_pos" else kinds[bi + 1]
                        y = y + gain.to(y.dtype) * self._branch(block_kind, block, (li, pi, bi), m, st, rows, pos, mask, last, prefill)
                else:
                    y = self._branch(kind, peer, (li, pi, -1), m, st, rows, pos, mask, last, prefill)
                mixed = mixed + w * y
            h = x + mixed
        if hidden_all:
            # Explicit research readout path. Existing accelerated behavior remains default.
            return model.final_norm(h)
        if prefill:
            h = h[torch.arange(h.shape[0]), last]
        else:
            h = h[:, 0]
        return model.lm_head(model.final_norm(h))


def _guard(logits, atol, rtol):
    finite = torch.isfinite(logits).all(-1)
    safe = torch.where(torch.isfinite(logits), logits, torch.zeros_like(logits))
    top = torch.topk(safe, 2, dim=-1).values
    margin = top[:, 0] - top[:, 1]
    tol = atol + rtol * safe.abs().amax(-1)
    return (margin <= tol) | ~finite, margin, tol



def load_portable_gemm(library_path):
    """Load the pinned C FP32 GEMM as an optional BridgeFolder compile backend."""
    import ctypes
    from pathlib import Path

    library = ctypes.CDLL(str(Path(library_path).resolve()))
    function = library.vf_gemm_f32
    float_pointer = ctypes.POINTER(ctypes.c_float)
    function.argtypes = [
        float_pointer, float_pointer, float_pointer,
        ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t,
    ]
    function.restype = ctypes.c_int
    backend_fn = library.vf_gemm_backend
    backend_fn.restype = ctypes.c_char_p
    backend = backend_fn().decode("ascii")

    def gemm(left, right):
        if (left.device.type != "cpu" or right.device.type != "cpu"
                or left.dtype != torch.float32 or right.dtype != torch.float32
                or left.ndim != 2 or right.ndim != 2
                or not left.is_contiguous() or not right.is_contiguous()):
            raise ValueError("portable GEMM requires contiguous CPU FP32 matrices")
        m, k = left.shape
        k2, n = right.shape
        if k != k2:
            raise ValueError("portable GEMM inner dimensions differ")
        output = torch.empty((m, n), dtype=torch.float32, device="cpu")
        rc = function(
            ctypes.cast(left.data_ptr(), float_pointer),
            ctypes.cast(right.data_ptr(), float_pointer),
            ctypes.cast(output.data_ptr(), float_pointer),
            m, n, k,
        )
        if rc != 0:
            raise RuntimeError(f"portable GEMM failed with status {rc}")
        return output

    gemm.backend = backend
    gemm.library = library
    return gemm


@torch.inference_mode()
def exact_batch_greedy(model, tok, prompts, *, max_new_tokens=64, batch_size=4, progress_check=None,
                       decode_rows=None, prefill_rows=8, atol=1e-3, rtol=1e-4, audit=None,
                       report=None, fold_bridges=False, lvpa=False, portable_gemm=None):
    """Token-exact accelerated batch_greedy. Same arguments, same return value.

    decode_rows: prompts decoded together (rounded down to whole reference groups;
    None = all). audit: None, "all" or k (recompute reference groups every k-th
    global step and fail closed on any mismatch). report: optional dict filled
    with fallbacks, audit deviations, cache bytes and stage timings.
    """
    from vincent.neural_fusion.paired_checkpoint_eval import batch_greedy
    if report is None:
        report = {}
    if portable_gemm is not None and not fold_bridges:
        raise ValueError("portable_gemm requires fold_bridges=True")
    if not 1 <= batch_size <= 8 or not 1 <= max_new_tokens <= 128:
        raise ValueError("Generation bounds")
    if atol < 0 or rtol < 0 or (atol == 0 and rtol == 0):
        raise ValueError("Guard tolerance must be positive")
    model.eval()
    try:
        plan = decode_plan(model)
        if next(model.parameters()).device.type != "cpu":
            raise NotImplementedError("CPU only")
    except NotImplementedError as exc:
        report.update(mode="reference_fallback", reason=str(exc))
        return batch_greedy(model, tok, prompts, max_new_tokens=max_new_tokens, batch_size=batch_size,
                            progress_check=progress_check)
    if lvpa and not _supports_lvpa(model):
        report.update(mode="reference_fallback", lvpa_status="rejected",
                      lvpa_reason="attention value projections do not satisfy the linear latent-pullback contract")
        return batch_greedy(model, tok, prompts, max_new_tokens=max_new_tokens, batch_size=batch_size,
                            progress_check=progress_check)
    operator_compiler = None
    fold_info = {}
    if fold_bridges:
        try:
            from vincent.neural_fusion.bridge_fold import BridgeFolder
            operator_compiler = BridgeFolder(model, install=False, gemm_backend=portable_gemm)
            fold_info = operator_compiler.prepare()
            if not fold_info["folded_branches"]:
                raise NotImplementedError("No compatible frozen bridge operators were found")
        except Exception as exc:
            if operator_compiler is not None:
                operator_compiler.close()
            report.update(mode="reference_fallback", fold_status="rejected",
                          fold_reason=f"{type(exc).__name__}: {exc}")
            return batch_greedy(model, tok, prompts, max_new_tokens=max_new_tokens, batch_size=batch_size,
                                progress_check=progress_check)
    stop = {tok.eos_token_id, tok.special_to_id["<|vincent_end|>"]}
    encoded = [tok.encode(tok.render_chat([{"role": "user", "content": p}], add_generation_prompt=True)) for p in prompts]
    if any(not ids or len(ids) + max_new_tokens > model.max_seq_len for ids in encoded):
        raise ValueError("Evaluation prompt exceeds untruncated context")
    n = len(prompts)
    order = sorted(range(n), key=lambda i: (len(encoded[i]), i))
    groups = [order[s:s + batch_size] for s in range(0, n, batch_size)]
    group_of = {i: g for g, members in enumerate(groups) for i in members}
    per_wave = len(groups) if decode_rows is None else max(1, int(decode_rows) // batch_size)
    runner = _Runner(model, plan, operator_compiler, lvpa=lvpa)
    outputs: List[List[int]] = [[] for _ in range(n)]
    pad = tok.pad_token_id
    stats = dict(mode="incremental", prompts=n, groups=len(groups), waves=0, fallbacks=[], audited_steps=0,
                 audited_rows=0, max_abs_deviation=0.0, max_rel_deviation=0.0, min_margin=None,
                 decode_steps=0, kv_cache_bytes=0, prefill_seconds=0.0, decode_seconds=0.0,
                 prefill_chunk_seconds=[], prefill_chunk_rows=[],
                 decode_step_seconds=[], decode_step_rows=[],
                 decode_forward_seconds=[], decode_forward_rows=[],
                 distribution_positions=0, distribution_kl_sum=0.0, distribution_kl_max=0.0,
                 distribution_tv_sum=0.0, distribution_tv_max=0.0,
                 sum_sq_logit_error=0.0, sum_sq_reference_logits=0.0,
                 reference_seconds=0.0, atol=atol, rtol=rtol, decode_rows=decode_rows,
                 fold_bridges=operator_compiler is not None,
                 lvpa=bool(lvpa), value_cache_mode="latent" if lvpa else "expanded",
                 folded_branches=fold_info.get("folded_branches", 0),
                 folded_bytes=fold_info.get("folded_bytes", 0),
                 fold_compile_seconds=fold_info.get("fold_compile_seconds", 0.0),
                 unique_folded_bytes=fold_info.get("unique_folded_bytes", 0),
                 duplicate_matrix_count=fold_info.get("duplicate_matrix_count", 0),
                 duplicate_matrix_bytes=fold_info.get("duplicate_matrix_bytes", 0),
                 duplicate_branch_groups=fold_info.get("duplicate_branch_groups", 0),
                 duplicate_branch_candidates=fold_info.get("duplicate_branch_candidates", 0))

    def reference_logits(group: int, step: int) -> torch.Tensor:
        """Exactly the reference's logits for one group at one step."""
        t0 = time.perf_counter()
        members = groups[group]
        seqs = [encoded[i] + outputs[i][:step] for i in members]
        width = max(map(len, seqs))
        cur = torch.full((len(members), width), pad, dtype=torch.long)
        for r, row in enumerate(seqs):
            cur[r, :len(row)] = torch.tensor(row, dtype=torch.long)
        positions = torch.tensor([len(r) - 1 for r in seqs])
        logits = model(cur)["logits"][torch.arange(len(members)), positions, :]
        if not torch.isfinite(logits).all():
            raise ValueError("Nonfinite generation")
        stats["reference_seconds"] += time.perf_counter() - t0
        return logits

    audit_every = None if audit is None else (1 if audit == "all" else int(audit))
    for w0 in range(0, len(groups), per_wave):
        wave_groups = groups[w0:w0 + per_wave]
        rows = [i for g in wave_groups for i in g]
        stats["waves"] += 1
        capacity = max(len(encoded[i]) for i in rows) + max_new_tokens
        st = _DecodeState(model, plan, len(rows), capacity, lvpa=lvpa)
        t0 = time.perf_counter()
        first = torch.empty(len(rows), model.vocab_size)
        for c0 in range(0, len(rows), max(1, prefill_rows)):
            if progress_check is not None:
                progress_check()
            chunk = list(range(c0, min(len(rows), c0 + max(1, prefill_rows))))
            seqs = [encoded[rows[r]] for r in chunk]
            width = max(map(len, seqs))
            ids = torch.full((len(chunk), width), pad, dtype=torch.long)
            for j, s in enumerate(seqs):
                ids[j, :len(s)] = torch.tensor(s, dtype=torch.long)
            last = torch.tensor([len(s) - 1 for s in seqs])
            chunk_t0 = time.perf_counter()
            first[chunk] = runner.forward(ids, st, torch.tensor(chunk), None, last, True)
            stats["prefill_chunk_seconds"].append(time.perf_counter() - chunk_t0)
            stats["prefill_chunk_rows"].append(len(chunk))
        stats["prefill_seconds"] += time.perf_counter() - t0
        stats["kv_cache_bytes"] = max(stats["kv_cache_bytes"], st.nbytes())
        active = list(rows)  # global prompt index per state row
        logits = first
        for step in range(max_new_tokens):
            if progress_check is not None:
                progress_check()
            t0 = time.perf_counter()
            amb, margin, tol = _guard(logits, atol, rtol)
            ids = logits.argmax(-1)
            mm = float(margin.min())
            stats["min_margin"] = mm if stats["min_margin"] is None else min(stats["min_margin"], mm)
            ref_cache: Dict[int, torch.Tensor] = {}

            def ref_row(i):
                g = group_of[i]
                if g not in ref_cache:
                    ref_cache[g] = reference_logits(g, step)
                return ref_cache[g][groups[g].index(i)]

            for r in torch.nonzero(amb).flatten().tolist():
                i = active[r]
                ids[r] = int(ref_row(i).argmax(-1))
                stats["fallbacks"].append([i, step])
            if audit_every is not None and step % audit_every == 0:
                stats["audited_steps"] += 1
                for r, i in enumerate(active):
                    ref = ref_row(i)
                    if int(ref.argmax(-1)) != int(ids[r]):
                        raise RuntimeError(f"Exact token audit mismatch at prompt {i} step {step}")
                    if bool(torch.isfinite(logits[r]).all()):
                        ref_f = ref.float()
                        got_f = logits[r].float()
                        diff = got_f - ref_f
                        d = float(diff.abs().max())
                        stats["max_abs_deviation"] = max(stats["max_abs_deviation"], d)
                        stats["max_rel_deviation"] = max(stats["max_rel_deviation"], d / max(float(ref_f.abs().max()), 1e-30))
                        stats["sum_sq_logit_error"] += float(torch.sum(diff * diff))
                        stats["sum_sq_reference_logits"] += float(torch.sum(ref_f * ref_f))
                        ref_logp = F.log_softmax(ref_f, dim=-1)
                        got_logp = F.log_softmax(got_f, dim=-1)
                        ref_prob = ref_logp.exp()
                        kl = float(torch.sum(ref_prob * (ref_logp - got_logp)))
                        tv = float(0.5 * torch.sum(torch.abs(ref_prob - got_logp.exp())))
                        stats["distribution_kl_sum"] += max(0.0, kl)
                        stats["distribution_kl_max"] = max(stats["distribution_kl_max"], max(0.0, kl))
                        stats["distribution_tv_sum"] += tv
                        stats["distribution_tv_max"] = max(stats["distribution_tv_max"], tv)
                        stats["distribution_positions"] += 1
                    stats["audited_rows"] += 1
            keep, nxt = [], []
            for r, i in enumerate(active):
                tok_id = int(ids[r])
                outputs[i].append(tok_id)
                if tok_id not in stop:
                    keep.append(r)
                    nxt.append(tok_id)
            stats["decode_steps"] += 1
            step_rows = len(active)
            if not keep or step == max_new_tokens - 1:
                elapsed = time.perf_counter() - t0
                stats["decode_seconds"] += elapsed
                stats["decode_step_seconds"].append(elapsed)
                stats["decode_step_rows"].append(step_rows)
                break
            if len(keep) != len(active):
                st.compact(torch.tensor(keep))
                active = [active[r] for r in keep]
            pos = torch.tensor([len(encoded[i]) + len(outputs[i]) - 1 for i in active])
            forward_t0 = time.perf_counter()
            logits = runner.forward(torch.tensor(nxt)[:, None], st, None, pos, None, False)
            stats["decode_forward_seconds"].append(time.perf_counter() - forward_t0)
            stats["decode_forward_rows"].append(len(nxt))
            elapsed = time.perf_counter() - t0
            stats["decode_seconds"] += elapsed
            stats["decode_step_seconds"].append(elapsed)
            stats["decode_step_rows"].append(step_rows)
    positions = stats["distribution_positions"]
    stats["distribution_kl_mean"] = stats["distribution_kl_sum"] / positions if positions else None
    stats["distribution_total_variation_mean"] = stats["distribution_tv_sum"] / positions if positions else None
    stats["distribution_total_variation_max"] = stats["distribution_tv_max"]
    stats["relative_l2_logit_deviation"] = (
        (stats["sum_sq_logit_error"] / stats["sum_sq_reference_logits"]) ** 0.5
        if stats["sum_sq_reference_logits"] > 0 else None
    )
    stats["decode_token_latency_seconds"] = [
        elapsed / max(rows, 1) for elapsed, rows in
        zip(stats["decode_forward_seconds"], stats["decode_forward_rows"])
    ]
    stats["prefill_amortized_ttft_seconds"] = [
        elapsed / max(rows, 1) for elapsed, rows in
        zip(stats["prefill_chunk_seconds"], stats["prefill_chunk_rows"])
    ]
    stats["fallback_count"] = len(stats["fallbacks"])
    if operator_compiler is not None:
        stats["branch_cse_hits"] = operator_compiler.branch_cse_hits
        operator_compiler.close()
    report.update(stats)
    return [{"generated_ids": outputs[i], "generated_text": tok.decode(outputs[i], skip_special_tokens=True)}
            for i in range(n)]


class AblationCache:
    """Lossless reuse of one real forward for peer-omission and block-mute probes."""

    def __init__(self, model, x: torch.Tensor) -> None:
        from vincent.neural_fusion.expanded_fusion import PeerBlockBank
        if model.training:
            raise ValueError("Frozen model required")
        if _sig(model) != _CORE["VincentNativeLM"]:
            raise NotImplementedError("VincentNativeLM required")
        self.model, self.x = model, x
        self.where: Dict[str, Tuple[int, int]] = {}
        self.inputs: List[torch.Tensor] = []
        self.post_attn: List[torch.Tensor] = []
        self.normed: List[torch.Tensor] = []
        self.router: List[torch.Tensor] = []
        self.layer_out: List[torch.Tensor] = []
        self.peer_out: Dict[Tuple[int, int], torch.Tensor] = {}
        self.bank_parts: Dict[Tuple[int, int], Tuple[torch.Tensor, List[torch.Tensor]]] = {}
        handles = []
        try:
            for li, layer in enumerate(model.layers):
                if _sig(layer) != _CORE["HeterogeneousPeerMoELayer"]:
                    raise NotImplementedError("Unverified layer")
                handles.append(layer.register_forward_pre_hook(lambda m, a: self.inputs.append(a[0])))
                handles.append(layer.moe_norm.register_forward_hook(self._capture_norm))
                handles.append(layer.router.register_forward_hook(lambda m, a, o: self.router.append(o)))
                handles.append(layer.register_forward_hook(lambda m, a, o: self.layer_out.append(o[0])))
                for pi, peer in enumerate(layer.peers):
                    self.where[peer.repo] = (li, pi)
                    handles.append(peer.register_forward_hook(
                        lambda m, a, o, key=(li, pi): self.peer_out.__setitem__(key, o)))
                    if isinstance(peer, PeerBlockBank):
                        if _sig(peer) != _BANK:
                            raise NotImplementedError("Unverified bank")
                        parts: List[Any] = [None, [None] * len(peer.blocks)]
                        self.bank_parts[(li, pi)] = parts
                        handles.append(peer.base.register_forward_hook(
                            lambda m, a, o, p=parts: p.__setitem__(0, o)))
                        for bi, block in enumerate(peer.blocks):
                            handles.append(block.register_forward_hook(
                                lambda m, a, o, p=parts, b=bi: p[1].__setitem__(b, o)))
            with torch.inference_mode():
                self.baseline = model(x)
        finally:
            for h in handles:
                h.remove()
        if len(self.inputs) != len(model.layers) or len(self.normed) != len(model.layers):
            raise RuntimeError("Incomplete capture")
        with torch.inference_mode():
            self.gates = [_gates_from_logits(layer, logits) for layer, logits in zip(model.layers, self.router)]
            # Self-check: every captured layer output must be reproduced bitwise.
            for li in range(len(model.layers)):
                if not torch.equal(self._mixture(li), self.layer_out[li]):
                    raise RuntimeError("Ablation cache capture is not bitwise reproducible")

    def _capture_norm(self, module, args, output) -> None:
        self.post_attn.append(args[0])
        self.normed.append(output)

    def _peer_value(self, li, pi, mute=None):
        if mute is None:
            return self.peer_out[(li, pi)]
        bank = self.model.layers[li].peers[pi]
        base, outs = self.bank_parts[(li, pi)]
        gains = bank.gains.detach().clone()
        gains[mute] = 0
        y = base
        for gain, o in zip(gains, outs):
            y = y + gain.to(y.dtype) * o
        return y

    def _mixture(self, li, omit=None, mute=None):
        layer = self.model.layers[li]
        gates = self.gates[li]
        mixed = torch.zeros_like(self.normed[li])
        for pi, repo in enumerate(layer.peer_ids):
            w = gates[..., pi: pi + 1]
            if repo == omit:
                continue
            if layer.top_k < layer.num_peers and float(w.max().item()) == 0.0:
                continue
            m = mute[1] if mute is not None and mute[0] == repo else None
            mixed = mixed + w * self._peer_value(li, pi, m)
        return self.post_attn[li] + mixed

    @torch.inference_mode()
    def run(self, *, omit_peer: Optional[str] = None, mute: Optional[Tuple[str, int]] = None) -> Dict[str, torch.Tensor]:
        """Logits/hidden equal to model(x, omit_peer=...) or to a forward with one bank gain zeroed."""
        if omit_peer is None and mute is None:
            return {"logits": self.baseline["logits"], "hidden": self.baseline["hidden"]}
        if omit_peer is not None and mute is not None:
            raise ValueError("One intervention at a time")
        repo = omit_peer if omit_peer is not None else mute[0]
        if repo not in self.where:
            raise ValueError(f"Unknown peer for ablation: {repo}")
        li, pi = self.where[repo]
        if mute is not None and (li, pi) not in self.bank_parts:
            raise ValueError("Mute target is not a PeerBlockBank")
        h = self._mixture(li, omit=omit_peer, mute=mute)
        for layer in self.model.layers[li + 1:]:
            h, _, _ = layer(h)
        h = self.model.final_norm(h)
        return {"logits": self.model.lm_head(h), "hidden": h}


def _gates_from_logits(layer, logits):
    if layer.num_peers == 1:
        return torch.sigmoid(logits)
    probs = F.softmax(logits, dim=-1)
    if layer.top_k < layer.num_peers:
        topk_vals, topk_idx = torch.topk(probs, layer.top_k, dim=-1)
        mask = torch.zeros_like(probs)
        mask.scatter_(-1, topk_idx, topk_vals)
        return mask / mask.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    return probs


class _SkipParameterInit:
    """Skip random parameter initialization that strict state loading overwrites anyway.

    Only nn.Linear/nn.Embedding reset_parameters are suspended; non-persistent
    buffers (RoPE tables, YaRN scaling) are still computed by the constructors.
    Callers must load a strict state dict covering every parameter afterwards.
    """

    def __enter__(self):
        from torch import nn
        self._saved = [(cls, cls.reset_parameters) for cls in (nn.Linear, nn.Embedding)]
        for cls, _ in self._saved:
            cls.reset_parameters = lambda self: None
        return self

    def __exit__(self, *exc):
        for cls, fn in self._saved:
            cls.reset_parameters = fn
        return False


def _checkpoint_members(root, manifest, max_bytes):
    from pathlib import Path
    from vincent.neural_fusion.vincent_native.architecture import CHECKPOINT_SCHEMA
    if manifest["schema"] != CHECKPOINT_SCHEMA or manifest["source_backbone"] is not None:
        raise ValueError("Invalid expanded checkpoint")
    expected = dict(manifest["shard_sha256"])
    expected.update({"config.json": manifest["config_sha256"],
                     "model.safetensors.index.json": manifest["index_sha256"],
                     "tokenizer.json": manifest["tokenizer_file_sha256"]})
    total = 0
    for name in expected:
        p = Path(root) / name
        if Path(name).name != name or p.is_symlink() or not p.is_file():
            raise ValueError("Invalid checkpoint member")
        total += p.stat().st_size
        if total > max_bytes:
            raise ValueError("Checkpoint size cap")
    return expected


def _branch_factory(specs):
    from vincent.neural_fusion.kimi_situ_expansion import branch_factory
    if any(s["kind"] in ("clamped_swiglu_expert", "mamba2_ssm_block", "mla_latent_block") for ss in specs.values() for s in ss):
        from vincent.fusion_research.quant_adapters import unified_branch_factory
        return unified_branch_factory
    return branch_factory


def fast_restore(root, *, max_bytes=1024**3, threads=1, skip_init=True):
    """restore_expanded_checkpoint with bounded parallel hashing and no discarded random init.

    Same identity, symlink, size-cap, SHA-256, inventory, index and strict-load
    checks as the reference, and every file is hashed before anything is
    deserialized. Hashing uses cpu_acceleration.verified_hashes, which keeps
    one worker unless an exact probe shows parallel reads are faster. Shards
    are memory-mapped with safetensors load_file exactly like the reference.
    skip_init suspends nn.Linear/nn.Embedding random initialization that the
    strict state load overwrites anyway. Returns (model, tokenizer, manifest, report).
    """
    import json
    from pathlib import Path
    from safetensors.torch import load_file
    from experiments.v9b_r3.cpu_acceleration import verified_hashes
    from vincent.neural_fusion.expanded_fusion import install_blocks
    from vincent.neural_fusion.vincent_native.architecture import VincentNativeLM
    from vincent.neural_fusion.vincent_native.tokenizer import VincentNeutralTokenizer
    root = Path(root)
    manifest = json.loads((root / "provenance_manifest.json").read_text())
    expected = _checkpoint_members(root, manifest, max_bytes)
    names = list(expected)
    digests, hash_report = verified_hashes([root / n for n in names], max(1, int(threads)))
    if any(d != expected[n] for n, d in zip(names, digests)):
        raise ValueError("Checkpoint checksum mismatch")
    config = json.loads((root / "config.json").read_text())
    specs = config.pop("peer_expansion")
    factory = _branch_factory(specs)
    if skip_init:
        with _SkipParameterInit():
            model = install_blocks(VincentNativeLM(config), specs, factory)
    else:
        model = install_blocks(VincentNativeLM(config), specs, factory)
    if list(model.peer_ids) != manifest["peer_ids"] or len(model.peer_ids) != manifest["peer_count"]:
        raise ValueError("Checkpoint peer inventory mismatch")
    index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    state = {}
    for name in manifest["shard_sha256"]:
        for k, v in load_file(str(root / name), device="cpu").items():
            if k in state or index.get(k) != name:
                raise ValueError("Shard/index mismatch")
            state[k] = v
    if set(state) != set(index) or len(state) != manifest["tensor_count"]:
        raise ValueError("Incomplete checkpoint")
    model.load_state_dict(state, strict=True)
    del state
    tok = VincentNeutralTokenizer.load(root / "tokenizer.json")
    return model, tok, manifest, {"hash_workers": hash_report, "skip_init": bool(skip_init)}


def single_read_restore(root, *, max_bytes=1024**3, skip_init=True):
    """REJECTED variant kept so the benchmark can reproduce the measurement.

    Reads each file once into memory, hashes and deserializes those bytes.
    Exact, but slower than the reference whenever the checkpoint fits in the
    page cache: faulting in fresh pages for a full in-memory copy costs more
    than the reference's second (cached) read plus memory-mapped loading.
    Use fast_restore. Returns (model, tokenizer, manifest).
    """
    import hashlib
    import json
    from pathlib import Path
    from safetensors.torch import load as load_bytes
    from vincent.neural_fusion.expanded_fusion import install_blocks
    from vincent.neural_fusion.vincent_native.architecture import VincentNativeLM
    from vincent.neural_fusion.vincent_native.tokenizer import VincentNeutralTokenizer
    root = Path(root)
    manifest = json.loads((root / "provenance_manifest.json").read_text())
    expected = _checkpoint_members(root, manifest, max_bytes)

    def read_verified(name):
        data = (root / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != expected[name]:
            raise ValueError("Checkpoint checksum mismatch")
        return data

    config = json.loads(read_verified("config.json"))
    index = json.loads(read_verified("model.safetensors.index.json"))["weight_map"]
    tok_raw = read_verified("tokenizer.json")
    specs = config.pop("peer_expansion")
    factory = _branch_factory(specs)
    if skip_init:
        with _SkipParameterInit():
            model = install_blocks(VincentNativeLM(config), specs, factory)
    else:
        model = install_blocks(VincentNativeLM(config), specs, factory)
    if list(model.peer_ids) != manifest["peer_ids"] or len(model.peer_ids) != manifest["peer_count"]:
        raise ValueError("Checkpoint peer inventory mismatch")
    state = {}
    for name in manifest["shard_sha256"]:
        for k, v in load_bytes(read_verified(name)).items():
            if k in state or index.get(k) != name:
                raise ValueError("Shard/index mismatch")
            state[k] = v
    if set(state) != set(index) or len(state) != manifest["tensor_count"]:
        raise ValueError("Incomplete checkpoint")
    model.load_state_dict(state, strict=True)
    del state, tok_raw
    tok = VincentNeutralTokenizer.load(root / "tokenizer.json")
    return model, tok, manifest


_NUMBA_DEQUANT = None


def _numba_dequant():
    """Fused int8 x per-row float32 scale dequantization: one read, one write, same rounding."""
    global _NUMBA_DEQUANT
    if _NUMBA_DEQUANT is None:
        import numba
        import numpy as np

        @numba.njit(parallel=True, fastmath=False, cache=False)
        def kernel(q, s, out):
            for i in numba.prange(q.shape[0]):
                si = s[i]
                for j in range(q.shape[1]):
                    out[i, j] = np.float32(q[i, j]) * si

        def dequant(q, s):
            # Output allocated by PyTorch (64-byte aligned like the reference):
            # MKL GEMM results can depend on operand alignment.
            out = torch.empty(q.shape, dtype=torch.float32)
            kernel(q.numpy(), s.numpy(), out.numpy())
            return out
        _NUMBA_DEQUANT = dequant
    return _NUMBA_DEQUANT


@contextmanager
def fused_dequant(model, *, threads=None):
    """Exact replacement of dequantize_int8_per_channel for 2-D int8 CPU weights.

    float32(q) * scale is a single IEEE multiply in both implementations, so
    results are bitwise identical; the fused kernel avoids the intermediate
    float32 copy. The output is allocated by PyTorch because MKL GEMM results
    were measured to change with NumPy-allocated (differently aligned) operands. Verified on a real weight on entry; disabled (no-op) when
    Numba is unavailable or the probe is not bitwise equal. No extra memory.
    """
    report = {"enabled": False, "reason": None, "wrapped_methods": 0, "compile_seconds": 0.0}
    installed = []
    try:
        try:
            import numba
        except ImportError:
            report["reason"] = "numba unavailable"
            yield report
            return
        try:
            layer = numba.threading_layer()
        except ValueError:  # no parallel region launched yet
            numba.config.THREADING_LAYER = "workqueue"
            layer = None
        if layer not in (None, "workqueue") or numba.config.THREADING_LAYER not in ("workqueue",):
            # A second OpenMP runtime next to PyTorch's was measured to slow and perturb PyTorch.
            report["reason"] = f"numba threading layer {layer or numba.config.THREADING_LAYER} is not workqueue"
            yield report
            return
        kernel = _numba_dequant()
        from vincent.neural_fusion.vincent_native.alignment_and_compression import dequantize_int8_per_channel
        if threads is not None:
            numba.set_num_threads(int(threads))
        probe = None
        for module in model.modules():
            if not getattr(module, "use_int8", False):
                continue
            for name in ("_get_weight", "_get"):
                old = getattr(module, name, None)
                if not callable(old):
                    continue

                def get(wname, dtype, module=module, old=old):
                    q = getattr(module, wname + "_q", None)
                    s = getattr(module, wname + "_scale", None)
                    if (q is None or s is None or q.ndim != 2 or q.dtype != torch.int8 or s.dtype != torch.float32
                            or dtype != torch.float32 or q.device.type != "cpu" or s.shape != (q.shape[0],)
                            or not q.is_contiguous() or (torch.is_grad_enabled() and (q.requires_grad or s.requires_grad))):
                        return old(wname, dtype)  # anything else, including autograd through the scale
                    return kernel(q, s)
                installed.append((module, name, old))
                setattr(module, name, get)
                if probe is None:
                    for buf_name, buf in module.named_buffers(recurse=False):
                        if buf_name.endswith("_q") and buf.ndim == 2:
                            probe = (buf, getattr(module, buf_name[:-2] + "_scale"))
                            break
        if probe is None:
            report["reason"] = "no 2-D int8 weights"
        else:
            t = time.perf_counter()
            got = kernel(probe[0], probe[1])
            report["compile_seconds"] = time.perf_counter() - t
            want = dequantize_int8_per_channel(probe[0], probe[1], dtype=torch.float32)
            if torch.equal(got, want):
                report.update(enabled=True, wrapped_methods=len(installed))
            else:
                report["reason"] = "probe not bitwise equal"
        if not report["enabled"]:
            for module, name, old in reversed(installed):
                setattr(module, name, old)
            installed.clear()
        yield report
    finally:
        for module, name, old in reversed(installed):
            setattr(module, name, old)


def available_memory_bytes():
    """Smallest of cgroup v2 headroom and /proc/meminfo MemAvailable; None when neither is readable."""
    from pathlib import Path
    values = []
    try:
        limit = Path("/sys/fs/cgroup/memory.max").read_text().strip()
        if limit != "max":
            values.append(int(limit) - int(Path("/sys/fs/cgroup/memory.current").read_text()))
    except (OSError, ValueError):
        pass
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                values.append(int(line.split()[1]) * 1024)
    except (OSError, ValueError):
        pass
    return min(values) if values else None


@contextmanager
def weight_cache(model, *, max_bytes=None, reserve_bytes=2 * 1024**3, fraction=0.5, probe=None):
    """Exact cache of dequantized int8 peer weights, bounded by measured free memory.

    The reference dequantizes every int8 weight on every forward. Here each
    weight is dequantized once (same function, or the bitwise-identical fused
    kernel under fused_dequant's safety conditions) and the float32 result is
    reused. A cached entry is reused only while the int8 tensor and its scale
    keep the tensor _version they had when cached, so in-place edits can never
    serve a stale weight. Budget: fraction x (available memory - reserve_bytes),
    capped by max_bytes; weights beyond the budget use the original path. With
    probe, logits are compared bitwise against the uncached model and the cache
    is removed on any difference. Autograd through a scale is never cached.
    """
    avail = available_memory_bytes()
    budget = 0 if avail is None else max(0, int((avail - reserve_bytes) * fraction))
    if max_bytes is not None:
        budget = min(budget, int(max_bytes))
    report = {"enabled": False, "budget_bytes": budget, "available_bytes": avail, "cached_bytes": 0,
              "cached_weights": 0, "misses_over_budget": 0, "exact_probe": None, "kernel": "torch"}
    kernel = None
    try:
        import numba
        try:
            layer = numba.threading_layer()
        except ValueError:  # no parallel region launched yet
            numba.config.THREADING_LAYER = "workqueue"
            layer = None
        if layer in (None, "workqueue") and numba.config.THREADING_LAYER == "workqueue":
            kernel = _numba_dequant()
            report["kernel"] = "numba_fused"
    except ImportError:
        pass
    if kernel is not None and budget > 0:
        from vincent.neural_fusion.vincent_native.alignment_and_compression import dequantize_int8_per_channel
        sample = next(((b, getattr(m, n[:-2] + "_scale")) for m in model.modules() if getattr(m, "use_int8", False)
                       for n, b in m.named_buffers(recurse=False)
                       if n.endswith("_q") and b.ndim == 2 and b.dtype == torch.int8 and b.is_contiguous()
                       and isinstance(getattr(m, n[:-2] + "_scale", None), torch.Tensor)), None)
        if sample is not None and not (sample[1].dtype == torch.float32 and sample[1].shape == (sample[0].shape[0],)
                                       and torch.equal(kernel(*sample), dequantize_int8_per_channel(
                                           sample[0], sample[1], dtype=torch.float32))):
            kernel = None
            report["kernel"] = "torch"
    cache: Dict[Tuple[int, str, Any], Tuple[int, int, torch.Tensor]] = {}
    installed = []
    used = 0

    def undo():
        nonlocal used
        for module, name, old in reversed(installed):
            setattr(module, name, old)
        installed.clear()
        cache.clear()
        used = 0

    def make_get(module, old):
        def get(wname, dtype):
            nonlocal used
            q = getattr(module, wname + "_q", None)
            s = getattr(module, wname + "_scale", None)
            if (q is None or s is None or q.device.type != "cpu"
                    or (torch.is_grad_enabled() and (q.requires_grad or s.requires_grad))):
                return old(wname, dtype)
            key = (id(module), wname, dtype)
            hit = cache.get(key)
            if hit is not None:
                if hit[0] == q._version and hit[1] == s._version:
                    return hit[2]
                used -= hit[2].numel() * hit[2].element_size()
                del cache[key]
            fused = (kernel is not None and q.ndim == 2 and q.dtype == torch.int8 and s.dtype == torch.float32
                     and dtype == torch.float32 and s.shape == (q.shape[0],) and q.is_contiguous())
            value = kernel(q, s) if fused else old(wname, dtype)
            size = value.numel() * value.element_size()
            if used + size <= budget:
                cache[key] = (q._version, s._version, value)
                used += size
            else:
                report["misses_over_budget"] += 1
            report.update(cached_bytes=used, cached_weights=len(cache))
            return value
        return get
    try:
        if budget > 0:
            want = None
            if probe is not None:
                with torch.inference_mode():
                    want = model(probe)["logits"].clone()
            for module in model.modules():
                if not getattr(module, "use_int8", False):
                    continue
                for name in ("_get_weight", "_get"):
                    old = getattr(module, name, None)
                    if callable(old):
                        installed.append((module, name, old))
                        setattr(module, name, make_get(module, old))
            if want is not None and installed:
                with torch.inference_mode():
                    first = model(probe)["logits"]   # fills the cache
                    second = model(probe)["logits"]  # served from the cache
                report["exact_probe"] = bool(torch.equal(first, want) and torch.equal(second, want))
                if not report["exact_probe"]:
                    undo()
                    report.update(cached_bytes=0, cached_weights=0)
            report["enabled"] = bool(installed)
        yield report
    finally:
        undo()
