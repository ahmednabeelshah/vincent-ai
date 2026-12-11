"""Exact memory-saving execution for GPT-OSS-20B adapter training on a 24 GB A10G.

Nothing here changes the model, its weights or the training numerics. Each technique runs
the same operations on the same rows as the reference code; only the amount of memory that
is live at one time changes.

chunked attention   ``chunked_eager`` attention implementation (registered with transformers)
                    is the stock GPT-OSS eager attention, including the sink column, evaluated
                    for blocks of query rows. Rows are independent, so every output row comes
                    from the same matmul, mask add, sink concat, max subtraction, softmax and
                    value matmul as in the eager kernel. During training a custom autograd
                    function saves only q/k/v and recomputes each block in backward, so only
                    one block of scores is live, never the full [B, heads, T, T+1] tensor.
                    Key/value/sink gradients (sums over query rows) accumulate in FP32 across
                    blocks and are rounded once, matching the eager kernel's single matmul.
                    The block height adapts to the batch: rows = score_elems // (B*heads*(S+1)).
chunked loss        token cross-entropy over blocks of positions, each block recomputed in
                    backward. The block sums are added in FP32 and divided by the supervised
                    token count, as ``F.cross_entropy(reduction="mean")`` does; only the order
                    of the FP32 additions differs (|diff| ~ 1e-7 relative).
activation offload  saved activations move to host memory during forward and back for
                    backward (``offload_activations``). Copies are exact. Parameters and
                    buffers (the frozen weights and packed experts) are never copied. Used by
                    the no-recompute reference path of the equivalence receipt, which would not
                    fit on the card otherwise; the training path does not need it.

On CPU every technique is checked against the stock code at the canonical thresholds and,
where the arithmetic is identical, bitwise (tests/test_gptoss_a10g.py). On a GPU,
kernel selection can depend on the block shape, so the A10G equivalence receipt measures each
technique against the stock implementation on the GPU itself (``component_runs``).
"""
from __future__ import annotations

import contextlib
from typing import Any, Callable, Dict, Optional, Tuple

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

CHUNKED_EAGER = "chunked_eager"
ATTENTION_KERNELS = ("eager", CHUNKED_EAGER)
# 2**25 score elements: 255 query rows x 64 heads x 2049 columns at 2048 tokens, 64 MiB in BF16.
DEFAULT_SCORE_ELEMS = 1 << 25
_REGISTERED = False


# ------------------------------------------------------------------ attention
def _repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    # identical to transformers.models.gpt_oss.modeling_gpt_oss.repeat_kv
    b, h, s, d = x.shape
    if n_rep == 1:
        return x
    return x[:, :, None, :, :].expand(b, h, n_rep, s, d).reshape(b, h * n_rep, s, d)


def _attention_block(query, key_states, value_states, mask, sinks, scaling):
    # the stock eager_attention_forward, line for line, on a block of query rows (dropout is 0)
    attn_weights = torch.matmul(query, key_states.transpose(2, 3)) * scaling
    if mask is not None:
        attn_weights = attn_weights + mask
    s = sinks.reshape(1, -1, 1, 1).expand(query.shape[0], -1, query.shape[-2], -1)
    combined = torch.cat([attn_weights, s], dim=-1)
    combined = combined - combined.max(dim=-1, keepdim=True).values
    probs = F.softmax(combined, dim=-1, dtype=combined.dtype)
    scores = probs[..., :-1]
    return torch.matmul(scores.to(value_states.dtype), value_states)


def block_rows(batch: int, heads: int, key_len: int, score_elems: int) -> int:
    if score_elems <= 0:
        raise ValueError("score_elems must be positive")
    return max(1, score_elems // (batch * heads * (key_len + 1)))


class _ChunkedSinkAttention(torch.autograd.Function):
    """Eager sink attention over blocks of query rows; saves only q, k, v (and the mask) for backward.

    Backward recomputes one block at a time. Row-local gradients (scores, query) use the same
    operations as autograd on the eager kernel. Gradients that sum over query rows (key, value,
    sinks) are accumulated across blocks in FP32 and rounded to the input dtype once, as the eager
    kernel's single matmul (FP32 accumulation) does. Summing per-block BF16 partials instead
    would add a BF16 rounding per block (measured 3.8e-3 gradient rel L2 on CPU, above 1e-3)."""

    @staticmethod
    def forward(ctx, query, key_states, value_states, sinks, mask, scaling, rows):
        t = query.shape[2]
        outs = [_attention_block(query[:, :, s:min(t, s + rows)], key_states, value_states,
                                 None if mask is None else mask[:, :, s:min(t, s + rows), :], sinks, scaling)
                for s in range(0, t, rows)]
        ctx.save_for_backward(query, key_states, value_states, sinks, *(() if mask is None else (mask,)))
        ctx.has_mask, ctx.scaling, ctx.rows = mask is not None, scaling, rows
        return torch.cat(outs, dim=2)

    @staticmethod
    def backward(ctx, dout):
        q, k, v, sinks, *rest = ctx.saved_tensors
        mask = rest[0] if ctx.has_mask else None
        need_q, need_k, need_v, need_s = ctx.needs_input_grad[:4]
        t, rows, scaling = q.shape[2], ctx.rows, ctx.scaling
        dq = torch.empty_like(q) if need_q else None
        dk = torch.zeros(k.shape, dtype=torch.float32, device=k.device) if need_k else None
        dv = torch.zeros(v.shape, dtype=torch.float32, device=v.device) if need_v else None
        ds = torch.zeros(sinks.shape, dtype=torch.float32, device=sinks.device) if need_s else None
        kt, vt = k.transpose(2, 3), v.transpose(2, 3)
        for s in range(0, t, rows):
            e = min(t, s + rows)
            qb, do = q[:, :, s:e], dout[:, :, s:e]
            m = None if mask is None else mask[:, :, s:e, :]
            with torch.enable_grad():
                wraw = torch.matmul(qb, kt).detach().requires_grad_(need_q or need_k)
                srow = sinks.detach().reshape(1, -1, 1, 1).expand(qb.shape[0], -1, e - s, -1)
                srow = srow.detach().requires_grad_(need_s)
                w = wraw * scaling
                if m is not None:
                    w = w + m
                comb = torch.cat([w, srow], dim=-1)
                comb = comb - comb.max(dim=-1, keepdim=True).values
                probs = F.softmax(comb, dim=-1, dtype=comb.dtype)
                sc = probs[..., :-1].to(v.dtype)
            if need_v:
                dv += torch.matmul(sc.detach().transpose(2, 3).float(), do.float())
            leaves = [x for x, n in ((wraw, need_q or need_k), (srow, need_s)) if n]
            if not leaves:
                continue
            dsc = torch.matmul(do, vt)
            grads = torch.autograd.grad(sc, leaves, dsc)
            if need_q or need_k:
                dw = grads[0]
                if need_q:
                    dq[:, :, s:e] = torch.matmul(dw, k)
                if need_k:
                    dk += torch.matmul(dw.transpose(2, 3).float(), qb.float())
            if need_s:
                ds += grads[-1].float().sum(dim=(0, 2, 3)).reshape(sinks.shape)
        return (dq, None if dk is None else dk.to(k.dtype), None if dv is None else dv.to(v.dtype),
                None if ds is None else ds.to(sinks.dtype), None, None, None)


def chunked_eager_attention_forward(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
    if dropout:
        raise ValueError("chunked_eager attention supports dropout 0 only (GPT-OSS trains with attention_dropout 0)")
    key_states = _repeat_kv(key, module.num_key_value_groups)
    value_states = _repeat_kv(value, module.num_key_value_groups)
    b, h, t, _ = query.shape
    rows = block_rows(b, h, key_states.shape[-2], getattr(module, "_vincent_score_elems", DEFAULT_SCORE_ELEMS))
    if rows >= t:                                   # one block: the eager kernel itself
        out = _attention_block(query, key_states, value_states, attention_mask, module.sinks, scaling)
        blocks = 1
    elif torch.is_grad_enabled() and any(x.requires_grad for x in (query, key_states, value_states, module.sinks)):
        out = _ChunkedSinkAttention.apply(query, key_states, value_states, module.sinks, attention_mask, scaling, rows)
        blocks = -(-t // rows)
    else:
        outs = [_attention_block(query[:, :, s:min(t, s + rows)], key_states, value_states,
                                 None if attention_mask is None else attention_mask[:, :, s:min(t, s + rows), :],
                                 module.sinks, scaling) for s in range(0, t, rows)]
        out, blocks = torch.cat(outs, dim=2), len(outs)
    module._vincent_last_blocks = blocks
    return out.transpose(1, 2).contiguous(), None


def register() -> str:
    """Register ``chunked_eager`` with transformers (attention function + eager-style 4D masks)."""
    global _REGISTERED
    if not _REGISTERED:
        from transformers import AttentionInterface
        from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS, AttentionMaskInterface, eager_mask
        AttentionInterface.register(CHUNKED_EAGER, chunked_eager_attention_forward)
        AttentionMaskInterface.register(CHUNKED_EAGER, eager_mask)
        if CHUNKED_EAGER not in ALL_MASK_ATTENTION_FUNCTIONS:
            raise RuntimeError("transformers did not accept the chunked_eager mask registration")
        _REGISTERED = True
    return CHUNKED_EAGER


def attention_modules(model):
    from transformers.models.gpt_oss.modeling_gpt_oss import GptOssAttention
    return [m for m in model.modules() if isinstance(m, GptOssAttention)]


def set_attention(model, kernel: str, score_elems: int = DEFAULT_SCORE_ELEMS) -> None:
    if kernel not in ATTENTION_KERNELS:
        raise ValueError(f"attention kernel {kernel!r} not in {ATTENTION_KERNELS}")
    if kernel == CHUNKED_EAGER:
        register()
    if score_elems <= 0:
        raise ValueError("score_elems must be positive")
    model.config._attn_implementation = kernel
    for m in attention_modules(model):
        m._vincent_score_elems = int(score_elems)


# ------------------------------------------------------------------ loss
def _ce_block_sum(h, labels, head):
    return F.cross_entropy(head(h).float(), labels, ignore_index=-100, reduction="sum")


def chunked_token_loss(hidden: torch.Tensor, labels: torch.Tensor, head: Callable, chunk: int) -> torch.Tensor:
    """Mean next-token CE over supervised labels; same value as trainer.token_loss on head(hidden)."""
    if chunk <= 0:
        raise ValueError("chunk must be positive")
    h = hidden[:, :-1].reshape(-1, hidden.shape[-1])
    lb = labels[:, 1:].reshape(-1)
    n = int((lb != -100).sum())
    if n == 0:
        raise ValueError("batch has no supervised tokens")
    recompute = torch.is_grad_enabled() and h.requires_grad
    total = None
    for s in range(0, h.shape[0], chunk):
        e = min(h.shape[0], s + chunk)
        if not bool((lb[s:e] != -100).any()):
            continue                      # a block without supervised tokens adds exactly 0 and no gradient
        part = (checkpoint(_ce_block_sum, h[s:e], lb[s:e], head, use_reentrant=False) if recompute
                else _ce_block_sum(h[s:e], lb[s:e], head))
        total = part if total is None else total + part
    return total / n


def chunked_token_sum(hidden: torch.Tensor, labels: torch.Tensor, head: Callable, chunk: int) -> Tuple[float, int]:
    """(sum of CE, supervised tokens) without gradients, for evaluation."""
    h = hidden[:, :-1].reshape(-1, hidden.shape[-1])
    lb = labels[:, 1:].reshape(-1)
    tot, n = 0.0, int((lb != -100).sum())
    with torch.no_grad():
        for s in range(0, h.shape[0], chunk):
            e = min(h.shape[0], s + chunk)
            if bool((lb[s:e] != -100).any()):
                tot += float(_ce_block_sum(h[s:e], lb[s:e], head))
    return tot, n


def set_loss_chunk(model, chunk: Optional[int]) -> None:
    if chunk is not None and chunk <= 0:
        raise ValueError("loss chunk must be positive or None")
    model._vincent_ce_chunk = chunk


def loss_chunk(model) -> Optional[int]:
    return getattr(model, "_vincent_ce_chunk", None)


# ------------------------------------------------------------------ activation offload
@contextlib.contextmanager
def offload_activations(model, pin_memory: Optional[bool] = None):
    """Saved activations go to host memory in forward and come back in backward (exact copies).
    Tensors that share storage with a parameter or buffer of ``model`` stay where they are."""
    keep = {t.untyped_storage().data_ptr() for t in list(model.parameters()) + list(model.buffers())}
    stats = {"offloaded_bytes": 0, "offloaded_tensors": 0, "kept_tensors": 0}

    def pack(t):
        if t.untyped_storage().data_ptr() in keep or t.numel() == 0:
            stats["kept_tensors"] += 1
            return ("keep", t)
        pin = t.is_cuda if pin_memory is None else pin_memory
        host = torch.empty(t.size(), dtype=t.dtype, layout=t.layout, pin_memory=pin)
        host.copy_(t, non_blocking=False)
        stats["offloaded_bytes"] += t.numel() * t.element_size()
        stats["offloaded_tensors"] += 1
        return ("host", t.device, host)

    def unpack(p):
        if p[0] == "keep":
            return p[1]
        return p[2].to(p[1], non_blocking=False)

    with torch.autograd.graph.saved_tensors_hooks(pack, unpack):
        yield stats


# ------------------------------------------------------------------ configuration from a profile
def placement_settings(prof: Dict[str, Any]) -> Dict[str, Any]:
    pl = prof["placement"]
    return {"attention_kernel": pl.get("attention_kernel", "eager"),
            "attention_score_elems": int(pl.get("attention_score_elems", DEFAULT_SCORE_ELEMS)),
            "loss_chunk_tokens": pl.get("loss_chunk_tokens"),
            "reference_activation_offload": pl.get("reference_activation_offload", "none")}


def apply_profile(model, prof: Dict[str, Any]) -> Dict[str, Any]:
    """Configure attention kernel and loss chunking exactly as the profile states; returns the settings."""
    st = placement_settings(prof)
    set_attention(model, st["attention_kernel"], st["attention_score_elems"])
    set_loss_chunk(model, st["loss_chunk_tokens"])
    return st


# ------------------------------------------------------------------ component evidence (measured on the GPU)
class _Captured(Exception):
    pass


def _detach(v):
    if torch.is_tensor(v):
        return v.detach()
    if isinstance(v, tuple):
        return tuple(_detach(x) for x in v)
    return v


def capture_inputs(module, forward: Callable[[], Any]) -> Dict[str, Any]:
    """Run ``forward`` (no grad) until ``module`` is called; return its detached positional and keyword inputs."""
    store: Dict[str, Any] = {}

    def hook(mod, args, kwargs):
        store["args"] = tuple(_detach(a) for a in args)
        store["kwargs"] = {k: _detach(v) for k, v in kwargs.items()}
        raise _Captured

    h = module.register_forward_pre_hook(hook, with_kwargs=True)
    try:
        with torch.no_grad():
            forward()
    except _Captured:
        pass
    finally:
        h.remove()
    if "args" not in store:
        raise RuntimeError(f"{type(module).__name__} was not called by the forward pass")
    return store


def _probe(shape, device, seed):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(shape, generator=g).to(device)


def _trainable(mod):
    return {n: p for n, p in mod.named_parameters() if p.requires_grad}


def attention_component_run(model, layer_idx: int, kernel: str, inputs: Dict[str, Any], seed: int = 0):
    """Run factory: one attention module on captured real inputs with the given kernel; loss = mean(out * R)."""
    from vincent.gptoss.equivalence import Run  # noqa: F401  (type only)
    attn = model.model.layers[layer_idx].self_attn

    def run(batch):
        prev = model.config._attn_implementation
        model.config._attn_implementation = kernel
        try:
            model.zero_grad(set_to_none=True)
            args, kw = list(inputs["args"]), dict(inputs["kwargs"])
            if "hidden_states" in kw:
                x = kw["hidden_states"].clone().requires_grad_()
                kw["hidden_states"] = x
            else:
                x = args[0].clone().requires_grad_()
                args[0] = x
            out = attn(*args, **kw)[0]
            loss = (out.float() * _probe(out.shape, out.device, seed)).mean()
            loss.backward()
            grads = {n: p.grad.detach().clone() for n, p in _trainable(attn).items() if p.grad is not None}
            grads["__input__"] = x.grad.detach().clone()
            return float(loss.detach()), grads
        finally:
            model.config._attn_implementation = prev
    return run


def loss_component_run(model, hidden: torch.Tensor, labels: torch.Tensor, chunk: Optional[int]):
    """Run factory: next-token CE on captured final hidden states, full (chunk None) or chunked."""
    from vincent.gptoss.trainer import token_loss

    def run(batch):
        h = hidden.clone().requires_grad_()
        loss = (token_loss(model.lm_head(h), labels) if chunk is None
                else chunked_token_loss(h, labels, model.lm_head, chunk))
        loss.backward()
        return float(loss.detach()), {"__input__": h.grad.detach().clone()}
    return run


def stock_experts_from_packed(model, mx) -> torch.nn.Module:
    """The stock transformers expert module holding this layer's experts dequantized (as the RTX loader does)."""
    from transformers.models.gpt_oss.modeling_gpt_oss import GptOssExperts
    dt = mx.gate_up_proj_bias.dtype
    with torch.device("meta"):
        ref = GptOssExperts(model.config)
    ref = ref.to_empty(device=mx.gate_up_blocks.device)
    gu, dn = mx.dense_weights(dt)
    with torch.no_grad():
        ref.gate_up_proj.data, ref.down_proj.data = gu, dn
        ref.gate_up_proj_bias.data = mx.gate_up_proj_bias.detach().clone()
        ref.down_proj_bias.data = mx.down_proj_bias.detach().clone()
    for p in ref.parameters():
        p.requires_grad_(False)
    return ref


def experts_component_run(module, inputs: Dict[str, Any], seed: int = 0):
    """Run factory: an expert module on captured (hidden, router_indices, routing_weights); loss = mean(out * R)."""
    def run(batch):
        args = list(inputs["args"]) + [None] * (3 - len(inputs["args"]))
        kw = dict(inputs["kwargs"])
        x = (kw.pop("hidden_states", None) if args[0] is None else args[0]).clone().requires_grad_()
        idx = kw.pop("router_indices", None) if args[1] is None else args[1]
        w = (kw.pop("routing_weights", None) if args[2] is None else args[2]).clone().requires_grad_()
        out = module(x, idx, w)
        loss = (out.float() * _probe(out.shape, out.device, seed)).mean()
        loss.backward()
        return float(loss.detach()), {"__input__": x.grad.detach().clone(), "__routing_weights__": w.grad.detach().clone()}
    return run


def component_evidence(model, prof: Dict[str, Any], batch: Dict[str, Any], *, reference_storage: str,
                       label: str = "real_samples") -> Dict[str, Dict[str, Any]]:
    """Each exact execution technique the profile uses, measured against the stock implementation on this device
    and model, on real inputs, with the canonical criterion (equivalence.measure). Empty for stock profiles."""
    from vincent.gptoss import equivalence as EQ
    from vincent.gptoss.mxfp4 import MXFP4Experts
    st = placement_settings(prof)
    model.train()
    kw = {k: batch[k] for k in ("input_ids", "attention_mask", "position_ids") if k in batch}
    fwd = lambda: model.model(**kw, use_cache=False)       # no cache object may leak into the captured inputs
    out: Dict[str, Dict[str, Any]] = {}
    types = list(model.config.layer_types)
    if st["attention_kernel"] != "eager":
        for kind in ("sliding_attention", "full_attention"):
            if kind not in types:
                continue
            i = types.index(kind)
            inp = capture_inputs(model.model.layers[i].self_attn, fwd)
            out[f"component_attention_{kind}"] = EQ.measure(
                attention_component_run(model, i, "eager", inp), attention_component_run(model, i, st["attention_kernel"], inp),
                batch, label=f"{label}: layer {i} {kind}: eager vs {st['attention_kernel']}")
    if st["loss_chunk_tokens"] is not None:
        with torch.no_grad():
            hidden = model.model(**kw, use_cache=False).last_hidden_state.detach()
        out["component_loss"] = EQ.measure(
            loss_component_run(model, hidden, batch["labels"], None),
            loss_component_run(model, hidden, batch["labels"], st["loss_chunk_tokens"]),
            batch, label=f"{label}: full vs {st['loss_chunk_tokens']}-token chunked loss")
    mx = model.model.layers[0].mlp.experts
    if prof["precision"]["expert_storage"] == "mxfp4" and reference_storage == "bf16" and isinstance(mx, MXFP4Experts):
        if mx.adapter is not None:
            raise ValueError("expert component check supports frozen experts without expert adapters")
        inp = capture_inputs(mx, fwd)
        ref = stock_experts_from_packed(model, mx)
        try:
            out["component_experts"] = EQ.measure(
                experts_component_run(ref, inp), experts_component_run(mx, inp), batch,
                label=f"{label}: layer 0 stock BF16 experts ({getattr(model.config, '_experts_implementation', 'eager')}) "
                      f"vs packed MXFP4")
        finally:
            del ref
    return out
