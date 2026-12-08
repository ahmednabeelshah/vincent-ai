"""Training-efficiency building blocks for real HF causal LMs (Qwen3), all CPU-tested with tiny random models.

  pack_rows / Packed       first-fit-decreasing sequence packing; every packed document gets its own position_ids
                           (reset to 0) and segment id, and the cross-document target (last token of doc A -> first token
                           of doc B) is masked out of the loss.
  block_causal_mask        additive [B,1,L,L] mask: causal AND same-segment. Needed for eager/SDPA: with position_ids
                           alone, HF eager/SDPA attention still lets doc B attend to doc A (measured on transformers 5.26:
                           max logit diff 0.29-0.33 on a tiny Qwen3 without the mask, 0.0 with it).
                           flash_attention_2 instead derives varlen cu_seqlens from the reset position_ids (no LxL mask).
  packed_forward / packed_sft_loss / packed_per_example_losses
  choose_attn_impl         sdpa by default; flash_attention_2 only when installed AND the GPU is sm80+; eager otherwise.
  precision_policy / apply_precision
                           bf16 autocast on sm80+ (A10G sm86, RTX PRO 6000 sm120), fp32 master LoRA params, no loss
                           scaling for bf16 (fp16 fallback for pre-Ampere needs a GradScaler).
  make_optimizer / optimizer_state_bytes
                           adamw (torch fp32) | adamw_8bit | paged_adamw_8bit | paged_adamw_32bit (bitsandbytes, GPU);
                           an unavailable bitsandbytes optimizer raises unless fallback="adamw" (recorded, never silent).
  token_budget_batches     group examples so padded tokens (batch x longest) or packed tokens stay under a token budget.
  find_max_micro_batch / OOMBackoff
                           OOM-backoff search for the largest micro-batch, and a runtime halving that keeps the global
                           batch constant by doubling gradient accumulation.
  padding_stats            padding waste % of length-sorted / random padded batching vs packing for a list of lengths.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

Row = Tuple[List[int], List[float]]          # (token ids, per-token loss mask)


# ------------------------------------------------------------------ tokenisation
def tokenize_pairs(codec, pairs: Sequence[Tuple[str, str]]) -> List[Row]:
    """(prompt, completion) -> (ids, mask) rows with exactly the HFCodec token layout (prompt masked, completion + EOS
    trained). Rows longer than codec.max_len raise like HFCodec.collate (drop them first with codec.filter_pairs)."""
    from .hf import SequenceTooLong
    rows = []
    for n, (p, c) in enumerate(pairs):
        pi, ci = codec._prompt_ids(p), codec._completion_ids(c)
        if len(pi) + len(ci) > codec.max_len:
            raise SequenceTooLong(f"row {n}: {len(pi) + len(ci)} tokens > max_len {codec.max_len}")
        rows.append((pi + ci, [0.0] * len(pi) + [1.0] * len(ci)))
    return rows


# ------------------------------------------------------------------ packing
@dataclass
class Packed:
    input_ids: torch.Tensor        # [B, L] long
    loss_mask: torch.Tensor        # [B, L] float: 1 where token t is a trained target (predicted from t-1)
    position_ids: torch.Tensor     # [B, L] long, reset to 0 at each document start
    seq_ids: torch.Tensor          # [B, L] long, document index within the row, -1 on padding
    doc_index: List[List[int]]     # doc_index[b] = original row indices packed into row b, in order

    @property
    def n_target_tokens(self) -> float:
        return float(self.loss_mask.sum())

    @property
    def n_real_tokens(self) -> int:
        return int((self.seq_ids >= 0).sum())


def plan_packs(lengths: Sequence[int], max_len: int) -> List[List[int]]:
    """First-fit-decreasing bin packing of example indices into bins of capacity max_len (deterministic)."""
    order = sorted(range(len(lengths)), key=lambda i: (-lengths[i], i))
    bins: List[List[int]] = []
    room: List[int] = []
    for i in order:
        L = lengths[i]
        if L > max_len:
            raise ValueError(f"example {i} has {L} tokens > max_len {max_len}")
        for b, r in enumerate(room):
            if L <= r:
                bins[b].append(i)
                room[b] -= L
                break
        else:
            bins.append([i])
            room.append(max_len - L)
    return bins


def pack_rows(rows: Sequence[Row], max_len: int, pad_id: int, bins: Optional[List[List[int]]] = None,
              pad_to: Optional[int] = None) -> Packed:
    """Pack rows into len(bins) rows of width pad_to (default: longest packed row). A document's first token is never
    a target (nothing of the same document precedes it), so no loss crosses a document boundary."""
    bins = bins if bins is not None else plan_packs([len(r[0]) for r in rows], max_len)
    width = pad_to or max(sum(len(rows[i][0]) for i in b) for b in bins)
    B = len(bins)
    ids = torch.full((B, width), pad_id, dtype=torch.long)
    mask = torch.zeros(B, width)
    pos = torch.zeros(B, width, dtype=torch.long)
    seg = torch.full((B, width), -1, dtype=torch.long)
    for b, members in enumerate(bins):
        o = 0
        for k, i in enumerate(members):
            t, m = rows[i]
            n = len(t)
            ids[b, o:o + n] = torch.tensor(t)
            mask[b, o:o + n] = torch.tensor(m, dtype=torch.float)
            mask[b, o] = 0.0                     # first token of a document has no in-document context
            pos[b, o:o + n] = torch.arange(n)
            seg[b, o:o + n] = k
            o += n
    return Packed(ids, mask, pos, seg, [list(b) for b in bins])


def pad_rows(rows: Sequence[Row], pad_id: int) -> Packed:
    """The unpacked baseline in the same container: one document per row, right padding."""
    return pack_rows(rows, max(len(r[0]) for r in rows), pad_id, bins=[[i] for i in range(len(rows))])


def block_causal_mask(seq_ids: torch.Tensor, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """[B,1,L,L] additive mask: 0 where query i may attend key j (j <= i, same document), dtype-min elsewhere.
    Padding queries attend to themselves only (keeps softmax finite; their outputs are never in the loss)."""
    B, L = seq_ids.shape
    causal = torch.tril(torch.ones(L, L, dtype=torch.bool, device=seq_ids.device))
    same = seq_ids[:, :, None] == seq_ids[:, None, :]
    real = (seq_ids >= 0)[:, :, None] & (seq_ids >= 0)[:, None, :]
    eye = torch.eye(L, dtype=torch.bool, device=seq_ids.device)[None]
    ok = (same & real & causal[None]) | eye
    return torch.zeros(B, 1, L, L, dtype=dtype, device=seq_ids.device).masked_fill(~ok[:, None], torch.finfo(dtype).min)


def _hf(model):
    return getattr(model, "hf", model)


def _attn_impl(hf) -> str:
    return getattr(getattr(hf, "config", None), "_attn_implementation", None) or "eager"


def packed_forward(model, batch: Packed) -> torch.Tensor:
    """Logits for a packed batch. flash_attention_2: position_ids only (varlen). eager/sdpa: explicit block mask."""
    hf = _hf(model)
    dev = next(hf.parameters()).device
    kw: Dict[str, Any] = dict(input_ids=batch.input_ids.to(dev), position_ids=batch.position_ids.to(dev), use_cache=False)
    if _attn_impl(hf) != "flash_attention_2":
        dt = next((p.dtype for p in hf.parameters() if p.is_floating_point()), torch.float32)
        if torch.is_autocast_enabled(dev.type):
            dt = torch.get_autocast_dtype(dev.type)
        kw["attention_mask"] = block_causal_mask(batch.seq_ids.to(dev), dt)
    return hf(**kw).logits


def _token_ce(model, batch: Packed) -> Tuple[torch.Tensor, torch.Tensor]:
    logits = packed_forward(model, batch)[:, :-1]
    tgt = batch.input_ids[:, 1:].to(logits.device)
    m = batch.loss_mask[:, 1:].to(logits.device)
    m = m * (batch.seq_ids[:, 1:] == batch.seq_ids[:, :-1]).to(m)     # belt and braces: never a cross-document target
    ce = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), tgt.reshape(-1), reduction="none").view_as(m)
    return ce, m


def packed_sft_loss(model, batch: Packed) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Token-mean CE over all trained tokens of the batch (same objective as algos.sft_loss on the unpacked rows)."""
    ce, m = _token_ce(model, batch)
    loss = (ce * m).sum() / m.sum().clamp_min(1)
    return loss, {"ce": float(loss.detach()), "target_tokens": float(m.sum())}


def packed_per_example_losses(model, batch: Packed) -> Dict[int, float]:
    """{original row index: that document's token-mean CE}; used to prove packing == no packing per example."""
    ce, m = _token_ce(model, batch)
    seg = batch.seq_ids[:, 1:].to(ce.device)
    out = {}
    for b, members in enumerate(batch.doc_index):
        for k, i in enumerate(members):
            w = m[b] * (seg[b] == k)
            out[i] = float((ce[b] * w).sum() / w.sum().clamp_min(1))
    return out


# ------------------------------------------------------------------ attention / precision
def choose_attn_impl(cuda_capability: Optional[Tuple[int, int]] = None, flash_attn_installed: Optional[bool] = None,
                     prefer_flash: bool = False) -> str:
    """sdpa is the default everywhere (torch picks its flash / mem-efficient kernel; works on sm86 and sm120 with a
    matching torch build). flash_attention_2 only if asked for, installed and sm80+. No CUDA -> sdpa (CPU math kernel)."""
    if flash_attn_installed is None:
        import importlib.util
        flash_attn_installed = importlib.util.find_spec("flash_attn") is not None
    if cuda_capability is None and torch.cuda.is_available():
        cuda_capability = torch.cuda.get_device_capability()
    if prefer_flash and flash_attn_installed and cuda_capability is not None and cuda_capability >= (8, 0):
        return "flash_attention_2"
    return "sdpa"


@dataclass(frozen=True)
class PrecisionPolicy:
    compute_dtype: str          # autocast dtype: bf16 | fp16 | fp32
    master_dtype: str           # trainable (LoRA) parameter + optimizer state dtype
    loss_scaling: bool          # GradScaler needed (fp16 only)
    reason: str


def precision_policy(cuda_capability: Optional[Tuple[int, int]]) -> PrecisionPolicy:
    if cuda_capability is None:
        return PrecisionPolicy("fp32", "fp32", False, "no CUDA: fp32 (CPU bf16 autocast works but is only used in tests)")
    if cuda_capability >= (8, 0):
        return PrecisionPolicy("bf16", "fp32", False, "sm80+ (A10G sm86, RTX PRO 6000 sm120) has bf16 tensor cores; bf16 has "
                                                      "fp32's exponent range so no loss scaling")
    return PrecisionPolicy("fp16", "fp32", True, "pre-Ampere: fp16 autocast needs dynamic loss scaling")


def apply_precision(model, policy: PrecisionPolicy) -> Dict[str, int]:
    """Cast every trainable parameter to the master dtype (fp32). Frozen base weights keep their storage dtype (bf16 /
    NF4). Returns {dtype name: trainable parameter count} for the run manifest."""
    master = {"fp32": torch.float32, "bf16": torch.bfloat16}[policy.master_dtype]
    counts: Dict[str, int] = {}
    for p in model.parameters():
        if p.requires_grad:
            if p.dtype != master:
                p.data = p.data.to(master)
            counts[str(p.dtype)] = counts.get(str(p.dtype), 0) + p.numel()
    return counts


# ------------------------------------------------------------------ optimizers
class OptimizerUnavailable(RuntimeError):
    pass


# bytes of optimizer state per trainable parameter (Adam m and v), excluding the parameter and its gradient
OPT_STATE_BYTES_PER_PARAM = {"adamw": 8.0, "paged_adamw_32bit": 8.0, "adamw_8bit": 2.0, "paged_adamw_8bit": 2.0, "sgd": 0.0}


def make_optimizer(params: Iterable[torch.nn.Parameter], kind: str = "adamw", lr: float = 2e-4,
                   betas: Tuple[float, float] = (0.9, 0.95), weight_decay: float = 0.0,
                   fallback: Optional[str] = None) -> Tuple[torch.optim.Optimizer, Dict[str, Any]]:
    """Returns (optimizer, info). Paged optimizers page their state to host RAM under memory pressure (unified memory),
    which absorbs transient spikes on a 24 GB A10G; they are bitsandbytes + CUDA only."""
    params = list(params)
    info: Dict[str, Any] = {"requested": kind, "used": kind}
    if kind == "adamw":
        return torch.optim.AdamW(params, lr=lr, betas=betas, weight_decay=weight_decay), info
    if kind == "sgd":
        return torch.optim.SGD(params, lr=lr), info
    names = {"adamw_8bit": "AdamW8bit", "paged_adamw_8bit": "PagedAdamW8bit", "paged_adamw_32bit": "PagedAdamW32bit"}
    if kind not in names:
        raise ValueError(f"unknown optimizer {kind!r}")
    why = None
    try:
        import bitsandbytes as bnb  # noqa: F401
        if not torch.cuda.is_available():
            why = "bitsandbytes optimizers need CUDA"
        else:
            return getattr(bnb.optim, names[kind])(params, lr=lr, betas=betas, weight_decay=weight_decay), info
    except ImportError:
        why = "bitsandbytes not installed"
    if fallback is None:
        raise OptimizerUnavailable(f"{kind}: {why}; pass fallback='adamw' to accept fp32 AdamW explicitly")
    opt, _ = make_optimizer(params, fallback, lr, betas, weight_decay)
    return opt, {"requested": kind, "used": fallback, "fallback_reason": why}


def optimizer_state_bytes(opt: torch.optim.Optimizer) -> int:
    """Measured bytes held in optimizer state tensors (call after at least one step)."""
    return sum(v.numel() * v.element_size() for st in opt.state.values() for v in st.values() if torch.is_tensor(v))


# ------------------------------------------------------------------ batching
def token_budget_batches(lengths: Sequence[int], max_tokens: int, padded: bool = True, max_batch: Optional[int] = None,
                         sort: bool = True) -> List[List[int]]:
    """Group example indices so each batch costs <= max_tokens: padded -> batch_size x longest; packed -> sum."""
    order = sorted(range(len(lengths)), key=lambda i: (lengths[i], i)) if sort else list(range(len(lengths)))
    out: List[List[int]] = []
    cur: List[int] = []
    longest = total = 0
    for i in order:
        L = lengths[i]
        if L > max_tokens:
            raise ValueError(f"example {i} ({L} tokens) exceeds the token budget {max_tokens}")
        nl, nt = max(longest, L), total + L
        cost = nl * (len(cur) + 1) if padded else nt
        if cur and (cost > max_tokens or (max_batch and len(cur) >= max_batch)):
            out.append(cur)
            cur, nl, nt = [], L, L
        cur.append(i)
        longest, total = nl, nt
    if cur:
        out.append(cur)
    return out


def padding_stats(lengths: Sequence[int], max_len: int, micro_batch: int, seed: int = 0) -> Dict[str, Any]:
    """Fraction of computed token slots that are padding: random-order padded batches, length-sorted padded batches,
    and FFD packing into max_len rows (packing is still padded at the row tail)."""
    import random
    ls = [min(int(x), max_len) for x in lengths]
    real = sum(ls)

    def padded(order):
        slots = 0
        for s in range(0, len(order), micro_batch):
            chunk = [ls[i] for i in order[s:s + micro_batch]]
            slots += max(chunk) * len(chunk)
        return slots
    rnd = list(range(len(ls)))
    random.Random(seed).shuffle(rnd)
    srt = sorted(range(len(ls)), key=lambda i: ls[i])
    bins = plan_packs(ls, max_len)
    fixed = len(ls) * max_len
    res = {"n": len(ls), "real_tokens": real, "max_len": max_len, "micro_batch": micro_batch,
           "mean_len": round(real / max(1, len(ls)), 1), "max_observed": max(ls) if ls else 0}
    for name, slots in (("pad_to_max_len", fixed), ("padded_random", padded(rnd)), ("padded_sorted", padded(srt)),
                        ("packed_ffd", len(bins) * max_len)):
        res[name] = {"slots": slots, "padding_waste_pct": round(100 * (1 - real / slots), 2)}
    res["packed_rows"] = len(bins)
    return res


# ------------------------------------------------------------------ OOM handling
def is_oom(e: BaseException) -> bool:
    oom_cls = getattr(getattr(torch, "cuda", None), "OutOfMemoryError", None)
    return (oom_cls is not None and isinstance(e, oom_cls)) or (isinstance(e, RuntimeError) and "out of memory" in str(e).lower())


def _free():
    import gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def find_max_micro_batch(try_step: Callable[[int], Any], start: int = 1, limit: int = 256) -> Dict[str, Any]:
    """Largest micro-batch b in [1, limit] for which try_step(b) does not OOM: doubling from `start`, then binary search
    between the last success and the first failure. Non-OOM errors propagate. Returns {"micro_batch", "tried"}."""
    tried: List[Tuple[int, bool]] = []

    def ok(b: int) -> bool:
        try:
            try_step(b)
            tried.append((b, True))
            return True
        except Exception as e:  # noqa: BLE001
            if not is_oom(e):
                raise
            tried.append((b, False))
            _free()
            return False
    b = max(1, min(start, limit))
    while not ok(b):
        if b == 1:
            return {"micro_batch": 0, "tried": tried}
        b //= 2
    lo, hi = b, None
    while hi is None:
        nb = min(lo * 2, limit)
        if nb == lo:
            return {"micro_batch": lo, "tried": tried}
        if ok(nb):
            lo = nb
        else:
            hi = nb
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if ok(mid):
            lo = mid
        else:
            hi = mid
    return {"micro_batch": lo, "tried": tried}


@dataclass
class OOMBackoff:
    """Runtime guard: run(fn) calls fn(micro_batch, accum); on OOM halves micro_batch and doubles accum (global batch
    = micro_batch x accum unchanged) and retries the same step. Gives up below min_micro."""
    micro_batch: int
    accum: int
    min_micro: int = 1
    events: List[Dict[str, int]] = field(default_factory=list)

    @property
    def global_batch(self) -> int:
        return self.micro_batch * self.accum

    def run(self, fn: Callable[[int, int], Any]) -> Any:
        while True:
            try:
                return fn(self.micro_batch, self.accum)
            except Exception as e:  # noqa: BLE001
                if not is_oom(e) or self.micro_batch // 2 < self.min_micro:
                    raise
                _free()
                self.events.append({"from_micro": self.micro_batch, "to_micro": self.micro_batch // 2,
                                    "accum": self.accum * 2})
                self.micro_batch //= 2
                self.accum *= 2


def split_packed(batch: Packed, parts: int) -> List[Packed]:
    """Split a packed batch row-wise into `parts` micro-batches (for gradient accumulation / OOM backoff)."""
    n = batch.input_ids.shape[0]
    step = math.ceil(n / parts)
    return [Packed(batch.input_ids[s:s + step], batch.loss_mask[s:s + step], batch.position_ids[s:s + step],
                   batch.seq_ids[s:s + step], batch.doc_index[s:s + step]) for s in range(0, n, step)]
