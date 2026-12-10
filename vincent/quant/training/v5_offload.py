"""The validated V5 A10G disk-offload code path as an importable runtime (no manual pasting).

Section 1 holds the owner's validated V5 functions CHARACTER-FOR-CHARACTER as they appear in
notebooks/vincent_quant_32b_a10_v5_all_remaining.ipynb (cell 4: estimate_cgroup_headroom, host_memory; cell 12:
write_frozen_fp32, attach_frozen_endpoint_routes, assistant_causal_loss, install_gradient_offload, summarize_gradients).
`verbatim_check()` proves it against the pinned notebook SHA-256 (CPU test + the V6 notebook's spec cell).

Section 2 (`V5OffloadRuntime`) re-expresses V5's `quant_pilot` closures (load, offload, adapter, train_gradient,
update, evaluate) as the methods the V6 quality notebook calls (`v5_load_model`, `v5_make_optimizer`, `v5_train_step`,
`v5_eval_loss`, `v5_generate`, `v5_load_tokenizer`, `v5_optimizer_param_keys`). Every V5 setting is kept: pinned
Qwen3-32B revision, NF4 double-quant with BF16 compute, sdpa, gradient checkpointing, LoRA rank 64 / alpha 128 on all
448 linear projections (536,870,912 FP32 trainable parameters), frozen embed_tokens / lm_head written to local disk as
FP32 in 2 MiB fsynced chunks with SHA-256 readback and mapped privately (torch.from_file shared=False), CPU endpoint
routes, per-parameter CPU gradient offload, CPU FP32 master copies with torch AdamW (betas 0.9/0.999, eps 1e-8,
foreach=False, fused=False), global-norm clip 1.0, micro-batch 1, 0.90 reserved-VRAM stop, reclaim-aware host headroom
checks with a 512 MiB reserve, explicit KV-cache greedy decoding (the head is CPU-resident).

Changes from V5, all explicit: learning rate and weight decay come from the V6 schedule/grid (V5: constant 1e-4,
0.01); LoRA dropout is a V6 knob (V5: 0.0); optional block-diagonal packing passes a 4D attention mask and per-document
position ids (V5 passed input_ids only) so several conversations share one <= 1024-token sequence without attending to
each other (a BOOLEAN mask under sdpa, additive only for eager); a generation that exceeds its time budget is truncated
and counted instead of aborting the run; the loss defaults to loss_impl="chunked" (supervised_head_loss: hidden states
gathered at the supervised positions, frozen head + cross-entropy in 128-row chunks, numerically equal to V5's
assistant_causal_loss, which stays selectable as loss_impl="full") so no full-vocabulary logits are built for prompt
positions (see loss_memory_estimate).

`v5_load_model` (the GPU load) needs CUDA + bitsandbytes and has NOT been executed by this repository. Everything after
the load (`prepare` onward) is exercised on CPU by tests/test_quant_v5_offload.py with a tiny Qwen3, where it matches
plain PEFT training numerically.
"""
from __future__ import annotations

import ast
import gc
import hashlib
import inspect
import json
import math
import os
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch

ROOT = Path(__file__).resolve().parents[3]
V5_NOTEBOOK = ROOT / "notebooks" / "vincent_quant_32b_a10_v5_all_remaining.ipynb"
V5_NOTEBOOK_SHA256 = "35701b813ada23c6941f8beb898b4b01e868987f08ff2b2c945819f70062f6ea"
V5_VERBATIM = {4: ("estimate_cgroup_headroom", "host_memory"),
               12: ("write_frozen_fp32", "attach_frozen_endpoint_routes", "assistant_causal_loss",
                    "install_gradient_offload", "summarize_gradients")}
MiB, GiB = 2 ** 20, 2 ** 30
IGNORE = -100


# ====================================================================================================================
# 1. Validated V5 functions, verbatim (do not edit: verbatim_check() compares them with the pinned V5 notebook)
# ====================================================================================================================
def estimate_cgroup_headroom(limit, current, inactive_file):
    # Count at most half the inactive file cache as potentially reclaimable.
    # Never count anonymous memory, swap, or more cache than current usage.
    raw = max(0, limit-current)
    # Subtract any over-limit usage instead of double-counting it as free.
    cache = max(0, min(current, int(inactive_file or 0)))
    effective = max(0, min(limit, limit-current + cache//2))
    return raw, cache, effective


def host_memory():
    from pathlib import Path
    mem = {}
    with open('/proc/meminfo') as f:
        for line in f:
            name, _, value = line.partition(':')
            if name in ('MemTotal','MemAvailable','SwapTotal','SwapFree'):
                mem[name+'_bytes'] = int(value.split()[0])*1024
    avail = mem['MemAvailable_bytes']
    raw_avail = avail
    cgroups = []
    roots = [Path('/sys/fs/cgroup')]
    try:
        for line in Path('/proc/self/cgroup').read_text().splitlines():
            _, controllers, relative = line.split(':',2)
            if not controllers or 'memory' in controllers.split(','):
                roots.extend([Path('/sys/fs/cgroup')/relative.lstrip('/'), Path('/sys/fs/cgroup/memory')/relative.lstrip('/')])
    except (OSError, ValueError):
        pass
    seen=set()
    for root in roots:
        for directory in (root,*root.parents):
            if not str(directory).startswith('/sys/fs/cgroup'):
                continue
            for lim,used,stat in (('memory.max','memory.current','memory.stat'),('memory.limit_in_bytes','memory.usage_in_bytes','memory.stat')):
                key=str(directory/lim)
                if key in seen:
                    continue
                seen.add(key)
                try:
                    limit=(directory/lim).read_text().strip()
                    if limit=='max':
                        continue
                    limit=int(limit); current=int((directory/used).read_text())
                    if limit>=2**60:
                        continue
                    stats={}
                    try:
                        stats={k:int(v) for k,v in (line.split() for line in (directory/stat).read_text().splitlines())}
                    except (OSError, ValueError):
                        pass
                    inactive=stats.get('total_inactive_file',stats.get('inactive_file',0))
                    raw,cache,effective=estimate_cgroup_headroom(limit,current,inactive)
                    cgroups.append({'path':key,'limit_bytes':limit,'current_bytes':current,
                                    'headroom_bytes':raw,'inactive_file_bytes':cache,
                                    'cache_credit_bytes':cache//2,'estimated_reclaim_aware_headroom_bytes':effective})
                    raw_avail=min(raw_avail,raw)
                    avail=min(avail,effective)
                except (OSError,ValueError):
                    pass
    return {'host':mem,'cgroups':cgroups,'raw_available_bytes':raw_avail,
            'raw_available_gib':raw_avail/2**30,
            'estimated_reclaim_aware_available_bytes':avail,
            'estimated_reclaim_aware_available_gib':avail/2**30,
            'inactive_file_credit_fraction':0.5,
            'note':'Estimate only; kernel reclaim is not guaranteed. No swap credit.'}


def write_frozen_fp32(weight, path, memory_fn, time_fn, chunk_bytes=2*2**20, headroom=512*2**20):
    import os, hashlib, torch
    if weight.ndim != 2 or not weight.is_contiguous():
        raise RuntimeError("expected contiguous 2D endpoint")
    if chunk_bytes<weight.shape[1]*4:
        raise RuntimeError("row exceeds transfer budget")
    rows=max(1,chunk_bytes//(weight.shape[1]*4))
    expected=weight.numel()*4
    digest=hashlib.sha256()
    def check():
        if time_fn()<1:
            raise RuntimeError("disk streaming time budget reached")
        if memory_fn()["estimated_reclaim_aware_available_bytes"]<headroom:
            raise RuntimeError("insufficient estimated reclaim-aware host headroom for bounded transfer (512 MiB reserve)")
    # Cache hints are best-effort; conservative reclaim-aware headroom is checked per chunk.
    with open(path,"xb",buffering=0) as f:
        for start in range(0,weight.shape[0],rows):
            check()
            with torch.no_grad():
                cpu=weight[start:start+rows].detach().to("cpu").to(torch.float32).contiguous()
                buf=memoryview(cpu.numpy()).cast("B")
                offset=f.tell()
                written=f.write(buf)
                if written!=len(buf):
                    raise RuntimeError("short disk write")
                digest.update(buf)
                del buf,cpu
            os.fsync(f.fileno())
            os.posix_fadvise(f.fileno(),offset,written,os.POSIX_FADV_DONTNEED)
        if f.tell()!=expected:
            raise RuntimeError("incorrect FP32 file size")
    readback=hashlib.sha256()
    with open(path,"rb",buffering=0) as f:
        while True:
            check()
            offset=f.tell()
            buf=f.read(chunk_bytes)
            if not buf:
                break
            readback.update(buf)
            os.posix_fadvise(f.fileno(),offset,len(buf),os.POSIX_FADV_DONTNEED)
            del buf
    if readback.digest()!=digest.digest() or os.path.getsize(path)!=expected:
        raise RuntimeError("disk readback integrity failure")
    return {"bytes":expected,"sha256":digest.hexdigest(),"readback_verified":True,"dtype":"float32","chunk_rows":rows}


def attach_frozen_endpoint_routes(embed, head, target_device):
    import types, torch
    from torch.nn import functional as F
    if any(p.requires_grad or p.device.type != "cpu" or p.dtype != torch.float32 for m in (embed,head) for p in m.parameters()):
        raise RuntimeError("endpoints must be frozen FP32 CPU tensors")
    def embedding_forward(m, ids):
        return F.embedding(ids.to("cpu"), m.weight, m.padding_idx, m.max_norm,
                           m.norm_type, m.scale_grad_by_freq, m.sparse).to(target_device)
    def head_forward(m, hidden):
        # .to() is differentiable, so dL/dhidden returns to its original device.
        return F.linear(hidden.to(device="cpu", dtype=m.weight.dtype), m.weight, m.bias)
    if embed.max_norm is not None or head.bias is not None:
        raise RuntimeError("unexpected mutating embedding or biased output head")
    embed.forward = types.MethodType(embedding_forward, embed)
    head.forward = types.MethodType(head_forward, head)


def assistant_causal_loss(logits, labels):
    import torch
    from torch.nn import functional as F
    if logits.device.type != "cpu" or logits.ndim != 3 or tuple(logits.shape[:2]) != tuple(labels.shape):
        raise RuntimeError("unexpected CPU logits shape/placement")
    shifted = labels[:, 1:].to("cpu").contiguous()
    if int((shifted != -100).sum()) == 0:
        raise RuntimeError("no supervised tokens")
    return F.cross_entropy(logits[:, :-1, :].float().reshape(-1, logits.shape[-1]),
                           shifted.reshape(-1), ignore_index=-100, reduction="mean")


def install_gradient_offload(named_params, host_check):
    import torch
    grads, handles = {}, []
    def make_hook(name):
        def hook(param):
            if param.grad is None or name in grads:
                raise RuntimeError("missing gradient or repeated accumulation: " + name)
            host_check()
            grads[name] = param.grad.detach().to("cpu", copy=True)
            param.grad = None
        return hook
    for name, p in named_params:
        handles.append(p.register_post_accumulate_grad_hook(make_hook(name)))
    return grads, handles


def summarize_gradients(named_params, grads):
    import math, torch
    if set(grads) != {name for name,p in named_params}:
        raise RuntimeError("missing or extra adapter gradients")
    norms=[]; nonzero=0; count=0
    for name,p in named_params:
        g=grads[name]
        if g.device.type != "cpu" or g.shape != p.shape or g.dtype != p.dtype or p.grad is not None:
            raise RuntimeError("gradient placement/shape/dtype mismatch: " + name)
        if not bool(torch.isfinite(g).all()):
            raise RuntimeError("nonfinite gradient: " + name)
        norm=float(torch.linalg.vector_norm(g.float()))
        norms.append(norm); nonzero += int(norm>0); count += g.numel()
    norm=math.sqrt(sum(x*x for x in norms))
    if not math.isfinite(norm) or norm<=0:
        raise RuntimeError("zero or nonfinite aggregate adapter gradient")
    return {"gradient_tensors":len(grads),"gradient_parameters":count,"nonzero_gradient_tensors":nonzero,
            "unclipped_global_grad_norm":norm,"all_finite":True,
            "gradient_bytes":sum(g.numel()*g.element_size() for g in grads.values()),"device":"cpu"}


# ====================================================================================================================
# 1b. Proof that section 1 is the pinned V5 code
# ====================================================================================================================
def verbatim_check(path: Path | str = V5_NOTEBOOK) -> Dict[str, Any]:
    """Compare every section-1 function with its source in the V5 notebook (exact text) and the notebook SHA-256."""
    raw = Path(path).read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    nb = json.loads(raw)
    mismatched: List[str] = []
    for cell, names in V5_VERBATIM.items():
        src = "".join(nb["cells"][cell]["source"])
        segs = {n.name: ast.get_source_segment(src, n) for n in ast.parse(src).body if isinstance(n, ast.FunctionDef)}
        for name in names:
            if segs.get(name) != inspect.getsource(globals()[name]).rstrip("\n"):
                mismatched.append(name)
    return {"ok": sha == V5_NOTEBOOK_SHA256 and not mismatched, "notebook": str(path), "sha256": sha,
            "pinned_sha256": V5_NOTEBOOK_SHA256, "functions": [n for v in V5_VERBATIM.values() for n in v],
            "mismatched": mismatched}


# ====================================================================================================================
# 2. Packing helpers (block-diagonal: no attention and no loss across conversation boundaries)
# ====================================================================================================================
Encoded = Tuple[List[int], List[int]]
Packed = Tuple[List[int], List[int], Optional[List[int]]]      # ids, labels, segment id per token (None = one document)


def pack_sequential(encoded: Sequence[Encoded], max_len: int) -> List[Packed]:
    """Greedy packing that PRESERVES ORDER (the curriculum): a conversation joins the current pack if it fits, else
    starts a new one. Each conversation's first label is -100 (its predecessor belongs to another document)."""
    packs: List[Packed] = []
    ids: List[int] = []
    labels: List[int] = []
    seg: List[int] = []
    for i, l in encoded:
        if len(i) != len(l) or not i:
            raise ValueError("ids/labels length mismatch or empty conversation")
        if len(i) > max_len:
            raise ValueError(f"conversation of {len(i)} tokens exceeds the pack length {max_len}")
        if ids and len(ids) + len(i) > max_len:
            packs.append((ids, labels, seg))
            ids, labels, seg = [], [], []
        k = (seg[-1] + 1) if seg else 0
        ids += list(i)
        labels += [IGNORE] + list(l[1:])
        seg += [k] * len(i)
    if ids:
        packs.append((ids, labels, seg))
    return packs


def unpacked(encoded: Sequence[Encoded]) -> List[Packed]:
    return [(list(i), list(l), None) for i, l in encoded]


def stress_sequence(encoded: Sequence[Encoded], length: int) -> Packed:
    """Exactly `length` tokens: whole conversations concatenated (block-diagonal) and the last one cut at `length`.
    Memory-only input (the adapter is reset afterwards); it must still carry supervised tokens."""
    ids: List[int] = []
    labels: List[int] = []
    seg: List[int] = []
    for k, (i, l) in enumerate(encoded):
        ids += list(i)
        labels += [IGNORE] + list(l[1:])
        seg += [k] * len(i)
        if len(ids) >= length:
            break
    if len(ids) < length:
        raise ValueError(f"only {len(ids)} tokens available for a {length}-token stress sequence")
    ids, labels, seg = ids[:length], labels[:length], seg[:length]
    if all(x == IGNORE for x in labels[1:]):
        raise ValueError("stress sequence has no supervised token")
    return ids, labels, seg


def supervised_tokens(labels: Sequence[int]) -> int:
    return sum(1 for x in list(labels)[1:] if x != IGNORE)


def block_inputs(segments: Sequence[int], device, dtype) -> Dict[str, torch.Tensor]:
    """4D mask [1,1,L,L] (causal within a segment) + per-segment position ids, for one packed sequence.

    dtype=torch.bool gives a BOOLEAN mask (True = may attend): the form the runtime passes under attn_implementation
    "sdpa" (transformers hands a ready 4D mask to F.scaled_dot_product_attention unchanged; one bool byte per entry,
    no additive -inf tensor is built here). Any floating dtype gives the additive form (0 / finfo.min) that the "eager"
    attention needs (eager ADDS the mask, so a bool mask would be wrong there)."""
    seg = torch.tensor([list(segments)], dtype=torch.long, device=device)
    L = seg.shape[1]
    causal = torch.tril(torch.ones(L, L, dtype=torch.bool, device=device))
    ok = (seg[:, :, None] == seg[:, None, :]) & causal[None]
    if dtype == torch.bool:
        mask = ok[:, None]
    else:
        mask = torch.zeros(1, 1, L, L, dtype=dtype, device=device).masked_fill(~ok[:, None], torch.finfo(dtype).min)
    pos = torch.zeros(1, L, dtype=torch.long, device=device)
    start = 0
    for t in range(1, L + 1):
        if t == L or segments[t] != segments[start]:
            pos[0, start:t] = torch.arange(t - start, device=device)
            start = t
    return {"attention_mask": mask, "position_ids": pos}


# ====================================================================================================================
# 2b. Memory-efficient supervised-token loss (no full-vocabulary logits for unsupervised positions)
# ====================================================================================================================
# V5's assistant_causal_loss (section 1, kept verbatim and still selectable with loss_impl="full") receives logits for
# EVERY position: [1, L, V] FP32 on the CPU (the head is CPU-resident), then a log-softmax of the same size, and in the
# backward pass two more [L-1, V] gradients plus the slice-backward [L, V] buffer. For Qwen3-32B (V = 151,936) at
# L = 1,024 each such tensor is 622,329,856 bytes (593.5 MiB), most of it for prompt / padding positions whose loss is
# masked out anyway. The chunked path instead gathers the hidden states at the supervised positions only, then applies
# the frozen head and the cross-entropy `chunk` rows at a time; the gradient w.r.t. those hidden states is formed in the
# same pass (softmax - onehot) @ W, so no [*, V] tensor outlives its chunk and none is kept for backward.
LOSS_CHUNK_TOKENS = 128


class _SupervisedHeadCE(torch.autograd.Function):
    """mean_i CE(h_i @ W^T, y_i) over the N supervised rows of `h` [N, H], W [V, H] frozen. Forward computes the loss and
    (if h needs a gradient) dL/dh chunk by chunk; backward only scales the stored [N, H] gradient."""

    @staticmethod
    def forward(ctx, h, weight, targets, chunk):
        n = h.shape[0]
        need = ctx.needs_input_grad[0]
        total = torch.zeros((), dtype=torch.float64, device=h.device)
        grad = torch.empty_like(h) if need else None
        for s in range(0, n, chunk):
            hc, tc = h[s:s + chunk], targets[s:s + chunk]
            logits = torch.nn.functional.linear(hc, weight)                    # [c, V]: the only V-wide tensor
            lse = torch.logsumexp(logits, dim=1)
            total += (lse - logits.gather(1, tc[:, None]).squeeze(1)).sum(dtype=torch.float64)
            if need:
                probs = logits.sub_(lse[:, None]).exp_()                       # softmax, in place
                probs[torch.arange(tc.shape[0], device=h.device), tc] -= 1.0
                grad[s:s + chunk] = probs @ weight                             # [c, H]
                del probs
            del logits, lse
        if need:
            grad.div_(n)
            ctx.save_for_backward(grad)
        return (total / n).to(h.dtype)

    @staticmethod
    def backward(ctx, g):
        (grad,) = ctx.saved_tensors
        return grad * g, None, None, None


def supervised_head_loss(hidden: torch.Tensor, labels: torch.Tensor, weight: torch.Tensor,
                         chunk: int = LOSS_CHUNK_TOKENS) -> torch.Tensor:
    """Assistant-only causal loss from the decoder's last hidden states [1, L, H] (any device / dtype), labels [1, L]
    (-100 = unsupervised) and the frozen output head weight [V, H] (the CPU FP32 mapping). Mathematically equal to
    assistant_causal_loss(hidden @ W^T, labels): position t predicts labels[t + 1]; the mean is over supervised
    targets. Only the supervised rows are moved to the head's device (differentiable .to, as V5's head route)."""
    if hidden.ndim != 3 or hidden.shape[0] != 1 or tuple(hidden.shape[:2]) != tuple(labels.shape):
        raise RuntimeError("unexpected hidden/labels shape")
    if chunk < 1:
        raise ValueError("chunk must be >= 1")
    shifted = labels[0, 1:].to(hidden.device)
    pos = (shifted != IGNORE).nonzero().squeeze(1)
    if pos.numel() == 0:
        raise RuntimeError("no supervised tokens")
    h = hidden[0, :-1].index_select(0, pos).to(device=weight.device, dtype=weight.dtype)
    targets = shifted.index_select(0, pos).to(weight.device)
    return _SupervisedHeadCE.apply(h, weight, targets, int(chunk))


def loss_memory_estimate(seq_len: int = 1024, vocab: int = 151_936, hidden: int = 5_120,
                         supervised: Optional[int] = None, chunk: int = LOSS_CHUNK_TOKENS,
                         dtype_bytes: int = 4) -> Dict[str, Any]:
    """Analytic sizes (bytes) of the loss-side tensors for one training step, head and logits in FP32 on the CPU (the
    V5 route). Defaults: Qwen3-32B (vocab 151,936, hidden 5,120) at the validated 1,024-token length.
    `full` = V5 assistant_causal_loss on full logits; `chunked` = supervised_head_loss. Largest single tensor and the
    simultaneous V-wide working set (tensors alive at the same time), from the operations each path performs:
      full, forward:  logits [L, V] + log_softmax output [L-1, V] (saved for backward; logits are still referenced
                      by the model output until after backward);
      full, backward: + grad wrt log-probs [L-1, V] + grad wrt logits slice [L-1, V] + slice-backward [L, V];
      chunked:        logits/probs chunk [c, V] (softmax in place) + logsumexp's internal exp temp [c, V];
                      + gathered hidden rows and their gradient [N, H] each.
    These are estimates of the dominant tensors, not allocator measurements."""
    L, V, H = int(seq_len), int(vocab), int(hidden)
    N = L - 1 if supervised is None else int(supervised)
    c = min(int(chunk), max(1, N))
    b = int(dtype_bytes)
    full_logits = L * V * b
    full_shift = (L - 1) * V * b
    full_fwd = full_logits + full_shift
    full_bwd = full_logits + full_shift + 2 * full_shift + full_logits
    ch_logits = c * V * b
    ch_peak = 2 * ch_logits + 2 * N * H * b
    return {"seq_len": L, "vocab": V, "hidden": H, "supervised": N, "chunk": c, "dtype_bytes": b,
            "full": {"largest_tensor_bytes": full_logits, "forward_working_set_bytes": full_fwd,
                     "backward_working_set_bytes": full_bwd, "largest_tensor_mib": full_logits / MiB,
                     "backward_working_set_gib": full_bwd / GiB},
            "chunked": {"largest_tensor_bytes": ch_logits, "working_set_bytes": ch_peak,
                        "largest_tensor_mib": ch_logits / MiB, "working_set_mib": ch_peak / MiB,
                        "saved_for_backward_bytes": N * H * b},
            "reduction_factor_working_set": full_bwd / ch_peak,
            "note": "analytic estimate of the dominant loss-side tensors (CPU, FP32); not a measurement"}


# ====================================================================================================================
# 3. Runtime: V5 quant_pilot closures as the V6 interface
# ====================================================================================================================
class V5OffloadRuntime:
    """One model per runtime. `record` (e.g. the notebook's STATE["stages"]) receives the same diagnostics V5 wrote."""

    def __init__(self, locked: Dict[str, Any], *, vram_stop_fraction: float = 0.90,
                 minutes_left: Optional[Callable[[], float]] = None, step_timeout_s: float = 180.0,
                 grad_clip: float = 1.0, device: str = "cuda:0", seed: int = 8401,
                 record: Optional[Dict[str, Any]] = None, max_seq: Optional[int] = None,
                 max_gen_seq: Optional[int] = None, loss_impl: str = "chunked",
                 loss_chunk_tokens: int = LOSS_CHUNK_TOKENS):
        from vincent.quant.training.a10g_offload_spec import sha256_json
        if not 0.5 <= vram_stop_fraction <= locked["memory_guards"]["vram_stop_fraction"]:
            raise ValueError("vram_stop_fraction must be in [0.5, locked 0.90] (a stricter stop is allowed)")
        self.locked, self._locked_sha = locked, sha256_json(locked)
        self.vram_stop_fraction = vram_stop_fraction
        self.minutes_left = minutes_left or (lambda: float("inf"))
        self.step_timeout_s, self.grad_clip, self.seed = float(step_timeout_s), float(grad_clip), int(seed)
        self.device = torch.device(device)
        self.record = record if record is not None else {}
        self.reserve = int(locked["memory_guards"]["host_reserve_bytes"])
        self.max_seq = int(max_seq or locked["sequence_limit_validated"])          # training / loss sequences
        # no-grad forwards (evaluation loss, prompt + generated tokens): no backward activations, logits_to_keep / CPU
        # logits only, so they may be longer than the stress-tested training length
        self.max_gen_seq = int(max_gen_seq or self.max_seq)
        self.model = self.tok = self.embed = self.head = self.backing_dir = self.opt = None
        self.named_params: List[Tuple[str, torch.nn.Parameter]] = []
        self.cpu_params: Dict[str, torch.nn.Parameter] = {}
        self.grad_bytes = 0
        self.expected_lora: Optional[int] = None
        self.compute_dtype = torch.bfloat16
        self.total = torch.cuda.get_device_properties(self.device).total_memory if self.cuda else None
        self.last_step: Optional[Dict[str, Any]] = None
        self.generation_truncated = 0
        # "chunked": supervised_head_loss (hidden states gathered at supervised positions, head + CE in chunks);
        # "full": V5's assistant_causal_loss on full-vocabulary logits for every position (the V5 behaviour)
        if loss_impl not in ("chunked", "full") or int(loss_chunk_tokens) < 1:
            raise ValueError("loss_impl must be chunked|full and loss_chunk_tokens >= 1")
        self.loss_impl, self.loss_chunk_tokens = loss_impl, int(loss_chunk_tokens)

    # ------------------------------------------------------------------ guards (V5 snapshot / guard / host_check)
    @property
    def cuda(self) -> bool:
        return self.device.type == "cuda"

    def snapshot(self) -> Dict[str, Any]:
        if not self.cuda:
            return {"device": str(self.device)}
        torch.cuda.synchronize()
        free, _ = torch.cuda.mem_get_info(self.device)
        return {"allocated_gib": torch.cuda.memory_allocated() / GiB, "reserved_gib": torch.cuda.memory_reserved() / GiB,
                "peak_reserved_gib": torch.cuda.max_memory_reserved() / GiB, "free_gib": free / GiB}

    def limit_gib(self) -> Optional[float]:
        return self.vram_stop_fraction * self.total / GiB if self.cuda else None

    def guard(self) -> None:
        if self.minutes_left() < 1:
            raise RuntimeError("cooperative time budget reached")
        if self.cuda and torch.cuda.max_memory_reserved() > self.vram_stop_fraction * self.total:
            raise RuntimeError("reserved VRAM exceeds stop fraction")

    def host_check(self, required: Optional[int] = None) -> None:
        required = self.reserve if required is None else required
        if self.minutes_left() < 1:
            raise RuntimeError("cooperative time budget reached")
        if host_memory()["estimated_reclaim_aware_available_bytes"] < required:
            raise RuntimeError("insufficient estimated reclaim-aware host headroom")

    def _same_locked(self, locked: Optional[Dict[str, Any]]) -> None:
        from vincent.quant.training.a10g_offload_spec import sha256_json
        if locked is not None and sha256_json(locked) != self._locked_sha:
            raise RuntimeError("locked spec differs from the one this runtime was built with")

    def _same_model(self, model) -> None:
        if model is not self.model:
            raise RuntimeError("model was not prepared by this runtime")

    # ------------------------------------------------------------------ load (V5 quant_pilot lines 157-219; GPU only)
    def v5_load_tokenizer(self, locked: Optional[Dict[str, Any]] = None):
        self._same_locked(locked)
        if self.tok is None:
            from transformers import AutoTokenizer
            self.tok = AutoTokenizer.from_pretrained(self.locked["base_model"], revision=self.locked["revision"],
                                                     trust_remote_code=False)
        return self.tok

    def v5_load_model(self, locked: Optional[Dict[str, Any]], lora_dropout: float):
        """Pinned Qwen3-32B NF4/BF16 load exactly as V5, then prepare() (disk endpoints, adapter, routes)."""
        self._same_locked(locked)
        if not self.cuda:
            raise RuntimeError("the pinned 32B NF4 load is GPU-only")
        from accelerate import init_empty_weights
        from transformers import AutoConfig, AutoModelForCausalLM, BitsAndBytesConfig
        L = self.locked
        torch.manual_seed(self.seed)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        config = AutoConfig.from_pretrained(L["base_model"], revision=L["revision"], trust_remote_code=False)
        with init_empty_weights():
            meta = AutoModelForCausalLM.from_config(config, trust_remote_code=False)
        expected = {name: tuple(p.shape) for name, p in meta.named_parameters()}
        expected_n = sum(math.prod(shape) for shape in expected.values())
        del meta
        if expected_n != L["logical_parameters"]:
            raise RuntimeError(f"unexpected logical parameter count: {expected_n}")
        self.record["architecture"] = {"logical_parameters": expected_n, "named_parameters": len(expected)}
        self.guard()
        tok = self.v5_load_tokenizer()
        q4 = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                                bnb_4bit_compute_dtype=torch.bfloat16)
        model = AutoModelForCausalLM.from_pretrained(L["base_model"], revision=L["revision"], quantization_config=q4,
                                                     attn_implementation="sdpa", dtype=torch.bfloat16,
                                                     device_map={"": 0}, trust_remote_code=False,
                                                     low_cpu_mem_usage=True)
        actual: Dict[str, tuple] = {}
        quantized = 0
        weight = qs = None
        for name, weight in model.named_parameters():
            if weight.device.type != "cuda":
                raise RuntimeError(f"unexpected non-GPU parameter: {name}")
            qs = getattr(weight, "quant_state", None)
            if qs is not None:
                actual[name] = tuple(qs.shape)
                quantized += math.prod(qs.shape)
            else:
                actual[name] = tuple(weight.shape)
        del weight, qs      # no strong reference to the last original parameter (lm_head)
        if actual != expected or not quantized:
            raise RuntimeError("loaded logical shapes differ from pinned architecture or NF4 absent")
        loading = self.snapshot()
        gc.collect()
        torch.cuda.empty_cache()
        steady = self.snapshot()
        limit = self.limit_gib()
        used = self.total / GiB - steady["free_gib"]
        self.record["load"] = {"logical_parameters": expected_n, "quantized_logical_parameters": quantized,
                               "all_parameters_on_cuda": True, "before_cache_release": loading,
                               "after_cache_release": steady, "limit_gib": limit,
                               "transient_peak_exceeded_limit": loading["peak_reserved_gib"] > limit,
                               "steady_device_used_gib": used, "host_after_load": host_memory()}
        if steady["reserved_gib"] > limit or used > limit:
            raise RuntimeError("steady-state VRAM exceeds stop fraction after cache release")
        torch.cuda.reset_peak_memory_stats()
        self.guard()
        return self.prepare(model, tok, lora_dropout, expected=expected)

    # ------------------------------------------------------------------ V5 lines 239-340: endpoints, adapter, routes
    def prepare(self, model, tok, lora_dropout: float, *, expected: Dict[str, tuple], rank: Optional[int] = None,
                alpha: Optional[int] = None, endpoint_dtype=torch.bfloat16, endpoint_parameters: Optional[int] = None,
                compute_dtype=torch.bfloat16, scratch: Optional[str] = None):
        import shutil
        import tempfile
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        L = self.locked
        rank = L["lora"]["rank"] if rank is None else rank
        alpha = L["lora"]["alpha"] if alpha is None else alpha
        endpoint_parameters = L["offload"]["frozen_endpoint_parameters"] if endpoint_parameters is None else endpoint_parameters
        chunk = int(L["offload"]["endpoint_write_chunk_bytes"])
        self.compute_dtype = compute_dtype
        embed, head = model.get_input_embeddings(), model.get_output_embeddings()
        if embed is None or head is None or embed is head or embed.weight is head.weight:
            raise RuntimeError("unexpected tied or absent embedding/head")
        if any(list(m.named_parameters(recurse=False))[0][0] != "weight" or len(list(m.parameters())) != 1
               for m in (embed, head)):
            raise RuntimeError("unexpected endpoint parameter layout")
        if any(getattr(m.weight, "quant_state", None) is not None or m.weight.device.type != self.device.type
               or m.weight.dtype != endpoint_dtype for m in (embed, head)):
            raise RuntimeError("expected frozen unquantized endpoints on the compute device")
        offload_n = sum(m.weight.numel() for m in (embed, head))
        if offload_n != endpoint_parameters:
            raise RuntimeError(f"unexpected endpoint count: {offload_n}")
        if not hasattr(os, "posix_fadvise") or not hasattr(os, "POSIX_FADV_DONTNEED"):
            raise RuntimeError("bounded disk-cache advisory unavailable")
        if scratch is None:     # local scratch beside the HF cache (not a Unity Catalog volume)
            from huggingface_hub.constants import HF_HUB_CACHE
            scratch = os.path.abspath(HF_HUB_CACHE)
            while not os.path.isdir(scratch):
                scratch = os.path.dirname(scratch)
        if shutil.disk_usage(scratch).free < offload_n * 4 + 2 * GiB:
            raise RuntimeError("insufficient local disk space for FP32 endpoints")
        self.record["offload_plan"] = {"frozen_parameters": offload_n, "projected_fp32_weight_gib": offload_n * 4 / GiB,
                                       "host_before": host_memory(), "max_chunk_bytes": chunk,
                                       "host_reserve_bytes": self.reserve, "disk_backing": True}
        # Kept alive until close(): the private mappings read from these files.
        self.backing_dir = tempfile.TemporaryDirectory(prefix="vincent_fp32_", dir=scratch)
        records = []
        if host_memory()["estimated_reclaim_aware_available_bytes"] < self.reserve:
            raise RuntimeError("insufficient estimated reclaim-aware host headroom before transfer")
        for name, m in (("embedding", embed), ("output", head)):
            m.requires_grad_(False)
            old = m.weight
            path = os.path.join(self.backing_dir.name, name + ".f32")
            record = write_frozen_fp32(old, path, host_memory, self.minutes_left, chunk_bytes=chunk,
                                       headroom=self.reserve)
            mapped = torch.from_file(path, shared=False, size=old.numel(), dtype=torch.float32).view(old.shape)
            m.weight = torch.nn.Parameter(mapped, requires_grad=False)
            if m.weight.device.type != "cpu" or m.weight.dtype != torch.float32 or tuple(m.weight.shape) != tuple(old.shape):
                raise RuntimeError("mapped endpoint mismatch")
            records.append(dict(record, name=name))
            self.record["offload_progress"] = list(records)
            del old, mapped
            gc.collect()
            if self.cuda:
                torch.cuda.empty_cache()
        self.record["offloaded"] = {"memory": self.snapshot(), "frozen_parameters": offload_n, "files": records,
                                    "host_after": host_memory()}
        self.guard()
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
        if any(p.device.type != "cpu" or p.dtype != torch.float32 or p.requires_grad for m in (embed, head)
               for p in m.parameters()):
            raise RuntimeError("frozen offload precision or placement mismatch")
        self.record["prepared"] = {"memory": self.snapshot(), "embedding_head_dtype": "float32",
                                   "embedding_head_device": "cpu"}
        self.guard()
        torch.manual_seed(self.seed)          # LoRA A initialisation
        model = get_peft_model(model, LoraConfig(r=rank, lora_alpha=alpha, lora_dropout=lora_dropout,
                                                 target_modules="all-linear", task_type="CAUSAL_LM"))
        model.config.use_cache = False
        params = [p for p in model.parameters() if p.requires_grad]
        if not params or any(p.device.type != self.device.type for p in params):
            raise RuntimeError("unexpected adapter placement")
        if any(p.requires_grad for m in (embed, head) for p in m.parameters()):
            raise RuntimeError("offloaded frozen weights unexpectedly trainable")
        expected_lora = 0
        target_count = 0
        suffixes = tuple("." + k + ".weight" for k in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj",
                                                       "down_proj"))
        for name, shape in expected.items():
            if len(shape) == 2 and name.endswith(suffixes):
                expected_lora += rank * sum(shape)
                target_count += 1
        if sum(p.numel() for p in params) != expected_lora:
            raise RuntimeError("unexpected LoRA parameter count")
        self.record["adapter"] = {"trainable_parameters": sum(p.numel() for p in params), "rank": rank,
                                  "alpha": alpha, "lora_dropout": lora_dropout, "target_count": target_count,
                                  "expected_trainable_parameters": expected_lora, "memory": self.snapshot()}
        self.guard()
        named_params = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
        if sum(p.numel() for _, p in named_params) != expected_lora or any(p.dtype != torch.float32 for _, p in named_params):
            raise RuntimeError("unexpected adapter count or dtype")
        grad_bytes = sum(p.numel() * p.element_size() for _, p in named_params)
        self.host_check(grad_bytes + 2 * GiB)
        attach_frozen_endpoint_routes(embed, head, self.device)
        model.train()
        if not model.is_gradient_checkpointing:
            raise RuntimeError("gradient checkpointing not enabled")
        test_input = torch.tensor([[tok.eos_token_id]], device=self.device)
        check_embed = embed(test_input)
        if not check_embed.requires_grad:
            # peft/transformers combinations that default to use_reentrant=False skip enable_input_require_grads();
            # attach it explicitly so both checkpointing and LayerMemoryProfiler see gradients at layer 0.
            base = model.get_base_model() if hasattr(model, "get_base_model") else model
            if hasattr(base, "enable_input_require_grads"):
                base.enable_input_require_grads()
            check_embed = embed(test_input)
        if not check_embed.requires_grad:
            def _require_grad(_mod, _inp, out):
                if torch.is_grad_enabled() and torch.is_tensor(out) and out.is_floating_point() and not out.requires_grad:
                    out.requires_grad_(True)
                return out
            embed.register_forward_hook(_require_grad)
            check_embed = embed(test_input)
        if not check_embed.requires_grad or check_embed.device.type != self.device.type:
            raise RuntimeError("embedding input gradient hook missing")
        del check_embed, test_input
        self.model, self.tok, self.embed, self.head = model, tok, embed, head
        self.named_params, self.grad_bytes, self.expected_lora = named_params, grad_bytes, expected_lora
        return model, tok

    # ------------------------------------------------------------------ optimizer (V5 lines 413-422)
    def release_optimizer(self) -> None:
        self.opt = None
        self.cpu_params = {}
        gc.collect()

    def v5_make_optimizer(self, model, lr: float, weight_decay: float):
        """CPU FP32 master copies of every adapter tensor + torch AdamW over them (V5 hyperparameters except lr/wd)."""
        self._same_model(model)
        self.release_optimizer()
        self.host_check(4 * self.grad_bytes + 2 * GiB)       # master + 2 moments + next gradients + workspace
        cpu_params: Dict[str, torch.nn.Parameter] = {}
        for name, p in self.named_params:
            self.host_check(p.numel() * p.element_size() + 512 * MiB)
            cpu_params[name] = torch.nn.Parameter(p.detach().to("cpu", copy=True), requires_grad=True)
        opt = torch.optim.AdamW(list(cpu_params.values()), lr=lr, betas=(0.9, 0.999), eps=1e-8,
                                weight_decay=weight_decay, foreach=False, fused=False)
        self.cpu_params, self.opt = cpu_params, opt
        self.record["optimizer_plan"] = {"algorithm": "AdamW", "device": "cpu", "lr": lr, "betas": [0.9, 0.999],
                                         "eps": 1e-8, "weight_decay": weight_decay, "clip_global_norm": self.grad_clip,
                                         "master_dtype": "float32", "master_bytes": self.grad_bytes, "micro_batch": 1,
                                         "accumulation": 1}
        return opt

    def v5_optimizer_param_keys(self, model, optimizer) -> List[str]:
        """PEFT key of each optimizer parameter (the optimizer holds CPU masters, not the model's parameters)."""
        from vincent.quant.training.adapter_store import peft_key
        self._same_model(model)
        if optimizer is not self.opt:
            raise RuntimeError("optimizer was not created by v5_make_optimizer")
        plist = [p for g in optimizer.param_groups for p in g["params"]]
        if [id(p) for p in plist] != [id(self.cpu_params[n]) for n, _ in self.named_params]:
            raise RuntimeError("optimizer parameter order differs from the adapter order")
        return [peft_key(n) for n, _ in self.named_params]

    def sync_masters(self, model, optimizer, reset_state: bool = True) -> None:
        """After loading adapter weights into the model (restore / resume), copy them into the CPU masters."""
        self._same_model(model)
        if optimizer is not self.opt:
            raise RuntimeError("optimizer was not created by v5_make_optimizer")
        with torch.no_grad():
            for name, p in self.named_params:
                self.cpu_params[name].copy_(p.detach().to("cpu"))
        if reset_state:
            optimizer.state.clear()

    # ------------------------------------------------------------------ inputs
    def mask_dtype(self) -> torch.dtype:
        """Boolean block mask under sdpa (no additive -inf tensor); additive in the compute dtype for eager."""
        impl = getattr(getattr(self.model, "config", None), "_attn_implementation", None)
        return torch.bool if impl == "sdpa" else self.compute_dtype

    def _loss(self, model, x: torch.Tensor, y: torch.Tensor, kw: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Assistant-only causal loss of one sequence through the configured implementation."""
        if self.loss_impl == "full":
            result = model(input_ids=x, use_cache=False, return_dict=True, **kw)
            try:
                return assistant_causal_loss(result.logits, y)
            finally:
                del result
        base = model.get_base_model() if hasattr(model, "get_base_model") else model
        out = base.get_decoder()(input_ids=x, use_cache=False, return_dict=True, **kw)
        hidden = out.last_hidden_state
        del out
        return supervised_head_loss(hidden, y, self.head.weight, self.loss_chunk_tokens)

    def _inputs(self, input_ids: Sequence[int], labels: Optional[Sequence[int]],
                segments: Optional[Sequence[int]], limit: Optional[int] = None
                ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Dict[str, torch.Tensor]]:
        ids = [int(t) for t in input_ids]
        if not ids:
            raise RuntimeError("empty input")
        if len(ids) > (self.max_seq if limit is None else limit):
            raise RuntimeError("sequence exceeds unchanged recipe limit")
        x = torch.tensor([ids], dtype=torch.long, device=self.device)
        y = None
        if labels is not None:
            if len(labels) != len(ids):
                raise RuntimeError("labels/input length mismatch")
            y = torch.tensor([[int(t) for t in labels]], dtype=torch.long, device=self.device)
        kw: Dict[str, torch.Tensor] = {}
        if segments is not None:
            if len(segments) != len(ids):
                raise RuntimeError("segments/input length mismatch")
            if len(set(segments)) > 1:
                kw = block_inputs(segments, self.device, self.mask_dtype())
        return x, y, kw

    # ------------------------------------------------------------------ train step (V5 train_gradient + update)
    def v5_train_step(self, model, optimizer, input_ids, labels, segments: Optional[Sequence[int]] = None) -> float:
        self._same_model(model)
        if optimizer is not self.opt:
            raise RuntimeError("optimizer was not created by v5_make_optimizer")
        named = self.named_params
        self.host_check(self.grad_bytes + 2 * GiB)
        self.guard()
        model.train()
        x, y, kw = self._inputs(input_ids, labels, segments)
        grads, handles = install_gradient_offload(named, self.host_check)
        start = time.perf_counter()
        try:
            loss = self._loss(model, x, y, kw)
            if not bool(torch.isfinite(loss)) or not loss.requires_grad:
                raise RuntimeError("nonfinite loss or missing autograd path")
            value = float(loss.detach())
            forward_s = time.perf_counter() - start
            self.guard()
            self.host_check()
            t = time.perf_counter()
            loss.backward()
            del loss
            summary = summarize_gradients(named, grads)
            backward_s = time.perf_counter() - t
            self.guard()
            self.host_check()
            if time.perf_counter() - start > self.step_timeout_s:
                raise RuntimeError("cooperative forward/backward timeout")
        except BaseException:
            grads.clear()
            raise
        finally:
            for hook in handles:
                hook.remove()
        upd = self._update(optimizer, grads)
        self.last_step = {"loss": value, "loss_impl": self.loss_impl, "input_tokens": x.numel(),
                          "supervised_tokens": supervised_tokens(labels),
                          "documents": len(set(segments)) if segments is not None else 1,
                          "forward_seconds": forward_s, "backward_seconds": backward_s,
                          "unclipped_global_grad_norm": summary["unclipped_global_grad_norm"],
                          "nonzero_gradient_tensors": summary["nonzero_gradient_tensors"], **upd,
                          "step_seconds": time.perf_counter() - start, "memory": self.snapshot(),
                          "host_available_gib": host_memory()["estimated_reclaim_aware_available_gib"]}
        if self.last_step["step_seconds"] > self.step_timeout_s:
            raise RuntimeError("cooperative step timeout")
        return value

    def _update(self, optimizer, grads: Dict[str, torch.Tensor]) -> Dict[str, Any]:
        started = time.perf_counter()
        self.host_check(512 * MiB)
        self.guard()
        cpu_params = self.cpu_params
        if set(grads) != set(cpu_params):
            raise RuntimeError("incomplete gradient set")
        for name, p in cpu_params.items():
            p.grad = grads[name]
        norm = float(torch.nn.utils.clip_grad_norm_(list(cpu_params.values()), self.grad_clip, foreach=False,
                                                    error_if_nonfinite=True))
        optimizer.step()
        changed = 0
        with torch.no_grad():
            for name, p in self.named_params:
                w = cpu_params[name]
                if not bool(torch.isfinite(w).all()):
                    raise RuntimeError("nonfinite updated adapter: " + name)
                if not torch.equal(w, p.detach().to("cpu")):
                    changed += 1
                p.copy_(w, non_blocking=False)
                self.host_check()
                self.guard()
        optimizer.zero_grad(set_to_none=True)
        grads.clear()
        if changed == 0:
            raise RuntimeError("optimizer made no parameter changes")
        if len(optimizer.state) != len(cpu_params):
            raise RuntimeError("incomplete AdamW state")
        return {"clip_norm": norm, "changed_tensors": changed, "state_entries": len(optimizer.state),
                "update_seconds": time.perf_counter() - started}

    # ------------------------------------------------------------------ evaluation (V5 evaluate)
    def v5_eval_loss(self, model, input_ids, labels, segments: Optional[Sequence[int]] = None) -> float:
        self._same_model(model)
        self.host_check(2 * GiB)
        self.guard()
        model.eval()
        x, y, kw = self._inputs(input_ids, labels, segments, limit=self.max_gen_seq)
        with torch.no_grad():
            loss = float(self._loss(model, x, y, kw))
        if not math.isfinite(loss):
            raise RuntimeError("nonfinite validation loss")
        self.guard()
        return loss

    def v5_generate(self, model, tokenizer, messages, max_new_tokens: int = 256,
                    timeout_s: Optional[float] = None) -> str:
        """Explicit greedy KV-cache loop (lm_head is CPU-resident, next token goes back to the device)."""
        self._same_model(model)
        self.host_check(2 * GiB)
        self.guard()
        model.eval()
        timeout_s = self.step_timeout_s if timeout_s is None else float(timeout_s)
        eos = model.generation_config.eos_token_id if getattr(model, "generation_config", None) is not None else None
        if eos is None:
            eos = tokenizer.eos_token_id
        eos_ids = set(eos if isinstance(eos, (list, tuple)) else [eos])
        prefix = tokenizer.apply_chat_template(list(messages), tokenize=True, add_generation_prompt=True,
                                               enable_thinking=False, return_dict=False)
        if not isinstance(prefix, list) or not prefix or not isinstance(prefix[0], int):
            raise RuntimeError("unexpected tokenizer output")
        max_new_tokens = min(int(max_new_tokens), self.max_gen_seq - len(prefix))
        if max_new_tokens < 1:
            raise RuntimeError("prompt exceeds unchanged recipe limit")
        started = time.perf_counter()
        generated: List[int] = []
        with torch.no_grad():
            next_input = torch.tensor([prefix], dtype=torch.long, device=self.device)
            past = None
            for _ in range(max_new_tokens):
                result = model(input_ids=next_input, past_key_values=past, use_cache=True, return_dict=True,
                               logits_to_keep=1)
                if result.past_key_values is None:
                    raise RuntimeError("generation cache missing")
                past = result.past_key_values
                token = int(result.logits[0, -1].argmax())
                del result
                generated.append(token)
                if token in eos_ids:
                    break
                next_input = torch.tensor([[token]], dtype=torch.long, device=self.device)
                self.guard()
                self.host_check()
                if time.perf_counter() - started > timeout_s:
                    self.generation_truncated += 1
                    break
            del past, next_input
        return tokenizer.decode(generated, skip_special_tokens=True).strip()

    # ------------------------------------------------------------------ 1024-token stress (memory + timing)
    def stress(self, model, packed: Packed, *, steps: int, lr: float, weight_decay: float) -> Dict[str, Any]:
        """`steps` full optimizer steps (forward, backward, CPU AdamW) + one evaluation forward on `packed`, with the
        peak reserved VRAM compared to the stop fraction. Leaves the adapter CHANGED: the caller restores it."""
        ids, labels, seg = packed
        if self.cuda:
            torch.cuda.reset_peak_memory_stats()
        opt = self.v5_make_optimizer(model, lr, weight_decay)
        per_step = []
        for _ in range(steps):
            self.v5_train_step(model, opt, ids, labels, seg)
            per_step.append(dict(self.last_step))
        t = time.perf_counter()
        eval_loss = self.v5_eval_loss(model, ids, labels, seg)
        eval_s = time.perf_counter() - t
        self.release_optimizer()
        mem = self.snapshot()
        out = {"sequence_tokens": len(ids), "supervised_tokens": supervised_tokens(labels),
               "documents": len(set(seg)) if seg is not None else 1, "steps": per_step, "eval_loss": eval_loss,
               "eval_seconds": eval_s, "memory_after": mem, "limit_gib": self.limit_gib(),
               "host_available_gib": host_memory()["estimated_reclaim_aware_available_gib"],
               "step_seconds_max": max(s["step_seconds"] for s in per_step)}
        if self.cuda:
            out["peak_reserved_gib"] = mem["peak_reserved_gib"]
            out["headroom_to_limit_gib"] = self.limit_gib() - mem["peak_reserved_gib"]
            out["passed"] = mem["peak_reserved_gib"] <= self.limit_gib()
        else:
            out["passed"] = True
        return out

    def close(self) -> None:
        self.release_optimizer()
        self.model = self.embed = self.head = None
        self.named_params = []
        gc.collect()
        if self.cuda:
            torch.cuda.empty_cache()
        if self.backing_dir is not None:
            self.backing_dir.cleanup()
            self.backing_dir = None
