"""Longer-context validation plan for the A10G 32B rank-64 offload architecture: 1024 -> 2048 -> 4096.

V5 only processed short inputs (1,444 tokens over 24 steps, ~60 tokens/step); 1024 was a limit, not a demonstrated
workload. This module provides
  * memory_projection(seq_len)   an ESTIMATE of peak GPU allocation/reservation and host RAM from the V3/V5 measured
                                 points plus analytic per-token activation terms (formula below). NOT a measurement.
  * build_rung(rows, seq_len)    real long inputs for a rung: either long single documents (research documents in chat
                                 form) or several chat rows packed to the full window with block-causal isolation;
                                 measures actual token counts and refuses a rung that is not >= min_fill of the window.
  * stop_conditions / evaluate_rung_result   when the owner reports a rung's measured numbers, decide continue/stop.
  * plan()                       the full ladder with projections and stop conditions (printed by `plan` CLI).

Memory projection (ESTIMATE). Measured: after adapter initialisation (V3) allocated A0 = 18.536 GiB, reserved
R0 = 19.225 GiB; V5 training peak reserved was also 19.225 GiB at ~S0 = 60 tokens/step, so short-input activations fit
in the allocator slack. Bytes per token (bf16, micro-batch 1, gradient checkpointing per decoder layer):
  ckpt   = L * H * 2                                   checkpointed layer inputs (64 * 5120 * 2 = 655,360 B)
  layer  = 2 * 2 * (6H + 4*Q + 6*KV + 4*I)             one layer recomputed in backward: norms/residuals, q/o-sized,
                                                       k/v-sized and four MLP intermediates, x2 for their gradients
  allocated(S) ~= A0 + (S - S0) * (ckpt + layer) * (1 + margin)
  reserved(S)  ~= max(R0, allocated(S) * (1 + fragmentation))
(Q = heads*head_dim, KV = kv_heads*head_dim). low/high bands use margin 0 / 0.5 and fragmentation 0 / 0.08.
SDPA memory-efficient attention is assumed (no S^2 score matrix); the math fallback would add 2 * heads * S^2 bytes.
With these numbers the ESTIMATE says: full 1024-token steps straddle the 19.854 GiB guard, 2048 exceeds it and 4096
exceeds the 22.06 GiB device, unless the owner's offload frees more than the analytic terms assume. Measure, don't trust. The frozen lm_head runs on CPU in this architecture,
so logits (S x vocab FP32, plus their gradient) are a HOST term: 2 * 4 * V * S bytes. NF4 dequantisation buffers are
sequence-independent and already inside A0.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

from .a10g_offload_spec import GiB, LOCKED

LADDER = (1024, 2048, 4096)
V5 = {"adapter_allocated_gib": 18.535940170288086, "reserved_gib": 19.224609375, "tokens_per_step": 1444 / 24,
      "vram_gib": 22.06, "host_headroom_estimate_gib": 20.74}


def per_token_bytes(arch: Optional[Dict[str, int]] = None) -> Dict[str, float]:
    a = arch or LOCKED["architecture"]
    H, I, L = a["hidden"], a["intermediate"], a["layers"]
    Q, KV = a["heads"] * a["head_dim"], a["kv_heads"] * a["head_dim"]
    ckpt = L * H * 2
    layer = 2 * 2 * (6 * H + 4 * Q + 6 * KV + 4 * I)          # bf16 (2 B) activations, x2 for their gradients
    return {"checkpoint_bytes": float(ckpt), "layer_recompute_bytes": float(layer),
            "host_logits_bytes": float(2 * 4 * a["vocab"])}


def memory_projection(seq_len: int, *, vram_gib: float = V5["vram_gib"],
                      stop_fraction: float = LOCKED["memory_guards"]["vram_stop_fraction"],
                      sdpa_math_fallback: bool = False) -> Dict[str, Any]:
    pt = per_token_bytes()
    dS = max(0.0, seq_len - V5["tokens_per_step"])
    act = pt["checkpoint_bytes"] + pt["layer_recompute_bytes"]
    attn = 2 * LOCKED["architecture"]["heads"] * seq_len ** 2 if sdpa_math_fallback else 0.0
    bands = {}
    for name, margin, frag in (("low", 0.0, 0.0), ("high", 0.5, 0.08)):
        alloc = V5["adapter_allocated_gib"] + (dS * act * (1 + margin) + attn) / GiB
        bands[name] = {"allocated_gib": round(alloc, 3),
                       "reserved_gib": round(max(V5["reserved_gib"], alloc * (1 + frag)), 3)}
    limit = stop_fraction * vram_gib
    lo, hi = bands["low"]["reserved_gib"], bands["high"]["reserved_gib"]
    verdict = ("projected_within_guard" if hi <= limit else "projected_exceeds_guard" if lo > limit
               else "uncertain_straddles_guard")
    if lo > vram_gib:
        verdict = "projected_exceeds_device"
    host = pt["host_logits_bytes"] * seq_len / GiB
    return {"seq_len": seq_len, "ESTIMATE": True, "gpu": bands, "guard_limit_gib": round(limit, 3),
            "verdict": verdict, "host_logits_and_grad_gib": round(host, 3),
            "host_headroom_estimate_gib": V5["host_headroom_estimate_gib"],
            "per_token_bytes": pt, "basis": "V3 adapter allocated/reserved + V5 peak at ~60 tokens/step; analytic slope"}


STOP_CONDITIONS = (
    "OOM or any CUDA error at this rung",
    "peak reserved > 0.90 x 22.06 GiB (19.854 GiB) or steady device usage above the guard",
    "host headroom (cache-aware estimate) below the 512 MiB reserve before or during the step",
    "non-finite loss or gradient, or zero gradient",
    "step time > STEP_TIMEOUT_S",
    "actual tokens in the step < min_fill x seq_len (the rung was not really exercised)",
    "loss on the long batch differs from the per-document unpacked loss by > 1e-2 relative (masking/packing error)",
    "a previous rung failed (the ladder only climbs after a pass)",
)


def evaluate_rung_result(seq_len: int, measured: Dict[str, Any], min_fill: float = 0.9,
                         vram_gib: float = V5["vram_gib"]) -> Dict[str, Any]:
    """Owner-reported numbers for one rung -> {"pass", "reasons"}. Missing measurements fail closed."""
    limit = LOCKED["memory_guards"]["vram_stop_fraction"] * vram_gib
    r = []
    need = ("peak_reserved_gib", "tokens", "loss_finite", "grad_finite", "step_seconds", "step_timeout_s")
    miss = [k for k in need if k not in measured]
    if miss:
        return {"seq_len": seq_len, "pass": False, "reasons": [f"missing measurements {miss}"]}
    if measured.get("oom"):
        r.append("OOM")
    if measured["peak_reserved_gib"] > limit:
        r.append(f"peak reserved {measured['peak_reserved_gib']:.3f} GiB > guard {limit:.3f}")
    if measured["tokens"] < min_fill * seq_len:
        r.append(f"only {measured['tokens']} tokens < {min_fill:.0%} of {seq_len}")
    if not (measured["loss_finite"] and measured["grad_finite"]):
        r.append("non-finite loss/gradient")
    if measured["step_seconds"] > measured["step_timeout_s"]:
        r.append("step timeout")
    if "host_headroom_gib" in measured and measured["host_headroom_gib"] < LOCKED["memory_guards"]["host_reserve_bytes"] / GiB:
        r.append("host headroom below reserve")
    return {"seq_len": seq_len, "pass": not r, "reasons": r}


def next_rung(results: Sequence[Dict[str, Any]]) -> Optional[int]:
    """The next ladder rung to try, or None when the ladder is finished or a rung failed (stop)."""
    done = {x["seq_len"]: x["pass"] for x in results}
    for s in LADDER:
        if s not in done:
            return s
        if not done[s]:
            return None
    return None


# ------------------------------------------------------------------ real long inputs
def long_document_row(document: str, question: str, answer: str, family: str = "long_context",
                      doc_id: str = "") -> Dict[str, Any]:
    """A research document in chat form: the document and question are context (masked), the answer is trained."""
    return {"id": doc_id or None, "family": family,
            "messages": [{"role": "user", "content": f"{document}\n\nQuestion: {question}"},
                         {"role": "assistant", "content": answer}]}


def build_rung(encoded: Sequence[Tuple[List[int], List[int]]], seq_len: int, pad_id: int, mode: str = "packed",
               min_fill: float = 0.9):
    """encoded: (ids, labels) rows from data.encode_chat. mode='long': one row per document, rows must already be
    >= min_fill * seq_len; mode='packed': first-fit-decreasing packing into seq_len windows, keeping only windows filled
    >= min_fill. Returns (Packed batch, report with exact token counts). Raises if no row/window reaches min_fill."""
    from vincent.training import efficiency as E

    from .data import to_row
    rows = [to_row(i, l) for i, l in encoded]
    too_long = [k for k, r in enumerate(rows) if len(r[0]) > seq_len]
    if too_long:
        raise ValueError(f"rows {too_long[:5]} exceed seq_len {seq_len} (no truncation)")
    if mode == "long":
        bins = [[k] for k, r in enumerate(rows) if len(r[0]) >= min_fill * seq_len]
    elif mode == "packed":
        bins = [b for b in E.plan_packs([len(r[0]) for r in rows], seq_len)
                if sum(len(rows[k][0]) for k in b) >= min_fill * seq_len]
    else:
        raise ValueError("mode must be 'long' or 'packed'")
    if not bins:
        raise ValueError(f"no {mode} window reaches {min_fill:.0%} of {seq_len} tokens; supply longer real inputs")
    packed = E.pack_rows(rows, seq_len, pad_id, bins=bins, pad_to=seq_len)
    real = [int((packed.seq_ids[b] >= 0).sum()) for b in range(len(bins))]
    report = {"seq_len": seq_len, "mode": mode, "windows": len(bins), "tokens_per_window": real,
              "fill": [round(t / seq_len, 4) for t in real], "documents_per_window": [len(b) for b in bins],
              "target_tokens": int(packed.loss_mask.sum()), "dropped_rows": sorted(set(range(len(rows))) -
                                                                                {k for b in bins for k in b})}
    return packed, report


def plan(min_fill: float = 0.9) -> Dict[str, Any]:
    return {"ladder": list(LADDER), "projections": [memory_projection(s) for s in LADDER],
            "stop_conditions": list(STOP_CONDITIONS), "min_fill": min_fill,
            "inputs": "real long inputs only: approved long research documents (mode='long') or approved chat rows "
                      "packed to the window with block-causal isolation (mode='packed'); synthetic padding does not count",
            "procedure": ["run each rung as a separate owner-launched job with the unchanged V5 offload code path",
                          "measure: tokens, peak reserved/allocated, host headroom, step time, loss/grad finiteness",
                          "evaluate_rung_result(seq_len, measured); climb only after a pass (next_rung)",
                          "no rank/target/precision reduction to make a rung fit; a failing rung is a finding"],
            "note": "projections are ESTIMATES from V3/V5 points and analytic slopes, not measurements"}
