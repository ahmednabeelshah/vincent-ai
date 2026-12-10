"""Staged GPU validation: 15 gates, stop at the first failure, GPU gates run only with a valid authorization.

 #  gate                     GPU?   what PASS means
 1  hardware                 no*    a supported card, consistent driver/torch view, a profile selected for it
 2  cuda_torch               no*    torch sees CUDA and its arch list contains the card's architecture (sm_86/sm_120)
 3  bf16                     yes    BF16 is supported and a BF16 matmul matches FP32 within 1e-2 relative
 4  nf4                      yes    bitsandbytes >= the profile's verified version; NF4 Linear4bit forward matches its
                                    own dequantised weight, backward gives finite input gradients
 5  memory                   yes    free device memory >= the profile's ESTIMATED peak + margin, estimate <= limit
 6  weights_tokenizer        no     pinned config and tokenizer load; the meta-device model has exactly
                                    32,762,123,264 parameters (no download of weights needed for this gate)
 7  checkpoint_destination   no     the store's file operations succeed in CKPT_DEST (v7_data.write_probe)
 8  mini_forward_backward    dev    a tiny random Qwen3 through the profile's runtime on the training device: the
                                    runtime's own equivalence check passes and 2 optimizer steps change the adapter
 9  full_model_load          yes    pinned Qwen3-32B NF4 loads; 448 targets / 536,870,912 trainable FP32 parameters
10  gradient_equivalence     yes    V7 activation-offload equivalence passes; for RTX optimized mode also the
                                    placement equivalence (receipt written), then the validated placement is restored
11  baseline_stress          yes    the platform's validated profile passes 1024-token stress steps under its guard
                                    (stress receipt written: required before full training)
12  optimized_stress         yes    RTX optimized mode only: GPU-resident placement passes 1024-token stress under 0.85,
                                    then the context ladder (stress only) with rollback thresholds; receipts per rung
13  profiling                no     memory / throughput summary of 11-12 vs the estimates (fails if nothing measured)
14  checkpoint_roundtrip     yes    adapter + AdamW state saved, restored bitwise, the resumed step equals the live one
15  verdict                  no     READY only if every gate passed or was not applicable

*  1-2 query the driver (no kernels); they run without authorization and stop a GPU-less host immediately.
GPU gates without a valid authorization are BLOCKED_NOT_AUTHORIZED and the workflow stops there.
A rehearsal (fake facts, CPU) runs every non-GPU gate for real and marks GPU gates NOT_RUN_REHEARSAL; its verdict is
REHEARSAL_ONLY and it can never produce a receipt or a READY verdict.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from vincent.gpu_readiness import hardware as HW
from vincent.gpu_readiness import profiles as P
from vincent.gpu_readiness import receipts as RC

GiB = 2 ** 30
GPU_PHRASE = "I-AUTHORIZE-GPU-VALIDATION"
PASS, FAIL, NA = "PASS", "FAIL", "NOT_APPLICABLE"
BLOCKED, SKIPPED, REHEARSAL = "BLOCKED_NOT_AUTHORIZED", "SKIPPED_AFTER_STOP", "NOT_RUN_REHEARSAL"
OK_STATES = (PASS, NA)
STATEFUL_FROM = 9                     # gates 9-14 need the model loaded in this process


class GateFailure(RuntimeError):
    pass


# ==================================================================================================================
# authorization
# ==================================================================================================================
def make_authorization(platform: str, repo_commit: str, hours: float = 12.0, phrase: str = "",
                       now: Optional[float] = None) -> Dict[str, Any]:
    if platform not in ("a10g", "rtx_pro_6000_blackwell", "any"):
        raise ValueError("platform a10g | rtx_pro_6000_blackwell | any")
    t = now if now is not None else time.time()
    return {"phrase": phrase, "platform": platform, "repo_commit": repo_commit, "created_unix": t,
            "expires_unix": t + hours * 3600}


def check_authorization(auth: Optional[Dict[str, Any]], *, platform: str, repo_commit: str,
                        now: Optional[float] = None) -> List[str]:
    if not auth:
        return ["no GPU authorization supplied"]
    problems = []
    if auth.get("phrase") != GPU_PHRASE:
        problems.append("authorization phrase does not match")
    if auth.get("platform") not in ("any", platform):
        problems.append(f"authorized for {auth.get('platform')}, detected {platform}")
    if auth.get("repo_commit") != repo_commit:
        problems.append(f"authorized commit {str(auth.get('repo_commit'))[:12]} != running commit {repo_commit[:12]}")
    if (now if now is not None else time.time()) > float(auth.get("expires_unix", 0)):
        problems.append("authorization expired")
    return problems


# ==================================================================================================================
# context
# ==================================================================================================================
@dataclass
class Context:
    ckpt_dest: str
    repo_commit: str
    request: str = "auto"
    mode: str = "conservative"
    allow_a10g_fallback: bool = False
    authorization: Optional[Dict[str, Any]] = None
    rehearsal: bool = False
    simulation: bool = False          # CPU stand-in for the GPU path (tests): receipts marked, verdict SIMULATED_*
    facts: Optional[HW.HostFacts] = None
    device: str = "cuda:0"
    stress_steps: int = 2
    lr: float = 2e-5
    weight_decay: float = 0.01
    seed: int = 8401
    store: Optional[RC.ReceiptStore] = None
    code: Optional[str] = None
    # injectable implementations (defaults touch the real GPU / Hugging Face); tests and rehearsals replace them
    probes: Dict[str, Callable[["Context"], Dict[str, Any]]] = field(default_factory=dict)
    loader: Optional[Callable[["Context"], Tuple[Any, Any, Any]]] = None
    sequence: Optional[Callable[["Context", int], Tuple[List[int], List[int], List[int]]]] = None
    # filled while running
    decision: Dict[str, Any] = field(default_factory=dict)
    profile: Dict[str, Any] = field(default_factory=dict)
    rt: Any = None
    model: Any = None
    tok: Any = None
    measured: Dict[str, Any] = field(default_factory=dict)

    def receipts(self) -> RC.ReceiptStore:
        if self.store is None:
            self.store = RC.ReceiptStore(Path(self.ckpt_dest) / "receipts")
        return self.store

    def fingerprint(self) -> Dict[str, Any]:
        return HW.fingerprint(self.facts)

    def receipt(self, kind: str, profile: str, measured: Dict[str, Any], passed: bool, **extra: Any) -> None:
        if self.rehearsal:
            return
        self.receipts().add(RC.make(kind, profile, self.fingerprint(), measured, passed=passed, code=self.code,
                                    repo_commit=self.repo_commit, simulation=self.simulation, **extra))


# ==================================================================================================================
# gates
# ==================================================================================================================
def g_hardware(ctx: Context) -> Dict[str, Any]:
    if ctx.facts is None:
        ctx.facts = HW.detect()
    d = P.select(ctx.facts, request=ctx.request, mode=ctx.mode, purpose="stress", store=ctx.receipts(),
                 allow_a10g_fallback=ctx.allow_a10g_fallback, code=ctx.code)
    ctx.decision = d
    if not d["allowed"]:
        raise GateFailure("; ".join(d["reasons"]) or "no profile")
    # the staged run validates the platform's base profile and (optimized mode) the optimized placement on top
    base = "a10g_v7" if d["platform"] == "a10g" else "rtx6000_conservative"
    ctx.profile = P.load_profile(base)
    return {"facts": ctx.facts.to_dict(), "classification": d["hardware"], "selected": d["profile"],
            "base_profile": base, "reasons": d["reasons"], "fallback": d["fallback"], "identity": d["identity"]}


def g_cuda_torch(ctx: Context) -> Dict[str, Any]:
    f = ctx.facts
    if not f.cuda_available or not f.torch_cuda:
        raise GateFailure("torch has no CUDA runtime")
    cc = ctx.decision["hardware"]["capability"]
    need = (ctx.profile.get("preflight") or {}).get("required_arch") or f"sm_{cc[0]}{cc[1]}"
    if need not in f.arch_list:
        raise GateFailure(f"torch {f.torch_version} (CUDA {f.torch_cuda}) arch list {f.arch_list} lacks {need}")
    return {"torch": f.torch_version, "torch_cuda": f.torch_cuda, "required_arch": need, "arch_list": f.arch_list}


def _probe(ctx: Context, name: str, default: Callable[[Context], Dict[str, Any]]) -> Dict[str, Any]:
    return (ctx.probes.get(name) or default)(ctx)


def _bf16_default(ctx: Context) -> Dict[str, Any]:
    import torch
    if not torch.cuda.is_bf16_supported():
        raise GateFailure("BF16 not supported")
    g = torch.Generator(device=ctx.device).manual_seed(0)
    a = torch.randn(512, 512, device=ctx.device, generator=g)
    b = torch.randn(512, 512, device=ctx.device, generator=g)
    ref = a.double() @ b.double()
    out = (a.bfloat16() @ b.bfloat16()).double()
    return {"relative_error": float((out - ref).norm() / ref.norm())}


def g_bf16(ctx: Context) -> Dict[str, Any]:
    r = _probe(ctx, "bf16", _bf16_default)
    if not r["relative_error"] <= 1e-2:
        raise GateFailure(f"BF16 matmul relative error {r['relative_error']:.3g} > 1e-2")
    return r


def _version_tuple(v: str) -> Tuple[int, ...]:
    out = []
    for part in v.split("+")[0].split("."):
        digits = "".join(ch for ch in part if ch.isdigit())
        out.append(int(digits or 0))
    return tuple(out)


def _nf4_default(ctx: Context) -> Dict[str, Any]:
    import bitsandbytes as bnb
    import torch
    from bitsandbytes.functional import dequantize_4bit
    lin = bnb.nn.Linear4bit(256, 256, bias=False, compute_dtype=torch.bfloat16, quant_type="nf4",
                            compress_statistics=True).to(ctx.device)
    x = torch.randn(8, 256, device=ctx.device, dtype=torch.bfloat16, requires_grad=True)
    y = lin(x)
    w = dequantize_4bit(lin.weight.data, lin.weight.quant_state).to(torch.bfloat16)
    ref = x.detach() @ w.t()
    y.float().sum().backward()
    return {"version": bnb.__version__, "relative_error": float((y.detach().float() - ref.float()).norm()
                                                                 / ref.float().norm()),
            "input_grad_finite": bool(torch.isfinite(x.grad).all())}


def g_nf4(ctx: Context) -> Dict[str, Any]:
    r = _probe(ctx, "nf4", _nf4_default)
    need = (ctx.profile.get("preflight") or {}).get("min_bitsandbytes")
    if need and _version_tuple(r["version"]) < _version_tuple(need):
        raise GateFailure(f"bitsandbytes {r['version']} < {need} (the version verified to carry this card's kernels)")
    if not r["relative_error"] <= 1e-2 or not r["input_grad_finite"]:
        raise GateFailure(f"NF4 check failed: {r}")
    return r


def _memory_default(ctx: Context) -> Dict[str, Any]:
    import torch
    from vincent.quant.training.v5_offload import host_memory
    free, total = torch.cuda.mem_get_info(ctx.device)
    return {"free_bytes": int(free), "total_bytes": int(total),
            "host_available_bytes": int(host_memory()["estimated_reclaim_aware_available_bytes"])}


def g_memory(ctx: Context) -> Dict[str, Any]:
    m = _probe(ctx, "memory", _memory_default)
    total_gib = m["total_bytes"] / GiB
    names = [ctx.profile["profile"]] + (["rtx6000_optimized"] if ctx.mode == "optimized"
                                        and ctx.decision["platform"] == "rtx_pro_6000_blackwell" else [])
    est = {n: P.estimate_memory(P.load_profile(n), total_gib=total_gib) for n in names}
    worst = max(e["estimated_peak_allocated_gib"] for e in est.values())
    margin = 2.0
    if m["free_bytes"] / GiB < worst + margin:
        raise GateFailure(f"free device memory {m['free_bytes'] / GiB:.2f} GiB < estimated peak {worst:.2f} + "
                          f"{margin} GiB margin (another process on the GPU?)")
    bad = [n for n, e in est.items() if e["estimated_headroom_gib"] <= 0]
    if bad:
        raise GateFailure(f"estimated peak exceeds the stop limit for {bad}")
    need_host = 8 * GiB                                  # CPU AdamW state + gradient copies on the validated path
    if m.get("host_available_bytes") is not None and m["host_available_bytes"] < need_host:
        raise GateFailure(f"host memory {m['host_available_bytes'] / GiB:.1f} GiB < {need_host / GiB:.0f} GiB")
    return {"memory": m, "estimates": est, "kind": "free memory measured; peaks ESTIMATED"}


def _weights_default(ctx: Context) -> Dict[str, Any]:
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    L = ctx.profile["_locked"]
    cfg = AutoConfig.from_pretrained(L["base_model"], revision=L["revision"])
    with torch.device("meta"):
        m = AutoModelForCausalLM.from_config(cfg)
    n = sum(p.numel() for p in m.parameters())
    tok = AutoTokenizer.from_pretrained(L["base_model"], revision=L["revision"])
    return {"logical_parameters": int(n), "config": {k: getattr(cfg, k) for k in (
        "num_hidden_layers", "hidden_size", "intermediate_size", "num_attention_heads", "num_key_value_heads",
        "head_dim", "vocab_size")}, "tokenizer_has_chat_template": bool(getattr(tok, "chat_template", None)),
        "revision": L["revision"]}


def g_weights_tokenizer(ctx: Context) -> Dict[str, Any]:
    r = _probe(ctx, "weights", _weights_default)
    L = ctx.profile["_locked"]
    a = L["architecture"]
    expect = {"num_hidden_layers": a["layers"], "hidden_size": a["hidden"], "intermediate_size": a["intermediate"],
              "num_attention_heads": a["heads"], "num_key_value_heads": a["kv_heads"], "head_dim": a["head_dim"],
              "vocab_size": a["vocab"]}
    if r["config"] != expect:
        raise GateFailure(f"pinned config differs from the locked architecture: {r['config']} != {expect}")
    if r["logical_parameters"] != L["logical_parameters"]:
        raise GateFailure(f"{r['logical_parameters']:,} parameters != locked {L['logical_parameters']:,}")
    if not r["tokenizer_has_chat_template"]:
        raise GateFailure("tokenizer has no chat template")
    return r


def g_checkpoint_destination(ctx: Context) -> Dict[str, Any]:
    from vincent.quant.training.v7_data import write_probe
    Path(ctx.ckpt_dest).mkdir(parents=True, exist_ok=True)
    return write_probe(ctx.ckpt_dest)


class _Tok:
    eos_token_id = 1


def tiny_model(device: str, seed: int = 0, layers: int = 2):
    """Random tiny Qwen3 (no download), FP32, with the 4-bit flag the NF4 model carries (prepare's quantized branch)."""
    import torch
    import transformers
    cfg = transformers.Qwen3Config(vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=layers,
                                   num_attention_heads=2, num_key_value_heads=1, head_dim=16,
                                   max_position_embeddings=256, tie_word_embeddings=False)
    torch.manual_seed(seed)
    m = transformers.Qwen3ForCausalLM(cfg).to(device)
    m.config._attn_implementation = "eager"
    m.is_loaded_in_4bit = True
    return m


def synthetic_packed(n_tokens: int, vocab: int, seed: int = 0, docs: int = 3) -> Tuple[List[int], List[int], List[int]]:
    """Deterministic packed sequence: `docs` documents, each with a supervised second half."""
    import random
    rng = random.Random(seed)
    ids, labels, segs = [], [], []
    per = n_tokens // docs
    for d in range(docs):
        n = per if d < docs - 1 else n_tokens - per * (docs - 1)
        toks = [rng.randrange(2, vocab) for _ in range(n)]
        ids += toks
        labels += [-100] * (n // 2) + toks[n // 2:]
        segs += [d] * n
    return ids, labels, segs


def g_mini_forward_backward(ctx: Context) -> Dict[str, Any]:
    import torch
    from vincent.gpu_readiness.resident import runtime_for_profile
    from vincent.quant.training import a10g_offload_spec as S
    results = {}
    names = [ctx.profile["profile"]] + (["rtx6000_optimized"] if ctx.mode == "optimized"
                                        and ctx.decision["platform"] == "rtx_pro_6000_blackwell" else [])
    for name in names:
        prof = P.load_profile(name)
        base = tiny_model(ctx.device, ctx.seed)
        expected = {n: tuple(p.shape) for n, p in base.named_parameters()}
        ep = base.get_input_embeddings().weight.numel() + base.get_output_embeddings().weight.numel()
        with tempfile.TemporaryDirectory(prefix="vincent_gate8_") as scratch:
            kw = {"defer_move": True} if prof["runtime"] == "resident" else {}
            rt = runtime_for_profile(prof, S.LOCKED, device=ctx.device, record={}, max_seq=256, step_timeout_s=600,
                                     **kw)
            model, _ = rt.prepare(base, _Tok(), 0.1, expected=expected, rank=4, alpha=8, endpoint_dtype=torch.float32,
                                  endpoint_parameters=ep, compute_dtype=torch.float32, scratch=scratch)
            with torch.no_grad():
                for i, (n, p) in enumerate(rt.named_params):
                    if "lora_B" in n:
                        p.copy_(torch.randn(p.shape, generator=torch.Generator().manual_seed(i)).to(p.device) * 0.05)
            pk = synthetic_packed(96, 128, ctx.seed)
            if prof["runtime"] == "resident":
                eq = rt.placement_equivalence(model, *pk)
            else:
                eq = rt.activation_offload_equivalence(model, *pk)
            before = {n: p.detach().clone() for n, p in rt.named_params}
            st = rt.stress(model, pk, steps=2, lr=1e-3, weight_decay=0.01)
            changed = sum(not torch.equal(before[n], p) for n, p in rt.named_params)
            rt.close()
        if not eq["passed"] or not st["passed"] or changed == 0 or not all(
                math.isfinite(s["loss"]) for s in st["steps"]):
            raise GateFailure(f"{name}: equivalence {eq['passed']}, stress {st['passed']}, changed tensors {changed}")
        results[name] = {"equivalence_passed": True, "losses": [s["loss"] for s in st["steps"]],
                         "changed_tensors": changed}
    return {"device": ctx.device, "profiles": results}


def _default_loader(ctx: Context):
    from vincent.gpu_readiness.resident import ResidentRuntime
    from vincent.quant.training.v7_memory import V7MemoryRuntime
    L = ctx.profile["_locked"]
    common = dict(device=ctx.device, record={}, vram_stop_fraction=ctx.profile["limits"]["vram_stop_fraction"],
                  activation_offload=True, dump_dir=str(Path(ctx.ckpt_dest) / "memory"))
    if ctx.decision["platform"] == "rtx_pro_6000_blackwell":   # endpoints as the optimized profile places them
        rt = ResidentRuntime(L, endpoints=P.load_profile("rtx6000_optimized")["placement"]["endpoints"],
                             optimizer="cpu_fp32_adamw", defer_move=True, **common)
    else:
        rt = V7MemoryRuntime(L, **common)
    tok = rt.v5_load_tokenizer(L)
    model, tok = rt.v5_load_model(L, ctx.profile["_training"]["lora_dropout"])
    return rt, model, tok


def g_full_model_load(ctx: Context) -> Dict[str, Any]:
    rt, model, tok = (ctx.loader or _default_loader)(ctx)
    ctx.rt, ctx.model, ctx.tok = rt, model, tok
    L = ctx.profile["_locked"]
    ad = rt.record.get("adapter") or {}
    if ctx.simulation:                              # tiny stand-in model: counts checked by prepare() itself
        return {"adapter": ad, "memory": rt.snapshot(), "simulation": True}
    for k in ("trainable_parameters", "target_count", "rank", "alpha"):
        want = L["lora"][k]
        if ad.get(k) != want:
            raise GateFailure(f"adapter {k} {ad.get(k)} != locked {want}")
    return {"adapter": ad, "memory": rt.snapshot()}


def _sequence(ctx: Context, n: int) -> Tuple[List[int], List[int], List[int]]:
    if ctx.sequence is not None:
        return ctx.sequence(ctx, n)
    vocab = ctx.profile["_locked"]["architecture"]["vocab"]
    return synthetic_packed(n, vocab, ctx.seed)


def g_gradient_equivalence(ctx: Context) -> Dict[str, Any]:
    rt, model = ctx.rt, ctx.model
    pk = _sequence(ctx, ctx.profile["limits"]["seq_len"])
    out: Dict[str, Any] = {}
    if getattr(rt, "offload_info", None):
        out["activation_offload"] = rt.activation_offload_equivalence(model, *pk, seed=ctx.seed)
        if not out["activation_offload"]["passed"]:
            raise GateFailure("activation-offload equivalence failed")
    if ctx.mode == "optimized" and ctx.decision["platform"] == "rtx_pro_6000_blackwell":
        opt = P.load_profile("rtx6000_optimized")
        crit = opt.get("equivalence") or {}
        # measured in the TRAINING configuration of the optimized profile (activation offload as the profile sets it;
        # the readiness runtime keeps offload on for the conservative stress that follows)
        from vincent.quant.training.v7_memory import set_activation_offload
        info = getattr(rt, "offload_info", None)
        set_activation_offload(info, bool(opt["placement"]["activation_offload"]))
        try:
            eq = rt.placement_equivalence(model, *pk, seed=ctx.seed, lr=ctx.lr, weight_decay=ctx.weight_decay,
                                          noise_floor=True,
                                          **{k: crit[k] for k in ("max_relative_l2", "control_multiplier",
                                                                  "max_loss_abs_diff") if k in crit})
        finally:
            set_activation_offload(info, True)
        rt.restore_cpu_endpoints()
        eq["placement"]["optimizer"] = opt["placement"]["optimizer"]   # the optimizer arm compares CPU vs GPU AdamW
        out["placement"] = {k: eq[k] for k in ("passed", "gradient_bound", "bound_source", "placement", "head_device",
                                               "matmul_precision", "loss", "control", "resident", "optimizer",
                                               "noise_floor") if k in eq}
        ctx.measured["placement_equivalence"] = out["placement"]
        ctx.receipt("equivalence", "rtx6000_optimized", out["placement"], eq["passed"])
        if not eq["passed"]:
            raise GateFailure("placement equivalence failed: optimized profile stays disabled")
    if not out:
        raise GateFailure("no equivalence check was applicable (activation offload missing)")
    return out


def _stress_summary(res: Dict[str, Any], total: Optional[int]) -> Dict[str, Any]:
    steps = res.get("steps") or []
    tok = sum(s.get("input_tokens", 0) for s in steps)
    secs = sum(s.get("step_seconds", 0) for s in steps)
    peak = res.get("peak_reserved_gib")
    return {"passed": bool(res.get("passed")), "peak_reserved_gib": peak,
            "peak_reserved_fraction": (peak * GiB / total) if (peak is not None and total) else None,
            "tokens_per_second": tok / secs if secs > 0 else None,
            "update_seconds": [s.get("update_seconds") for s in steps],
            "losses": [s.get("loss") for s in steps], "limit_gib": res.get("limit_gib")}


def g_baseline_stress(ctx: Context) -> Dict[str, Any]:
    rt = ctx.rt
    if hasattr(rt, "optimizer_placement"):
        rt.optimizer_placement = "cpu_fp32_adamw"
        rt.restore_cpu_endpoints()
    pk = _sequence(ctx, ctx.profile["limits"]["seq_len"])
    res = rt.stress(ctx.model, pk, steps=ctx.stress_steps, lr=ctx.lr, weight_decay=ctx.weight_decay)
    s = _stress_summary(res, getattr(rt, "total", None))
    ctx.measured["baseline_stress"] = s
    ctx.receipt("stress", ctx.profile["profile"], s, s["passed"], seq_len=len(pk[0]))
    if not s["passed"]:
        raise GateFailure(f"baseline stress failed: {s}")
    return s


def ladder_decision(rung: Dict[str, Any], s: Dict[str, Any]) -> Optional[str]:
    """Rollback reason for one ladder rung's stress summary, or None if the rung passed."""
    rb = rung.get("rollback") or {}
    if not s.get("passed"):
        return "stress did not pass"
    if rb.get("nonfinite") and any(not math.isfinite(x) for x in s.get("losses") or [float("nan")]):
        return "nonfinite loss"
    f = s.get("peak_reserved_fraction")
    if f is not None and f > rb.get("peak_reserved_fraction", 1.0):
        return f"peak reserved fraction {f:.3f} > {rb['peak_reserved_fraction']}"
    step_max = rb.get("step_seconds")
    tps = s.get("tokens_per_second")
    if step_max and tps and rung["seq_len"] / tps > step_max:
        return f"step time {rung['seq_len'] / tps:.1f}s > {step_max}s"
    return None


def g_optimized_stress(ctx: Context) -> Dict[str, Any]:
    if ctx.mode != "optimized" or ctx.decision["platform"] != "rtx_pro_6000_blackwell":
        return {"status": NA, "reason": "optimized placement applies only to RTX PRO 6000 in optimized mode"}
    if not (ctx.measured.get("placement_equivalence") or {}).get("passed"):
        raise GateFailure("placement equivalence did not pass in this run")
    from vincent.quant.training.v7_memory import set_activation_offload
    opt = P.load_profile("rtx6000_optimized")
    rt = ctx.rt
    rt.vram_stop_fraction = opt["limits"]["vram_stop_fraction"]
    rt.move_endpoints()
    rt.optimizer_placement = "gpu_fp32_adamw"
    set_activation_offload(getattr(rt, "offload_info", None), bool(opt["placement"]["activation_offload"]))
    pk = _sequence(ctx, opt["limits"]["seq_len"])
    res = rt.stress(ctx.model, pk, steps=ctx.stress_steps, lr=ctx.lr, weight_decay=ctx.weight_decay)
    s = _stress_summary(res, getattr(rt, "total", None))
    ctx.measured["optimized_stress"] = s
    ctx.receipt("stress", "rtx6000_optimized", s, s["passed"], seq_len=len(pk[0]))
    if not s["passed"]:
        raise GateFailure(f"optimized stress failed: {s}")
    ladder, max_seq = [], opt["limits"]["seq_len"]
    saved_max = rt.max_seq
    try:
        for rung in opt.get("ladder") or []:
            rt.max_seq = rung["seq_len"]             # stress only; training length is unchanged
            try:
                r = rt.stress(ctx.model, _sequence(ctx, rung["seq_len"]), steps=ctx.stress_steps, lr=ctx.lr,
                              weight_decay=ctx.weight_decay)
                rs = _stress_summary(r, getattr(rt, "total", None))
            except Exception as e:  # noqa: BLE001 - an OOM on a rung is a rollback, not a crash of the workflow
                rs = {"passed": False, "error": f"{type(e).__name__}: {str(e)[:300]}"}
                _release(rt)
            reason = ladder_decision(rung, rs)
            ladder.append({"rung": rung["name"], "seq_len": rung["seq_len"], "summary": rs, "rollback": reason})
            if reason:
                break
            max_seq = rung["seq_len"]
            ctx.receipt("ladder", "rtx6000_optimized", rs, True, seq_len=rung["seq_len"])
    finally:
        rt.max_seq = saved_max
    ctx.measured["ladder"] = ladder
    return {"stress_1024": s, "ladder": ladder, "max_stress_validated_seq_len": max_seq}


def _release(rt) -> None:
    import gc
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:  # pragma: no cover
        pass


def g_profiling(ctx: Context) -> Dict[str, Any]:
    m = ctx.measured
    if ctx.rehearsal and not m.get("baseline_stress"):
        return {"status": NA, "reason": "rehearsal: no GPU measurements"}
    if not m.get("baseline_stress"):
        raise GateFailure("nothing was measured")
    total_gib = (ctx.decision.get("hardware") or {}).get("total_gib")
    out = {"measured": {k: m[k] for k in ("baseline_stress", "optimized_stress", "ladder") if k in m}}
    est = P.estimate_memory(ctx.profile, total_gib=total_gib)
    out["baseline_estimate_gib"] = est["estimated_peak_allocated_gib"]
    b = m["baseline_stress"]
    if b.get("peak_reserved_gib") is not None:
        out["baseline_measured_minus_estimate_gib"] = round(b["peak_reserved_gib"] - est["estimated_peak_allocated_gib"], 3)
    if m.get("optimized_stress") and b.get("tokens_per_second") and m["optimized_stress"].get("tokens_per_second"):
        out["optimized_speedup_tokens_per_second"] = m["optimized_stress"]["tokens_per_second"] / b["tokens_per_second"]
    return out


def g_checkpoint_roundtrip(ctx: Context) -> Dict[str, Any]:
    import torch
    from vincent.quant.training.adapter_store import AdapterCheckpointStore
    rt, model = ctx.rt, ctx.model
    pk = _sequence(ctx, min(256, ctx.profile["limits"]["seq_len"]))
    opt = rt.v5_make_optimizer(model, ctx.lr, ctx.weight_decay)
    torch.manual_seed(ctx.seed)
    rt.v5_train_step(model, opt, *pk)
    store = AdapterCheckpointStore(Path(ctx.ckpt_dest) / "readiness_ckpt", keep_last=1)
    keys = rt.v5_optimizer_param_keys(model, opt)
    t = time.perf_counter()
    entry = store.save(model, step=1, config_hash="gpu-readiness", dataset_sha256="synthetic", optimizer=opt,
                       param_keys=keys, trainer_state={"step": 1})
    save_s = time.perf_counter() - t
    saved = {n: p.detach().to("cpu", copy=True) for n, p in rt.named_params}
    torch.manual_seed(ctx.seed + 1)
    rt.v5_train_step(model, opt, *pk)
    live = {n: p.detach().to("cpu", copy=True) for n, p in rt.named_params}
    t = time.perf_counter()
    m = store.get(entry["id"])
    store.load_adapter(m, model)
    restored_equal = all(torch.equal(saved[n], p.detach().to("cpu")) for n, p in rt.named_params)
    store.load_optimizer(m, opt, model, keys)
    rt.sync_masters(model, opt, reset_state=False)
    load_s = time.perf_counter() - t
    torch.manual_seed(ctx.seed + 1)
    rt.v5_train_step(model, opt, *pk)
    resumed = {n: p.detach().to("cpu", copy=True) for n, p in rt.named_params}
    num = sum(float((live[n] - resumed[n]).float().norm()) ** 2 for n in live)
    den = sum(float((live[n] - saved[n]).float().norm()) ** 2 for n in live)
    rel = math.sqrt(num / den) if den > 0 else 0.0
    bitwise = all(torch.equal(live[n], resumed[n]) for n in live)
    rt.release_optimizer()
    out = {"restored_bitwise": restored_equal, "resumed_step_bitwise": bitwise, "resumed_step_relative_l2": rel,
           "save_seconds": save_s, "load_seconds": load_s, "checkpoint": entry["id"]}
    if not restored_equal or not (bitwise or rel <= 1e-4):
        raise GateFailure(f"checkpoint roundtrip mismatch: {out}")
    ctx.receipt("checkpoint_roundtrip", ctx.profile["profile"], out, True)
    return out


def g_verdict(ctx: Context) -> Dict[str, Any]:
    return {}                                       # computed by the runner from the other gates


@dataclass(frozen=True)
class Gate:
    n: int
    name: str
    gpu: bool
    fn: Callable[[Context], Dict[str, Any]]
    rehearse: bool = False            # a GPU gate a CPU rehearsal still runs on the CPU device


GATES: Tuple[Gate, ...] = (
    Gate(1, "hardware", False, g_hardware),
    Gate(2, "cuda_torch", False, g_cuda_torch),
    Gate(3, "bf16", True, g_bf16),
    Gate(4, "nf4", True, g_nf4),
    Gate(5, "memory", True, g_memory),
    Gate(6, "weights_tokenizer", False, g_weights_tokenizer),
    Gate(7, "checkpoint_destination", False, g_checkpoint_destination),
    Gate(8, "mini_forward_backward", True, g_mini_forward_backward, rehearse=True),
    Gate(9, "full_model_load", True, g_full_model_load),
    Gate(10, "gradient_equivalence", True, g_gradient_equivalence),
    Gate(11, "baseline_stress", True, g_baseline_stress),
    Gate(12, "optimized_stress", True, g_optimized_stress),
    Gate(13, "profiling", False, g_profiling),
    Gate(14, "checkpoint_roundtrip", True, g_checkpoint_roundtrip),
    Gate(15, "verdict", False, g_verdict),
)
assert [g.n for g in GATES] == list(range(1, 16))


# ==================================================================================================================
# runner
# ==================================================================================================================
def _atomic_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, default=str)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def plan_digest(ctx: Context) -> str:
    return hashlib.sha256(json.dumps({"request": ctx.request, "mode": ctx.mode, "commit": ctx.repo_commit,
                                      "fallback": ctx.allow_a10g_fallback, "rehearsal": ctx.rehearsal,
                                      "simulation": ctx.simulation},
                                     sort_keys=True).encode()).hexdigest()


def run(ctx: Context, state_path: Optional[os.PathLike] = None, stop_after: int = 15) -> Dict[str, Any]:
    """Run gates 1..stop_after in order. Persisted state lets a re-run skip passed driver-only/CPU gates 1-8 of the
    same plan; gates 9-14 hold the loaded model and are re-run together when any of them did not pass."""
    state_path = Path(state_path or Path(ctx.ckpt_dest) / "gpu_readiness_state.json")
    digest = plan_digest(ctx)
    prev, prev_fp = {}, None
    if state_path.exists():
        try:
            old = json.loads(state_path.read_text())
            if old.get("plan_digest") == digest:
                prev, prev_fp = old.get("gates", {}), old.get("fingerprint")
        except (OSError, json.JSONDecodeError):
            prev = {}
    gates: Dict[str, Dict[str, Any]] = {}
    state = {"plan_digest": digest, "started_unix": time.time(), "rehearsal": ctx.rehearsal, "gates": gates,
             "repo_commit": ctx.repo_commit, "request": ctx.request, "mode": ctx.mode}
    stopped: Optional[str] = None
    auth_problems: Optional[List[str]] = None
    for g in GATES:
        key = str(g.n)
        if g.n > stop_after:
            gates[key] = {"name": g.name, "status": SKIPPED, "reason": f"stop_after={stop_after}"}
            continue
        if stopped:
            gates[key] = {"name": g.name, "status": SKIPPED, "reason": stopped}
            continue
        if g.n == 15:
            break
        # reuse: only gates 3-8 (no loaded model), only for the same plan AND the same hardware fingerprint;
        # 1-2 always re-run (they rebuild the facts and the profile decision), 9-14 hold the model in this process
        reusable = (3 <= g.n < STATEFUL_FROM and prev.get(key, {}).get("status") == PASS and not ctx.rehearsal
                    and prev_fp is not None and prev_fp == state.get("fingerprint"))
        if reusable:
            gates[key] = dict(prev[key], reused=True)
            continue
        if g.gpu and not (ctx.rehearsal and g.rehearse):
            if ctx.rehearsal:
                gates[key] = {"name": g.name, "status": REHEARSAL, "gpu": True}
                continue
            if auth_problems is None:
                auth_problems = check_authorization(ctx.authorization, platform=ctx.decision.get("platform", "?"),
                                                    repo_commit=ctx.repo_commit)
            if auth_problems:
                gates[key] = {"name": g.name, "status": BLOCKED, "gpu": True, "problems": auth_problems}
                stopped = f"gate {g.n} not authorized"
                _atomic_json(state_path, state)
                continue
        t = time.perf_counter()
        try:
            res = g.fn(ctx) or {}
            status = res.pop("status", PASS) if isinstance(res, dict) else PASS
            gates[key] = {"name": g.name, "status": status, "gpu": g.gpu, "seconds": time.perf_counter() - t,
                          "result": res}
            if g.n == 1:
                state["fingerprint"] = ctx.fingerprint()
        except Exception as e:  # noqa: BLE001
            gates[key] = {"name": g.name, "status": FAIL, "gpu": g.gpu, "seconds": time.perf_counter() - t,
                          "error": f"{type(e).__name__}: {e}"[:1000],
                          "traceback": traceback.format_exc(limit=6)[-3000:]}
            stopped = f"gate {g.n} ({g.name}) failed"
        _atomic_json(state_path, state)
    statuses = {int(k): v["status"] for k, v in gates.items() if k != "15"}
    if ctx.rehearsal:
        verdict = "REHEARSAL_ONLY"
    elif any(s == FAIL for s in statuses.values()):
        verdict = "FAIL"
    elif any(s in (BLOCKED, SKIPPED) for s in statuses.values()):
        verdict = "BLOCKED"
    elif all(s in OK_STATES for s in statuses.values()) and len(statuses) == 14:
        verdict = "SIMULATED_READY" if ctx.simulation else "READY"
    else:
        verdict = "INCOMPLETE"
    if verdict in ("READY", "SIMULATED_READY"):
        ready_for = [ctx.profile["profile"]]
        if gates["12"]["status"] == PASS:
            ready_for.append("rtx6000_optimized")
        ready = {"ready_profiles": ready_for, "full_training_needs": "fresh stress receipt (written by gate 11/12)"}
    else:
        ready = {"ready_profiles": []}
    first_bad = next((f"{k}:{gates[str(k)]['name']}:{s}" for k, s in sorted(statuses.items())
                      if s not in OK_STATES and s != REHEARSAL), None)
    gates["15"] = {"name": "verdict", "status": PASS if verdict in ("READY", "SIMULATED_READY") else verdict,
                   "result": ready}
    state.update(verdict=verdict, first_unpassed_gate=first_bad, finished_unix=time.time(), **ready,
                 measured=ctx.measured)
    _atomic_json(state_path, state)
    return state
