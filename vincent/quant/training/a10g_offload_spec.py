"""Locked spec of the owner-validated A10G full Qwen3-32B rank-64 QLoRA disk-offload architecture (V2-V5).

What was validated (owner-run, 2026-12-09, runs/gpu_smoke/quant_32b_a10_v5_all_20261209.json): pinned Qwen3-32B
revision 9216db57..., NF4 base with BF16 compute, all-linear LoRA rank 64 / alpha 128 on 448 target modules
(536,870,912 trainable FP32 parameters), FP32 copies of the frozen endpoints (embed_tokens, lm_head; 1,555,824,640
parameters) on local disk written in bounded 2 MiB chunks with SHA-256 readback and mapped privately, frozen-endpoint
forward on CPU, per-parameter gradient offload to CPU, CPU AdamW, micro-batch 1, sequence limit 1024, 0.90 VRAM guard.
Peak training reserved 19.225 GiB on a 22.06 GiB A10G.

The V5 notebook is committed as notebooks/vincent_quant_32b_a10_v5_all_remaining.ipynb and its offload code path is
vincent.quant.training.v5_offload (V5 functions verbatim). This module records the architecture as data and refuses run
configs that deviate from it; it does not implement the offload.

  LOCKED / LOCKED_SHA256      the locked architecture (must equal `locked` in configs/quant_a10g_32b_rank64.yaml)
  load_spec(path)             read the YAML, refuse if its `locked` section drifted from LOCKED
  expected_lora_parameters    trainable count recomputed from the architecture dims (536,870,912 for rank 64)
  default_run_config()        a run config = exact locked copy + tunable quality knobs (lr, schedule, dropout, ...)
  validate_run_config(cfg)    REFUSES (SpecViolation) any rank/alpha/target/precision/offload/guard/batch change,
                              missing locked field, unknown locked override, or shadowing key in the training section
  validate_peft_model(model)  counts LoRA target modules and trainable params of a live PEFT model against the spec
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

ROOT = Path(__file__).resolve().parents[3]
SPEC_YAML = ROOT / "configs" / "quant_a10g_32b_rank64.yaml"
SPEC_VERSION = "a10g_32b_rank64_disk_offload_v5"
MiB = 2 ** 20
GiB = 2 ** 30

LOCKED: Dict[str, Any] = {
    "base_model": "Qwen/Qwen3-32B",
    "revision": "9216db5781bf21249d130ec9da846c4624c16137",
    "logical_parameters": 32762123264,
    "quantized_logical_parameters": 31205621760,
    "architecture": {"layers": 64, "hidden": 5120, "intermediate": 25600, "heads": 64, "kv_heads": 8, "head_dim": 128,
                     "vocab": 151936},
    "quantization": {"method": "bitsandbytes_4bit", "quant_type": "nf4", "double_quant": True,
                     "compute_dtype": "bfloat16", "base_dtype": "bfloat16"},
    "attn_implementation": "sdpa",
    "gradient_checkpointing": True,
    "lora": {"rank": 64, "alpha": 128, "target_modules": "all-linear", "target_count": 448,
             "trainable_parameters": 536870912, "adapter_dtype": "float32"},
    "offload": {"frozen_endpoints": ["embed_tokens", "lm_head"], "frozen_endpoint_parameters": 1555824640,
                "endpoint_storage": "disk_fp32", "endpoint_file_bytes": 3111649280,
                "endpoint_write_chunk_bytes": 2 * MiB, "endpoint_mapping": "mmap_private",
                "endpoint_forward_device": "cpu", "gradient_offload": "per_parameter_cpu", "optimizer": "adamw",
                "optimizer_device": "cpu", "optimizer_state_dtype": "float32"},
    "memory_guards": {"vram_stop_fraction": 0.90, "host_inactive_file_cache_credit": 0.50,
                      "host_reserve_bytes": 512 * MiB},
    "batching": {"micro_batch": 1},
    "sequence_limit_validated": 1024,
}

# Fields where a STRICTER value is allowed (it cannot make the validated run use more memory or less precision).
# Anything else must be exactly equal.
_STRICTER_OK = {
    ("memory_guards", "vram_stop_fraction"): "le",            # a lower stop fraction stops earlier
    ("memory_guards", "host_reserve_bytes"): "ge",            # a larger reserve stops earlier
    ("memory_guards", "host_inactive_file_cache_credit"): "le",
    ("offload", "endpoint_write_chunk_bytes"): "le",          # smaller bounded writes still bounded
}
# Keys that must never appear in the free `training` section (they would shadow / override locked fields).
_SHADOW = {"r", "rank", "lora_r", "lora_rank", "alpha", "lora_alpha", "target_modules", "lora_targets", "targets",
           "target_count", "quantization", "quant_type", "load_in_4bit", "load_in_8bit", "bnb_4bit_quant_type",
           "compute_dtype", "dtype", "torch_dtype", "precision", "optimizer", "optim", "optimizer_device",
           "offload", "device_map", "micro_batch", "per_device_train_batch_size", "base_model", "model", "revision",
           "gradient_checkpointing", "attn_implementation", "vram_stop_fraction", "adapter_dtype"}
LONG_CONTEXT_LADDER = (1024, 2048, 4096)

TUNABLE_DEFAULTS: Dict[str, Any] = {
    "lr": 2e-5, "lr_grid": [1e-5, 2e-5, 5e-5], "warmup_fraction": 0.1, "min_lr_fraction": 0.1, "weight_decay": 0.01,
    "lora_dropout": 0.05, "grad_clip": 1.0, "accumulation": 1, "max_steps": 200, "eval_every": 8, "patience": 3,
    "min_delta": 0.002, "keep_last": 2, "seed": 8401, "seq_len": 1024, "long_context_validation": False,
    "curriculum": {"buckets": 3, "replay_fraction": 0.25}, "assistant_only_loss": True,
    "small_data": {"refuse_ratio": 1e-4, "warn_ratio": 1e-3, "allow_feasibility_only": False},
}


class SpecViolation(ValueError):
    def __init__(self, violations: List[str]):
        self.violations = list(violations)
        super().__init__("run config refused, deviates from the validated A10G 32B architecture: "
                         + "; ".join(self.violations))


class SpecDrift(RuntimeError):
    pass


def _canonical(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


def sha256_json(obj: Any) -> str:
    return hashlib.sha256(_canonical(obj).encode()).hexdigest()


LOCKED_SHA256 = sha256_json(LOCKED)


def expected_lora_parameters(arch: Dict[str, int], rank: int, modules: Iterable[str] = ("q", "k", "v", "o", "gate",
                                                                                         "up", "down")) -> int:
    """LoRA A (r x in) + B (out x r) per target, summed over layers. Qwen3-32B rank 64 -> 536,870,912."""
    h, i, q, kv = arch["hidden"], arch["intermediate"], arch["heads"] * arch["head_dim"], arch["kv_heads"] * arch["head_dim"]
    shapes = {"q": (h, q), "k": (h, kv), "v": (h, kv), "o": (q, h), "gate": (h, i), "up": (h, i), "down": (i, h)}
    return arch["layers"] * sum(rank * (a + b) for a, b in (shapes[m] for m in modules))


def load_spec(path: Path | str = SPEC_YAML) -> Dict[str, Any]:
    import yaml
    data = yaml.safe_load(Path(path).read_text())
    if data.get("spec_version") != SPEC_VERSION:
        raise SpecDrift(f"{path}: spec_version {data.get('spec_version')!r} != {SPEC_VERSION!r}")
    if sha256_json(data.get("locked")) != LOCKED_SHA256:
        diffs = _diff(LOCKED, data.get("locked") or {}, ())
        raise SpecDrift(f"{path}: locked section drifted from a10g_offload_spec.LOCKED: {diffs[:6]}")
    return data


def default_run_config(**tunable: Any) -> Dict[str, Any]:
    unknown = set(tunable) - set(TUNABLE_DEFAULTS)
    if unknown:
        raise KeyError(f"unknown tunable keys {sorted(unknown)}")
    training = copy.deepcopy(TUNABLE_DEFAULTS)
    training.update(copy.deepcopy(tunable))
    return {"spec_version": SPEC_VERSION, "locked": copy.deepcopy(LOCKED), "training": training}


def _diff(ref: Any, got: Any, path: tuple) -> List[str]:
    out: List[str] = []
    if isinstance(ref, dict):
        if not isinstance(got, dict):
            return [f"{'.'.join(path) or 'locked'}: expected a mapping, found {type(got).__name__}"]
        for k, v in ref.items():
            if k not in got:
                out.append(f"{'.'.join(path + (k,))}: missing (no implicit default for a locked field)")
            else:
                out += _diff(v, got[k], path + (k,))
        for k in got:
            if k not in ref:
                out.append(f"{'.'.join(path + (k,))}: unknown locked override")
        return out
    mode = _STRICTER_OK.get(path)
    if mode and isinstance(got, (int, float)) and not isinstance(got, bool):
        ok = got <= ref if mode == "le" else got >= ref
        if mode == "le" and path[-1] == "endpoint_write_chunk_bytes":
            ok = ok and got > 0
        if mode == "le" and path[-1] == "vram_stop_fraction":
            ok = ok and got >= 0.5
        if not ok:
            out.append(f"{'.'.join(path)}: {got!r} is looser than the validated {ref!r}")
        return out
    if type(got) is not type(ref) or got != ref:
        out.append(f"{'.'.join(path)}: {got!r} != validated {ref!r}")
    return out


def _shadow_keys(obj: Any, path: str = "training") -> List[str]:
    out = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if str(k).lower() in _SHADOW:
                out.append(f"{path}.{k}: shadows a locked field (set it only in `locked`)")
            out += _shadow_keys(v, f"{path}.{k}")
    return out


def validate_run_config(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Raise SpecViolation listing every deviation; return {"ok": True, "spec_sha256", "warnings"} otherwise."""
    v: List[str] = []
    warn: List[str] = []
    if cfg.get("spec_version") != SPEC_VERSION:
        v.append(f"spec_version {cfg.get('spec_version')!r} != {SPEC_VERSION!r}")
    v += _diff(LOCKED, cfg.get("locked"), ())
    lk = cfg.get("locked") or {}
    lora, arch = lk.get("lora") or {}, lk.get("architecture") or {}
    try:   # internal consistency: the declared trainable count must follow from the declared dims and rank
        if expected_lora_parameters(arch, lora["rank"]) != lora["trainable_parameters"]:
            v.append("locked.lora.trainable_parameters inconsistent with architecture dims and rank")
        if arch["layers"] * 7 != lora["target_count"]:
            v.append("locked.lora.target_count != 7 x layers (all-linear)")
    except (KeyError, TypeError):
        pass
    tr = cfg.get("training")
    if not isinstance(tr, dict):
        v.append("training: missing")
        tr = {}
    v += _shadow_keys(tr)
    seq = tr.get("seq_len", 1024)
    if not isinstance(seq, int) or seq < LOCKED["sequence_limit_validated"]:
        v.append(f"training.seq_len {seq!r} below the validated limit {LOCKED['sequence_limit_validated']} "
                 "(no silent context reduction; drop or report over-long rows instead)")
    elif seq > LOCKED["sequence_limit_validated"]:
        if not tr.get("long_context_validation"):
            v.append(f"training.seq_len {seq} > validated 1024 requires long_context_validation: true "
                     "(see vincent.quant.training.long_context)")
        elif seq not in LONG_CONTEXT_LADDER:
            v.append(f"training.seq_len {seq} not on the long-context ladder {LONG_CONTEXT_LADDER}")
        else:
            warn.append(f"seq_len {seq} is UNVALIDATED on A10G; memory projection is an estimate only")
    lr = tr.get("lr")
    if not isinstance(lr, (int, float)) or not 0 < lr <= 1e-3:
        v.append(f"training.lr {lr!r} must be in (0, 1e-3]")
    elif lr >= 1e-4:
        warn.append(f"lr {lr} >= 1e-4: V5 used 1e-4 constant and holdout loss worsened 0.097 -> 0.254")
    if not 0 <= float(tr.get("lora_dropout", 0)) <= 0.3:
        v.append("training.lora_dropout must be in [0, 0.3]")
    elif float(tr.get("lora_dropout", 0)) > 0:
        warn.append("lora_dropout > 0 adds a small activation cost that was not measured on A10G (V5 used 0.0)")
    if not 0 <= float(tr.get("weight_decay", 0)) <= 0.1:
        v.append("training.weight_decay must be in [0, 0.1]")
    acc = tr.get("accumulation", 1)
    if not isinstance(acc, int) or acc < 1:
        v.append("training.accumulation must be an integer >= 1")
    elif acc > 1:
        warn.append("accumulation > 1: the V5 per-parameter CPU gradient offload must accumulate across micro-steps; "
                    "V5 validated accumulation 1 only")
    if (tr.get("small_data") or {}).get("allow_feasibility_only"):
        warn.append("small-data guard overridden: results are feasibility only, not a quality claim")
    if v:
        raise SpecViolation(v)
    return {"ok": True, "spec_version": SPEC_VERSION, "spec_sha256": LOCKED_SHA256, "warnings": warn}


# ------------------------------------------------------------------ live model checks
LORA_MODULE_SUFFIXES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def count_lora_targets(model) -> Dict[str, int]:
    names = {n.rsplit(".lora_A", 1)[0] for n, _ in model.named_parameters() if ".lora_A" in n}
    per = {s: sum(1 for n in names if n.endswith(s)) for s in LORA_MODULE_SUFFIXES}
    return {"targets": len(names), "per_module": per,
            "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad)}


def validate_peft_model(model, arch: Optional[Dict[str, int]] = None, rank: Optional[int] = None,
                        alpha: Optional[int] = None) -> Dict[str, Any]:
    """Check a live PEFT model: every linear projection of every layer targeted, rank/alpha as locked, trainable
    count equals the formula. Defaults are the locked 32B values; tests pass the tiny model's dims."""
    arch = arch or LOCKED["architecture"]
    rank = LOCKED["lora"]["rank"] if rank is None else rank
    alpha = LOCKED["lora"]["alpha"] if alpha is None else alpha
    c = count_lora_targets(model)
    v = []
    if c["targets"] != 7 * arch["layers"] or any(n != arch["layers"] for n in c["per_module"].values()):
        v.append(f"LoRA targets {c['targets']} {c['per_module']} != all-linear 7 x {arch['layers']}")
    exp = expected_lora_parameters(arch, rank)
    if c["trainable_parameters"] != exp:
        v.append(f"trainable parameters {c['trainable_parameters']} != expected {exp}")
    pc = getattr(model, "peft_config", {}).get("default") if hasattr(model, "peft_config") else None
    if pc is not None and (pc.r != rank or pc.lora_alpha != alpha):
        v.append(f"peft r/alpha {pc.r}/{pc.lora_alpha} != locked {rank}/{alpha}")
    if v:
        raise SpecViolation(v)
    return c


def checkpoint_sizes(trainable: int = LOCKED["lora"]["trainable_parameters"]) -> Dict[str, Any]:
    """Bytes of the persistent artifacts (FP32 adapter; CPU AdamW m + v in FP32)."""
    adapter = 4 * trainable
    opt = 8 * trainable
    return {"adapter_fp32_bytes": adapter, "adapter_gib": round(adapter / GiB, 3),
            "optimizer_state_bytes": opt, "optimizer_state_gib": round(opt / GiB, 3),
            "note": "adapter ~2.15 GB (V5 measured 2,147,605,960 B incl. header); AdamW exp_avg + exp_avg_sq ~4.29 GB"}
