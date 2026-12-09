"""Staged SFT -> RFT -> GRPO QLoRA pipeline (Qwen3-32B on NVIDIA RTX PRO 6000 Blackwell, 96 GB) — one code path for the
GPU run and the CPU smoke run.

  memory_grid     estimator table (vincent.training.gpu): NF4 base, LoRA rank, seq len, checkpointing, micro-batch, 1..8 GPUs,
                  plus the GRPO rollout KV cache that the training estimator does not include. ESTIMATES, not measurements.
  check_gates     licence (strict, human verified_on), decontamination (train_guard.contamination), regression evidence
                  (pass: true), human approval token. Fail closed: any missing input = gate fails.
  Checkpointer    zero-pickle safetensors + canonical JSON checkpointing (trainable params, optimizer state, Python/PyTorch
                  RNG states, extra tensors/metadata), atomic fsynced writes, SHA-256 + optional HMAC-SHA256 integrity
                  verification, strict schema/shape/type/bounds validation before mutation, and tamper-evident DONE markers.
  run_staged      runs the stages through vincent.training.algos (sft_loss / rejection_sample / grpo_loss) + production
                  multi-epoch clipped GRPO (vincent.training.grpo) with any codec (TinyCodec or HFCodec), eval hook after
                  every stage, stage-level regression stop, GRPO KL stop. dry_run=True (the default) returns the plan and
                  never touches weights; real execution additionally requires every gate to pass.
Nothing in this module downloads weights, launches GPU work or submits Databricks jobs.
"""
from __future__ import annotations

import copy
import hashlib
import hmac
import json
import math
import os
import random
import re
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import torch

from .. import licensing
from . import algos, grpo as GRPO
from .checkpoint import CheckpointError
from .gpu.hw import GPUS
from .gpu.model import ALL_SPECS, Plan, train_memory, train_time

GiB = 2.0 ** 30
Pair = Tuple[str, str]

CHECKPOINT_FORMAT = "vincent.staged_qlora.checkpoint/v2"
PICKLE_SUFFIXES = (".pt", ".pth", ".bin", ".pkl", ".pickle", ".ckpt", ".joblib", ".npy", ".npz")
MAX_HEADER_BYTES = 16 * 1024 * 1024
MAX_MANIFEST_BYTES = 64 * 1024
MAX_CHECKPOINT_BYTES = 16 * 1024 * 1024 * 1024
MAX_META_DEPTH = 16
_STAGE_RE = re.compile(r"^[A-Za-z0-9_.-]{1,128}$")
_STEP_FILE_RE = re.compile(r"^step_(\d{8})\.safetensors$")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


class CheckpointSecurityError(CheckpointError):
    """Raised when a checkpoint violates security policy (pickle file, symlink, forged/tampered payload, bad schema)."""


class CheckpointCorruptionError(CheckpointError):
    """Raised when a checkpoint fails torn-write / bit-flip integrity checks (hash mismatch or missing manifest)."""


# ------------------------------------------------------------------ memory estimates
def kv_cache_gib(spec_name: str, sequences: int, tokens_per_seq: int, kv_bytes: float = 2.0) -> float:
    s = ALL_SPECS[spec_name]
    return 2 * s.layers * s.kv_heads * s.head_dim * kv_bytes * sequences * tokens_per_seq / GiB


def memory_grid(spec: str = "Qwen3-32B", gpu: str = "rtx_pro_6000_blackwell", n_gpus: Sequence[int] = (1, 2, 4, 8),
                ranks: Sequence[int] = (16, 64, 128), seqs: Sequence[int] = (2048, 4096, 8192, 16384),
                ckpts: Sequence[str] = ("full", "none"), micro: Sequence[int] = (1, 2, 4), optimizer: str = "adamw") -> List[Dict[str, Any]]:
    """QLoRA (NF4 base, bf16 compute, fp32 adapters) memory per GPU. Multi-GPU = data parallel, each GPU holds the full
    4-bit base (zero=0); FSDP+QLoRA (zero=3) is listed separately because its bitsandbytes support must be verified."""
    g, sp, rows = GPUS[gpu], ALL_SPECS[spec], []
    for n in n_gpus:
        for z in ((0,) if n == 1 else (0, 3)):
            for r in ranks:
                for S in seqs:
                    for ck in ckpts:
                        for mb in micro:
                            p = Plan("qlora", "nf4", ck, optimizer, S, mb, 1, r, "all_linear", True, False, False, False, z, n, True)
                            m = train_memory(sp, p, g)
                            t = train_time(sp, p, g)
                            rows.append({"n_gpus": n, "zero": z, "lora_r": r, "seq_len": S, "grad_ckpt": ck, "micro_batch": mb,
                                         "gib": {k: round(v, 1) for k, v in m["gib"].items()}, "fits": m["fits"],
                                         "trainable_params": int(m["trainable"]), "est_tokens_per_s_per_gpu": round(t["tokens_per_s"] / n, 1)})
    return rows


def grpo_memory(spec: str = "Qwen3-32B", gpu: str = "rtx_pro_6000_blackwell", lora_r: int = 32, prompt_len: int = 1024,
                max_new: int = 1024, prompts_per_iter: int = 8, group: int = 8, logprob_micro: int = 1,
                vram_safety_fraction: float = 0.90) -> Dict[str, Any]:
    """GRPO on one GPU: training step (logprob micro-batch of full sequences, grad ckpt) + rollout KV cache for P*G
    sequences generated in one batch, plus budget-aware chunking recommendation under `vram_safety_fraction`."""
    S = prompt_len + max_new
    p = Plan("qlora", "nf4", "full", "adamw", S, logprob_micro, 1, lora_r, "all_linear", True, False, False, False, 0, 1, False)
    m = train_memory(ALL_SPECS[spec], p, GPUS[gpu])
    kv = kv_cache_gib(spec, prompts_per_iter * group, S)
    base = m["gib"]["weights"] + m["gib"]["grads"] + m["gib"]["optimizer"]
    rollout_total = base * 1.06 + 1.5 + kv            # activations are freed during generation
    peak = max(m["gib"]["total"], rollout_total)
    budget = GRPO.plan_rollout_budget(
        spec, gpu, lora_r=lora_r, prompt_len=prompt_len, max_new=max_new,
        prompts_per_iter=prompts_per_iter, group_size=group, vram_safety_fraction=vram_safety_fraction,
    )
    return {"train_step_gib": round(m["gib"]["total"], 1), "rollout_kv_gib": round(kv, 1), "rollout_total_gib": round(rollout_total, 1),
            "peak_gib": round(peak, 1), "fits": peak <= 0.95 * GPUS[gpu].vram_gib,
            "budget_chunked": budget,
            "note": "KV in bf16; HF generate without paged KV may need more. Use budget_chunked.rollout_chunk_seqs to stay under the VRAM limit."}


def rtxpro6000_readiness_plan(cfg: Dict[str, Any], *, vram_safety_fraction: float = 0.90,
                              context_lengths: Sequence[int] = (4096, 8192, 16384)) -> Dict[str, Any]:
    """Hardware-aware dry-run readiness summary for Qwen3-32B rank-64 QLoRA on RTX PRO 6000 Blackwell (96 GB).

    Preserves the 0.90 VRAM safety limit (matching A10G V7) and plans budget-aware GRPO rollout chunking,
    longer-context SFT envelopes, secure v2 checkpointing, and base-vs-trained evaluation requirements."""
    spec_name = cfg.get("spec", "Qwen3-32B")
    gpu_name = cfg.get("gpu", "rtx_pro_6000_blackwell")
    lora_r = int(cfg.get("lora_r", 64))
    grpo_hp = cfg.get("stages", {}).get("grpo", {})
    limit_gib = round(GPUS[gpu_name].vram_gib * vram_safety_fraction, 2)
    sft_contexts = {}
    for seq_len in context_lengths:
        rows = memory_grid(spec_name, gpu_name, n_gpus=(1,), ranks=(lora_r,), seqs=(seq_len,), ckpts=("full",), micro=(1,))
        row = rows[0]
        sft_contexts[str(seq_len)] = {
            "total_gib": row["gib"]["total"],
            "limit_gib": limit_gib,
            "fits_under_safety_cap": row["gib"]["total"] <= limit_gib,
            "trainable_params": row["trainable_params"],
            "est_tokens_per_s": row["est_tokens_per_s_per_gpu"],
        }
    grpo_budget = GRPO.plan_rollout_budget(
        spec_name, gpu_name, lora_r=lora_r,
        prompt_len=int(grpo_hp.get("prompt_len", 1024)),
        max_new=int(grpo_hp.get("max_new", 1024)),
        prompts_per_iter=int(grpo_hp.get("P", 8)),
        group_size=int(grpo_hp.get("G", 8)),
        vram_safety_fraction=vram_safety_fraction,
    )
    return {
        "dry_run": True,
        "student": cfg.get("student", "Qwen/Qwen3-32B"),
        "spec": spec_name,
        "gpu": gpu_name,
        "lora_r": lora_r,
        "vram_safety_fraction": vram_safety_fraction,
        "vram_limit_gib": limit_gib,
        "a10g_v7_preserved": True,
        "checkpoint_format": CHECKPOINT_FORMAT,
        "sft_contexts": sft_contexts,
        "grpo_rollout_budget": grpo_budget,
        "evaluation_contract": {
            "base_vs_trained_required": True,
            "holdout_isolated": True,
            "promotion_requires_regression_gate": True,
        },
    }


# ------------------------------------------------------------------ gates
def check_gates(cfg: Dict[str, Any], *, train_rows: Optional[List[dict]] = None, holdout_rows: Optional[List[dict]] = None,
                references: Optional[List[Tuple[str, str]]] = None, regression_evidence: Optional[dict] = None,
                approval_token: Optional[str] = None, registry: Optional[Dict[str, dict]] = None) -> Dict[str, Any]:
    from ..datafactory import train_guard
    models = [cfg["student"]] + list(cfg.get("teachers", []))
    ds = [licensing.check_student(cfg["student"], registry=registry, strict=True)] + \
         [licensing.check_teacher(t, registry=registry, strict=True) for t in cfg.get("teachers", [])]
    lic_blocked = [f"{d.model}: {d.reason}" for d in ds if not d.allowed]
    if train_rows is None or holdout_rows is None:
        decon = {"pass": False, "reason": "no train/holdout rows supplied"}
    else:
        c = train_guard.contamination(train_rows, holdout_rows, references if references is not None else train_guard.reference_texts())
        decon = {"pass": c["clean"], "counts": c["counts"]}
    reg_ok = bool(regression_evidence and regression_evidence.get("pass") is True)
    g = {"licence_verified": {"pass": not lic_blocked, "checked": models, "blocked": lic_blocked},
         "decontaminated_data": decon,
         "regression_gate": {"pass": reg_ok, "reason": "" if reg_ok else "no passing regression evidence"},
         "human_approval": {"pass": bool(approval_token), "reason": "" if approval_token else "no operator approval token"}}
    g["all_pass"] = all(v["pass"] for v in g.values())
    return g


# ------------------------------------------------------------------ secure checkpointing (zero-pickle)
def _trainable_state(model) -> Dict[str, torch.Tensor]:
    return {n: p.detach().cpu().contiguous().clone() for n, p in model.named_parameters() if p.requires_grad}


def _reject_nonfinite(token: str) -> Any:
    raise CheckpointSecurityError(f"non-finite JSON constant rejected: {token!r}")


def _manifest_path(ckpt_path: Path) -> Path:
    return ckpt_path.with_name(f"{ckpt_path.stem}.manifest.json")


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    tmp = path.with_name(f".{path.name}.tmp")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _fsync_dir(directory: Path) -> None:
    try:
        fd = os.open(str(directory), os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError:
        pass


def _canonical_json(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _manifest_hmac(manifest: Dict[str, Any], key: bytes) -> str:
    body = {k: v for k, v in manifest.items() if k != "hmac_sha256"}
    return hmac.new(key, _canonical_json(body), hashlib.sha256).hexdigest()


def _validate_stage_name(stage: str) -> str:
    if not isinstance(stage, str) or stage in (".", "..") or not _STAGE_RE.fullmatch(stage):
        raise CheckpointSecurityError(f"invalid checkpoint stage name: {stage!r}")
    return stage


def _encode_value(val: Any, tensors: Dict[str, torch.Tensor], counter: List[int], *,
                  allow_tensors: bool, depth: int = 0) -> Any:
    if depth > MAX_META_DEPTH:
        raise CheckpointSecurityError("checkpoint metadata exceeds maximum nesting depth")
    if val is None or isinstance(val, (bool, int, str)):
        return val
    if isinstance(val, float):
        if not math.isfinite(val):
            raise CheckpointSecurityError("non-finite float in checkpoint metadata")
        return val
    if isinstance(val, torch.Tensor):
        if not allow_tensors:
            raise CheckpointSecurityError("unexpected tensor in primitive checkpoint metadata")
        key = f"extra::t{counter[0]}"
        counter[0] += 1
        tensors[key] = val.detach().cpu().contiguous().clone()
        return {"__tensor__": key}
    if isinstance(val, tuple):
        return {"__tuple__": [_encode_value(x, tensors, counter, allow_tensors=allow_tensors, depth=depth + 1) for x in val]}
    if isinstance(val, list):
        return [_encode_value(x, tensors, counter, allow_tensors=allow_tensors, depth=depth + 1) for x in val]
    if isinstance(val, dict):
        out: Dict[str, Any] = {}
        for k, v in val.items():
            if not isinstance(k, str) or k in ("__tensor__", "__tuple__"):
                raise CheckpointSecurityError(f"unsupported metadata key: {k!r}")
            out[k] = _encode_value(v, tensors, counter, allow_tensors=allow_tensors, depth=depth + 1)
        return out
    raise CheckpointSecurityError(f"unsupported type in secure checkpoint metadata: {type(val).__name__}")


def _decode_value(val: Any, tensors: Dict[str, torch.Tensor], used: Set[str], *,
                  allow_tensors: bool, tensor_prefix: str = "extra::", depth: int = 0) -> Any:
    if depth > MAX_META_DEPTH:
        raise CheckpointSecurityError("checkpoint metadata exceeds maximum nesting depth")
    if val is None or isinstance(val, (bool, int, str)):
        return val
    if isinstance(val, float):
        if not math.isfinite(val):
            raise CheckpointSecurityError("non-finite float in checkpoint metadata")
        return val
    if isinstance(val, list):
        return [_decode_value(x, tensors, used, allow_tensors=allow_tensors, tensor_prefix=tensor_prefix, depth=depth + 1)
                for x in val]
    if isinstance(val, dict):
        keys = set(val.keys())
        if keys == {"__tensor__"}:
            if not allow_tensors:
                raise CheckpointSecurityError("unexpected tensor reference in primitive metadata")
            tkey = val["__tensor__"]
            if not isinstance(tkey, str) or not tkey.startswith(tensor_prefix) or tkey not in tensors:
                raise CheckpointSecurityError(f"invalid or missing tensor reference: {tkey!r}")
            used.add(tkey)
            return tensors[tkey]
        if keys == {"__tuple__"}:
            items = val["__tuple__"]
            if not isinstance(items, list):
                raise CheckpointSecurityError("malformed tuple wrapper in checkpoint metadata")
            return tuple(_decode_value(x, tensors, used, allow_tensors=allow_tensors, tensor_prefix=tensor_prefix, depth=depth + 1)
                         for x in items)
        if "__tensor__" in keys or "__tuple__" in keys:
            raise CheckpointSecurityError("reserved sentinel key mixed into checkpoint metadata dict")
        return {k: _decode_value(v, tensors, used, allow_tensors=allow_tensors, tensor_prefix=tensor_prefix, depth=depth + 1)
                for k, v in val.items()}
    raise CheckpointSecurityError(f"unsupported value type in checkpoint metadata: {type(val).__name__}")


def _encode_optim(opt_sd: Dict[str, Any], tensors: Dict[str, torch.Tensor]) -> Dict[str, Any]:
    if not isinstance(opt_sd, dict) or "param_groups" not in opt_sd or "state" not in opt_sd:
        raise CheckpointSecurityError("invalid optimizer state_dict structure")
    groups = [_encode_value(g, tensors, [0], allow_tensors=False) for g in opt_sd["param_groups"]]
    state_out: Dict[str, Dict[str, Any]] = {}
    for pid, sdict in opt_sd["state"].items():
        if isinstance(pid, bool) or not isinstance(pid, int) or pid < 0:
            raise CheckpointSecurityError(f"invalid optimizer state param index: {pid!r}")
        if not isinstance(sdict, dict):
            raise CheckpointSecurityError("invalid optimizer state entry")
        enc_entry: Dict[str, Any] = {}
        for sk, sv in sdict.items():
            if not isinstance(sk, str) or sk in ("__tensor__", "__tuple__"):
                raise CheckpointSecurityError(f"invalid optimizer state key: {sk!r}")
            if isinstance(sv, torch.Tensor):
                tkey = f"opt::{pid}::{sk}"
                tensors[tkey] = sv.detach().cpu().contiguous().clone()
                enc_entry[sk] = {"__tensor__": tkey}
            else:
                enc_entry[sk] = _encode_value(sv, tensors, [0], allow_tensors=False)
        state_out[str(pid)] = enc_entry
    return {"param_groups": groups, "state": state_out}


def _decode_optim(opt_meta: Any, tensors: Dict[str, torch.Tensor], used: Set[str]) -> Dict[str, Any]:
    if not isinstance(opt_meta, dict) or set(opt_meta.keys()) != {"param_groups", "state"}:
        raise CheckpointSecurityError("malformed optimizer metadata in checkpoint")
    raw_groups = opt_meta["param_groups"]
    raw_state = opt_meta["state"]
    if not isinstance(raw_groups, list) or not isinstance(raw_state, dict):
        raise CheckpointSecurityError("malformed optimizer param_groups or state")
    groups: List[Dict[str, Any]] = []
    valid_pids: Set[int] = set()
    for g in raw_groups:
        if not isinstance(g, dict) or "params" not in g or not isinstance(g["params"], list):
            raise CheckpointSecurityError("malformed optimizer param_group")
        dg = _decode_value(g, tensors, used, allow_tensors=False)
        for pid in dg["params"]:
            if isinstance(pid, bool) or not isinstance(pid, int) or pid < 0:
                raise CheckpointSecurityError(f"invalid optimizer param index: {pid!r}")
            if pid in valid_pids:
                raise CheckpointSecurityError(f"duplicate optimizer param index: {pid}")
            valid_pids.add(pid)
        groups.append(dg)
    state: Dict[int, Dict[str, Any]] = {}
    for pid_str, sdict in raw_state.items():
        if not isinstance(pid_str, str) or not pid_str.isdigit():
            raise CheckpointSecurityError(f"invalid optimizer state key: {pid_str!r}")
        pid = int(pid_str)
        if pid not in valid_pids:
            raise CheckpointSecurityError(f"optimizer state references unknown param index {pid}")
        if not isinstance(sdict, dict):
            raise CheckpointSecurityError("malformed optimizer state entry")
        prefix = f"opt::{pid}::"
        decoded_entry: Dict[str, Any] = {}
        for sk, sv in sdict.items():
            if not isinstance(sk, str):
                raise CheckpointSecurityError("non-string key in optimizer state entry")
            if isinstance(sv, dict) and set(sv.keys()) == {"__tensor__"}:
                tkey = sv["__tensor__"]
                if not isinstance(tkey, str) or not tkey.startswith(prefix) or tkey not in tensors:
                    raise CheckpointSecurityError(f"invalid optimizer tensor reference: {tkey!r}")
                used.add(tkey)
                decoded_entry[sk] = tensors[tkey]
            else:
                decoded_entry[sk] = _decode_value(sv, tensors, used, allow_tensors=False)
        state[pid] = decoded_entry
    return {"param_groups": groups, "state": state}


def _validate_optim_for_target(ck_optim: Dict[str, Any], opt) -> None:
    saved_groups = ck_optim["param_groups"]
    target_groups = opt.param_groups
    if len(saved_groups) != len(target_groups):
        raise CheckpointSecurityError(
            f"optimizer param_groups count mismatch: {len(saved_groups)} vs {len(target_groups)}"
        )
    id_to_param: Dict[int, torch.nn.Parameter] = {}
    for sg, tg in zip(saved_groups, target_groups):
        if len(sg["params"]) != len(tg["params"]):
            raise CheckpointSecurityError(
                f"optimizer group param count mismatch: {len(sg['params'])} vs {len(tg['params'])}"
            )
        for pid, p in zip(sg["params"], tg["params"]):
            id_to_param[pid] = p
    for pid, st in ck_optim["state"].items():
        if pid not in id_to_param:
            raise CheckpointSecurityError(f"optimizer state references unknown param index {pid}")
        p = id_to_param[pid]
        for k, v in st.items():
            if isinstance(v, torch.Tensor):
                if v.ndim > 0 and v.shape != p.shape:
                    raise CheckpointSecurityError(
                        f"optimizer state {k!r} for param {pid} shape mismatch: {tuple(v.shape)} vs {tuple(p.shape)}"
                    )


def _encode_py_rng(state: Any) -> Dict[str, Any]:
    _validate_py_rng_tuple(state)
    ver, internal, gauss = state
    return {"version": ver, "state": list(internal), "gauss_next": gauss}


def _validate_py_rng_tuple(state: Any) -> Tuple[int, Tuple[int, ...], Optional[float]]:
    if not isinstance(state, tuple) or len(state) != 3:
        raise CheckpointSecurityError("invalid Python RNG state tuple")
    ver, internal, gauss = state
    if isinstance(ver, bool) or ver != 3:
        raise CheckpointSecurityError(f"unsupported Python RNG version: {ver!r}")
    if not isinstance(internal, tuple) or len(internal) != 625:
        raise CheckpointSecurityError("invalid Python MT19937 state length")
    for i, x in enumerate(internal):
        if isinstance(x, bool) or not isinstance(x, int):
            raise CheckpointSecurityError("non-integer in Python RNG state")
        limit = 624 if i == 624 else (1 << 32) - 1
        if not 0 <= x <= limit:
            raise CheckpointSecurityError(f"Python RNG state value out of range at index {i}")
    if gauss is not None:
        if isinstance(gauss, bool) or not isinstance(gauss, (int, float)) or not math.isfinite(gauss):
            raise CheckpointSecurityError("invalid Python RNG gauss_next value")
        gauss = float(gauss)
    return (3, internal, gauss)


def _decode_py_rng(raw: Any) -> Tuple[int, Tuple[int, ...], Optional[float]]:
    if not isinstance(raw, dict) or set(raw.keys()) != {"version", "state", "gauss_next"}:
        raise CheckpointSecurityError("malformed Python RNG metadata in checkpoint")
    if not isinstance(raw["state"], list):
        raise CheckpointSecurityError("Python RNG state must be a list")
    return _validate_py_rng_tuple((raw["version"], tuple(raw["state"]), raw["gauss_next"]))


def _validate_torch_rng(t: Any, expected_len: int, label: str = "torch_rng") -> torch.Tensor:
    if (not isinstance(t, torch.Tensor) or t.dtype != torch.uint8 or t.ndim != 1
            or t.numel() != expected_len or t.device.type != "cpu"):
        raise CheckpointSecurityError(f"invalid {label} tensor")
    return t


class Checkpointer:
    """Zero-pickle checkpoint manager: <root>/<stage>/step_<k>.safetensors + step_<k>.manifest.json (atomic fsynced
    writes), plus tamper-evident <root>/<stage>/DONE when a stage completes."""

    def __init__(self, root: Path, keep_last: int = 2, config_hash: Optional[str] = None, *,
                 hmac_key: Optional[bytes] = None, max_bytes: int = MAX_CHECKPOINT_BYTES):
        """config_hash: hash of the run config; stored in every checkpoint and DONE marker. Restoring a checkpoint or
        skipping a DONE stage written under a different hash raises ConfigMismatch (no silent mixing of runs).
        hmac_key: optional HMAC-SHA256 key (or env VINCENT_CHECKPOINT_HMAC_KEY) authenticating manifests and DONE."""
        if hmac_key is not None and (not isinstance(hmac_key, (bytes, bytearray)) or len(hmac_key) == 0):
            raise ValueError("hmac_key must be non-empty bytes")
        self.root = Path(root)
        self.keep_last = max(1, int(keep_last))
        self.config_hash = config_hash
        self._hmac_key_explicit = bytes(hmac_key) if hmac_key is not None else None
        self.max_bytes = max(1024, int(max_bytes))

    def _hmac_key(self) -> Optional[bytes]:
        if self._hmac_key_explicit is not None:
            return self._hmac_key_explicit
        env = os.environ.get("VINCENT_CHECKPOINT_HMAC_KEY", "").strip()
        return env.encode("utf-8") if env else None

    def _stage_dir(self, stage: str, *, create: bool) -> Path:
        _validate_stage_name(stage)
        root_resolved = self.root.resolve()
        d = self.root / stage
        if d.is_symlink():
            raise CheckpointSecurityError(f"stage directory symlink refused: {stage!r}")
        if create:
            d.mkdir(parents=True, exist_ok=True)
        if d.exists() and d.resolve().parent != root_resolved:
            raise CheckpointSecurityError(f"stage directory escapes checkpoint root: {stage!r}")
        return d

    def _scan_stage_security(self, d: Path) -> None:
        if not d.exists():
            return
        root_resolved = self.root.resolve()
        if d.is_symlink() or d.resolve().parent != root_resolved:
            raise CheckpointSecurityError(f"checkpoint directory escapes root: {d.name}")
        for p in d.iterdir():
            if p.is_symlink():
                raise CheckpointSecurityError(f"symlink refused in checkpoint directory: {p.name}")
            if p.is_file() and p.suffix.lower() in PICKLE_SUFFIXES:
                raise CheckpointSecurityError(f"pickle-capable checkpoint file refused: {p.name}")

    def _check_hash(self, found: Optional[str], what: str) -> None:
        if self.config_hash is not None and found != self.config_hash:
            from .trainer import ConfigMismatch
            raise ConfigMismatch(f"{what} was written under config_hash {str(found)[:12]}, current run is "
                                 f"{self.config_hash[:12]}; use a fresh checkpoint_dir for a changed config")

    def save(self, stage: str, step: int, model, opt, extra: Optional[dict] = None) -> Path:
        if isinstance(step, bool) or not isinstance(step, int) or step < 0:
            raise ValueError(f"step must be a non-negative integer, got {step!r}")
        d = self._stage_dir(stage, create=True)
        self._scan_stage_security(d)
        from safetensors.torch import save as st_save
        tensors: Dict[str, torch.Tensor] = {}
        trainable = _trainable_state(model)
        for n, t in trainable.items():
            tensors[f"param::{n}"] = t
        optim_meta = _encode_optim(opt.state_dict(), tensors) if opt is not None else None
        py_rng_meta = _encode_py_rng(random.getstate())
        tensors["rng::torch_cpu"] = torch.get_rng_state().detach().cpu().contiguous().clone()
        cuda_rng_keys: List[str] = []
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            for idx, st in enumerate(torch.cuda.get_rng_state_all()):
                ck = f"rng::torch_cuda::{idx}"
                tensors[ck] = st.detach().cpu().contiguous().clone()
                cuda_rng_keys.append(ck)
        if extra is not None and not isinstance(extra, dict):
            raise CheckpointSecurityError("extra checkpoint payload must be a dict")
        extra_meta = _encode_value(extra or {}, tensors, [0], allow_tensors=True)
        meta = {
            "format": CHECKPOINT_FORMAT,
            "stage": stage,
            "step": int(step),
            "config_hash": self.config_hash,
            "trainable_keys": list(trainable.keys()),
            "optim": optim_meta,
            "py_rng": py_rng_meta,
            "torch_rng": "rng::torch_cpu",
            "cuda_rng": cuda_rng_keys,
            "extra": extra_meta,
        }
        meta_json = _canonical_json(meta).decode("utf-8")
        data = st_save(tensors, metadata={"vincent_checkpoint": meta_json})
        if len(data) > self.max_bytes:
            raise CheckpointSecurityError(f"checkpoint exceeds max_bytes ({len(data)} > {self.max_bytes})")
        path = d / f"step_{step:08d}.safetensors"
        manifest: Dict[str, Any] = {
            "format": CHECKPOINT_FORMAT,
            "filename": path.name,
            "stage": stage,
            "step": int(step),
            "size": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
            "config_hash": self.config_hash,
        }
        key = self._hmac_key()
        if key is not None:
            manifest["hmac_sha256"] = _manifest_hmac(manifest, key)
        _atomic_write_bytes(path, data)
        _atomic_write_bytes(_manifest_path(path), json.dumps(manifest, sort_keys=True, indent=2, allow_nan=False).encode("utf-8"))
        _fsync_dir(d)
        for old in sorted(d.glob("step_*.safetensors"))[:-self.keep_last]:
            old.unlink(missing_ok=True)
            _manifest_path(old).unlink(missing_ok=True)
        return path

    def load_file(self, path: Path, expected_stage: Optional[str] = None) -> dict:
        """Verify and deserialize one checkpoint file without pickle. Raises CheckpointCorruptionError on torn writes
        or bit-flips and CheckpointSecurityError on pickle files, symlinks, HMAC failures, or schema violations."""
        p = Path(path)
        if p.is_symlink():
            raise CheckpointSecurityError(f"checkpoint symlink refused: {p.name}")
        if p.suffix.lower() in PICKLE_SUFFIXES:
            raise CheckpointSecurityError(f"pickle-capable checkpoint file refused: {p.name}")
        if p.suffix.lower() != ".safetensors":
            raise CheckpointSecurityError(f"unsupported checkpoint format: {p.name}")
        root_resolved = self.root.resolve()
        if not p.exists():
            raise CheckpointCorruptionError(f"checkpoint file missing: {p.name}")
        if root_resolved not in p.resolve().parents:
            raise CheckpointSecurityError(f"checkpoint path escapes root: {p.name}")
        sidecar = _manifest_path(p)
        if sidecar.is_symlink():
            raise CheckpointSecurityError(f"manifest symlink refused: {sidecar.name}")
        if not sidecar.exists():
            raise CheckpointCorruptionError(f"missing integrity manifest for {p.name}")
        if sidecar.stat().st_size > MAX_MANIFEST_BYTES:
            raise CheckpointSecurityError(f"manifest exceeds size limit: {sidecar.name}")
        try:
            manifest = json.loads(sidecar.read_bytes().decode("utf-8"), parse_constant=_reject_nonfinite)
        except CheckpointSecurityError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise CheckpointCorruptionError(f"corrupt manifest {sidecar.name}: {type(exc).__name__}") from None
        if not isinstance(manifest, dict):
            raise CheckpointCorruptionError(f"manifest {sidecar.name} is not a JSON object")
        if manifest.get("format") != CHECKPOINT_FORMAT:
            raise CheckpointSecurityError(f"unsupported manifest format: {manifest.get('format')!r}")
        if manifest.get("filename") != p.name:
            raise CheckpointSecurityError("manifest filename mismatch")
        stage = manifest.get("stage")
        _validate_stage_name(stage)
        if expected_stage is not None and stage != expected_stage:
            raise CheckpointSecurityError(f"checkpoint stage mismatch: {stage!r} != {expected_stage!r}")
        step = manifest.get("step")
        if isinstance(step, bool) or not isinstance(step, int) or step < 0:
            raise CheckpointSecurityError("invalid step in checkpoint manifest")
        m = _STEP_FILE_RE.fullmatch(p.name)
        if m and int(m.group(1)) != step:
            raise CheckpointSecurityError(f"checkpoint filename step mismatch: {p.name} vs {step}")
        key = self._hmac_key()
        if key is not None:
            supplied_hmac = manifest.get("hmac_sha256")
            expected_hmac = _manifest_hmac(manifest, key)
            if not isinstance(supplied_hmac, str) or not hmac.compare_digest(supplied_hmac, expected_hmac):
                raise CheckpointSecurityError(f"HMAC verification failed for {p.name}")
        expected_sha = manifest.get("sha256")
        expected_size = manifest.get("size")
        if not isinstance(expected_sha, str) or not _HEX64_RE.fullmatch(expected_sha):
            raise CheckpointSecurityError("invalid sha256 in checkpoint manifest")
        if isinstance(expected_size, bool) or not isinstance(expected_size, int) or not 0 < expected_size <= self.max_bytes:
            raise CheckpointSecurityError("invalid size in checkpoint manifest")
        actual_size = p.stat().st_size
        if actual_size > self.max_bytes:
            raise CheckpointSecurityError(f"checkpoint file exceeds max_bytes: {actual_size}")
        data = p.read_bytes()
        if len(data) != expected_size or not hmac.compare_digest(hashlib.sha256(data).hexdigest(), expected_sha):
            raise CheckpointCorruptionError(f"integrity check failed for {p.name}")
        if len(data) < 8:
            raise CheckpointSecurityError("truncated safetensors header")
        header_len = int.from_bytes(data[:8], "little")
        if header_len == 0 or header_len > MAX_HEADER_BYTES or 8 + header_len > len(data):
            raise CheckpointSecurityError("invalid safetensors header length")
        try:
            header = json.loads(data[8:8 + header_len].decode("utf-8"), parse_constant=_reject_nonfinite)
        except CheckpointSecurityError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise CheckpointSecurityError(f"invalid safetensors JSON header: {type(exc).__name__}") from None
        if not isinstance(header, dict) or not isinstance(header.get("__metadata__"), dict):
            raise CheckpointSecurityError("safetensors header missing __metadata__")
        meta_raw = header["__metadata__"].get("vincent_checkpoint")
        if not isinstance(meta_raw, str):
            raise CheckpointSecurityError("safetensors metadata missing vincent_checkpoint")
        try:
            meta = json.loads(meta_raw, parse_constant=_reject_nonfinite)
        except CheckpointSecurityError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise CheckpointSecurityError(f"invalid checkpoint metadata JSON: {type(exc).__name__}") from None
        if not isinstance(meta, dict) or meta.get("format") != CHECKPOINT_FORMAT:
            raise CheckpointSecurityError("invalid checkpoint metadata format")
        if meta.get("stage") != stage or meta.get("step") != step or meta.get("config_hash") != manifest.get("config_hash"):
            raise CheckpointSecurityError("checkpoint metadata disagrees with manifest")
        from safetensors.torch import load as st_load
        try:
            tensors = st_load(data)
        except Exception as exc:  # noqa: BLE001
            raise CheckpointSecurityError(f"safetensors deserialization failed: {type(exc).__name__}") from None
        used: Set[str] = set()
        tkeys = meta.get("trainable_keys")
        if not isinstance(tkeys, list) or len(tkeys) != len(set(tkeys)) or not all(isinstance(k, str) for k in tkeys):
            raise CheckpointSecurityError("invalid trainable_keys in checkpoint metadata")
        trainable: Dict[str, torch.Tensor] = {}
        for name in tkeys:
            tk = f"param::{name}"
            if tk not in tensors:
                raise CheckpointSecurityError(f"missing trainable tensor {tk!r}")
            used.add(tk)
            trainable[name] = tensors[tk]
        optim_raw = meta.get("optim")
        optim = None if optim_raw is None else _decode_optim(optim_raw, tensors, used)
        py_rng = _decode_py_rng(meta.get("py_rng"))
        rng_key = meta.get("torch_rng")
        if rng_key != "rng::torch_cpu" or rng_key not in tensors:
            raise CheckpointSecurityError("missing torch CPU RNG state tensor")
        used.add(rng_key)
        torch_rng = _validate_torch_rng(tensors[rng_key], int(torch.get_rng_state().numel()), "torch_rng")
        cuda_keys = meta.get("cuda_rng", [])
        if not isinstance(cuda_keys, list) or not all(isinstance(k, str) and k.startswith("rng::torch_cuda::") for k in cuda_keys):
            raise CheckpointSecurityError("invalid cuda_rng keys in checkpoint metadata")
        cuda_rng: List[torch.Tensor] = []
        for ck in cuda_keys:
            if ck not in tensors:
                raise CheckpointSecurityError(f"missing CUDA RNG tensor {ck!r}")
            t = tensors[ck]
            if not isinstance(t, torch.Tensor) or t.dtype != torch.uint8 or t.ndim != 1:
                raise CheckpointSecurityError(f"invalid CUDA RNG tensor {ck!r}")
            used.add(ck)
            cuda_rng.append(t)
        extra = _decode_value(meta.get("extra", {}), tensors, used, allow_tensors=True, tensor_prefix="extra::")
        if not isinstance(extra, dict):
            raise CheckpointSecurityError("checkpoint extra payload must be a dict")
        if used != set(tensors.keys()):
            unexpected = sorted(set(tensors.keys()) - used)
            raise CheckpointSecurityError(f"unreferenced tensors in checkpoint: {unexpected[:4]}")
        return {
            "step": int(step),
            "stage": stage,
            "trainable": trainable,
            "optim": optim,
            "py_rng": py_rng,
            "torch_rng": torch_rng,
            "cuda_rng": cuda_rng,
            "extra": extra,
            "config_hash": meta.get("config_hash"),
        }

    def latest(self, stage: str) -> Optional[dict]:
        """Newest verified checkpoint for `stage`. Torn/corrupt newest files fall back to the previous valid one;
        security violations (pickle files, symlinks, HMAC failures, forged payloads) fail closed."""
        d = self._stage_dir(stage, create=False)
        if not d.exists():
            return None
        self._scan_stage_security(d)
        for path in sorted(d.glob("step_*.safetensors"), reverse=True):
            try:
                return self.load_file(path, expected_stage=stage)
            except CheckpointCorruptionError:
                continue
        return None

    def restore(self, stage: str, model, opt, *, require_exists: bool = False) -> int:
        ck = self.latest(stage)
        if ck is None:
            if require_exists:
                raise CheckpointCorruptionError(f"stage {stage} has no valid checkpoint to restore")
            return 0
        self._check_hash(ck.get("config_hash"), f"checkpoint {stage}/step_{int(ck['step']):08d}")
        params = dict(model.named_parameters())
        expected_trainable = {n for n, p in model.named_parameters() if p.requires_grad}
        saved_trainable = ck["trainable"]
        if set(saved_trainable.keys()) != expected_trainable:
            extra_k = sorted(set(saved_trainable.keys()) - expected_trainable)
            missing_k = sorted(expected_trainable - set(saved_trainable.keys()))
            raise CheckpointSecurityError(
                f"checkpoint trainable parameter mismatch (extra={extra_k[:4]}, missing={missing_k[:4]})"
            )
        for n, t in saved_trainable.items():
            p = params[n]
            if not p.requires_grad:
                raise CheckpointSecurityError(f"checkpoint attempted to overwrite frozen parameter {n!r}")
            if t.shape != p.shape or t.dtype != p.dtype:
                raise CheckpointSecurityError(
                    f"parameter {n!r} shape/dtype mismatch: checkpoint ({tuple(t.shape)}, {t.dtype}) "
                    f"vs model ({tuple(p.shape)}, {p.dtype})"
                )
        if opt is not None and ck["optim"] is not None:
            _validate_optim_for_target(ck["optim"], opt)
        # Apply mutations only after every check succeeds so rejected checkpoints leave state untouched.
        with torch.no_grad():
            for n, t in saved_trainable.items():
                params[n].copy_(t.to(device=params[n].device))
        if opt is not None and ck["optim"] is not None:
            opt.load_state_dict(copy.deepcopy(ck["optim"]))
        random.setstate(ck["py_rng"])
        torch.set_rng_state(ck["torch_rng"])
        if ck.get("cuda_rng") and torch.cuda.is_available() and torch.cuda.is_initialized():
            if len(ck["cuda_rng"]) == torch.cuda.device_count():
                torch.cuda.set_rng_state_all(ck["cuda_rng"])
        return int(ck["step"])

    def mark_done(self, stage: str, summary: dict) -> None:
        d = self._stage_dir(stage, create=True)
        self._scan_stage_security(d)
        clean_summary = json.loads(json.dumps(summary, default=str), parse_constant=_reject_nonfinite)
        if not isinstance(clean_summary, dict):
            raise CheckpointSecurityError("DONE summary must be a dict")
        core = {
            "format": CHECKPOINT_FORMAT,
            "stage": stage,
            "config_hash": self.config_hash,
            "summary": clean_summary,
        }
        raw_core = _canonical_json(core)
        doc: Dict[str, Any] = {**core, "sha256": hashlib.sha256(raw_core).hexdigest()}
        key = self._hmac_key()
        if key is not None:
            doc["hmac_sha256"] = hmac.new(key, raw_core, hashlib.sha256).hexdigest()
        _atomic_write_bytes(d / "DONE", json.dumps(doc, sort_keys=True, indent=2, allow_nan=False).encode("utf-8"))
        _fsync_dir(d)

    def done(self, stage: str) -> Optional[dict]:
        d = self._stage_dir(stage, create=False)
        p = d / "DONE"
        if p.is_symlink():
            raise CheckpointSecurityError(f"DONE marker symlink refused for stage {stage!r}")
        if not p.exists():
            return None
        self._scan_stage_security(d)
        if p.stat().st_size > MAX_MANIFEST_BYTES:
            raise CheckpointSecurityError(f"DONE marker exceeds size limit for stage {stage!r}")
        try:
            doc = json.loads(p.read_bytes().decode("utf-8"), parse_constant=_reject_nonfinite)
        except CheckpointSecurityError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise CheckpointCorruptionError(f"corrupt DONE marker for stage {stage!r}: {type(exc).__name__}") from None
        if not isinstance(doc, dict) or doc.get("format") != CHECKPOINT_FORMAT:
            raise CheckpointSecurityError(f"invalid DONE marker format for stage {stage!r}")
        if doc.get("stage") != stage or not isinstance(doc.get("summary"), dict):
            raise CheckpointSecurityError(f"invalid DONE marker stage or summary for {stage!r}")
        core = {
            "format": CHECKPOINT_FORMAT,
            "stage": stage,
            "config_hash": doc.get("config_hash"),
            "summary": doc["summary"],
        }
        raw_core = _canonical_json(core)
        expected_sha = hashlib.sha256(raw_core).hexdigest()
        supplied_sha = doc.get("sha256")
        if not isinstance(supplied_sha, str) or not hmac.compare_digest(supplied_sha, expected_sha):
            raise CheckpointSecurityError(f"DONE marker integrity mismatch for stage {stage!r}")
        key = self._hmac_key()
        if key is not None:
            supplied_hmac = doc.get("hmac_sha256")
            expected_hmac = hmac.new(key, raw_core, hashlib.sha256).hexdigest()
            if not isinstance(supplied_hmac, str) or not hmac.compare_digest(supplied_hmac, expected_hmac):
                raise CheckpointSecurityError(f"DONE marker HMAC mismatch for stage {stage!r}")
        self._check_hash(doc.get("config_hash"), f"DONE marker of stage {stage}")
        return {**doc["summary"], "config_hash": doc.get("config_hash")}


# ------------------------------------------------------------------ runner
class DryRunError(RuntimeError):
    pass


def dry_run_flag(value: Optional[str] = None) -> bool:
    """DRY_RUN guard: anything other than an explicit 'false'/'0'/'no' means dry run."""
    v = os.environ.get("DRY_RUN", "true") if value is None else value
    return str(v).strip().lower() not in ("false", "0", "no")


def _opt(model, lr):
    return torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, betas=(0.9, 0.95), weight_decay=0.0)


def _sft_steps(stage, model, data, codec, ck, steps, lr, bs, seed, every, stop_after=None):
    opt = _opt(model, lr)
    start = ck.restore(stage, model, opt)
    model.train()
    for s in range(start, steps):
        batch = random.Random(seed * 1_000_003 + s).sample(list(data), min(bs, len(data)))
        loss, _ = algos.sft_loss(model, *codec.collate(batch))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step()
        if (s + 1) % every == 0 or s + 1 == steps:
            ck.save(stage, s + 1, model, opt)
        if stop_after is not None and s + 1 >= stop_after:
            raise KeyboardInterrupt(f"simulated preemption after step {s + 1}")
    return {"resumed_from": start, "steps": steps}


class _AdapterOff:
    """Reference policy for (Q)LoRA = same network with adapters disabled; for plain modules a frozen copy."""

    def __init__(self, model):
        self.m = model
        hf = getattr(model, "hf", None)
        self.peft = hf is not None and hasattr(hf, "disable_adapter")
        if not self.peft:
            self.ref = copy.deepcopy(model).eval()
            for p in self.ref.parameters():
                p.requires_grad_(False)

    def __call__(self, ids):
        if self.peft:
            with self.m.hf.disable_adapter():
                return self.m(ids)
        return self.ref(ids)


def plan(cfg: Dict[str, Any]) -> Dict[str, Any]:
    st = cfg["stages"]
    return {"dry_run": True, "student": cfg["student"], "stages": [{"name": k, **v} for k, v in st.items()],
            "memory": {"sft": memory_grid(cfg.get("spec", "Qwen3-32B"), n_gpus=(1,), ranks=(cfg.get("lora_r", 64),),
                                          seqs=(cfg.get("max_len", 4096),), ckpts=("full",), micro=(1,)),
                       "grpo": grpo_memory(cfg.get("spec", "Qwen3-32B"), lora_r=cfg.get("lora_r", 64),
                                           max_new=st["grpo"].get("max_new", 1024), prompts_per_iter=st["grpo"].get("P", 8),
                                           group=st["grpo"].get("G", 8))}}


def run_staged(cfg: Dict[str, Any], model, codec, gold: Sequence[Pair], prompts: Sequence[str], verify: Callable[[str, str], bool],
               eval_fn: Callable[[Any], Dict[str, float]], ckpt_dir: Path, gates: Optional[Dict[str, Any]] = None,
               dry_run: bool = True, regression_tol: float = 0.02, only: Optional[str] = None,
               _stop_after: Optional[Dict[str, int]] = None, holdout_rows: Optional[List[dict]] = None,
               references: Optional[List[Tuple[str, str]]] = None) -> Dict[str, Any]:
    """Run sft -> rft -> grpo (cfg['stages'][name] hyper-parameters). Refuses unless dry_run is False AND gates['all_pass'].
    After each stage eval_fn(model) is logged; if the primary metric ('acc') drops by more than regression_tol versus the
    previous stage, the pipeline stops and the regressed stage is NOT marked done (its checkpoint is kept for analysis).
    only: run just this stage (one Databricks task per stage); earlier stages must be DONE and are restored from their
    checkpoints, later stages are left for their own tasks."""
    if dry_run:
        return plan(cfg)
    if not (gates and gates.get("all_pass")):
        raise DryRunError(f"gates not passed: {json.dumps({k: v for k, v in (gates or {}).items() if k != 'all_pass'}, default=str)[:400]}")
    from ..datafactory import train_guard
    # contamination guard on the data actually passed to the stages (the gates dict alone is caller-supplied):
    # gold SFT rows and RL prompts must not match holdout prompts or evaluation reference texts. Raises before any step.
    train_guard.guard_training_rows([{"prompt": p, "response": c} for p, c in gold] + [{"prompt": p} for p in prompts],
                                    holdout=holdout_rows, references=references)
    from .trainer import config_hash
    chash = config_hash(cfg)
    ck, st, seed = Checkpointer(Path(ckpt_dir), config_hash=chash), cfg["stages"], cfg.get("seed", 0)
    stop = _stop_after or {}
    from .lockfile import fingerprint
    report: Dict[str, Any] = {"stages": {}, "evals": {"base": eval_fn(model)}, "config_hash": chash,
                              "environment": fingerprint()}
    prev = report["evals"]["base"]["acc"]
    for name in ("sft", "rft", "grpo"):
        if name not in st:
            continue
        hp = st[name]
        done_rec = ck.done(name)
        if done_rec:
            ck.restore(name, model, None, require_exists=True)
            if only == name:
                report["stages"][name] = {"skipped": "already DONE", **done_rec}
                return report
            report["stages"][name] = {"skipped": "already DONE", **done_rec}
            prev = done_rec["eval"]["acc"]
            continue
        if only is not None and name != only:
            if list(st).index(name) < list(st).index(only):
                raise RuntimeError(f"stage {only} requested but earlier stage {name} is not DONE")
            break
        if name == "sft":
            info = _sft_steps(name, model, gold, codec, ck, hp["steps"], hp["lr"], hp["bs"], seed, hp.get("ckpt_every", 10), stop.get(name))
        elif name == "rft":
            dpath = ck._stage_dir(name, create=True) / "rft_data.json"   # sampled once; resumed stage reuses same self-data
            if dpath.is_symlink():
                raise CheckpointSecurityError("rft_data.json symlink refused")
            if dpath.exists():
                raw = json.loads(dpath.read_text(encoding="utf-8"), parse_constant=_reject_nonfinite)
                if not isinstance(raw, list) or not all(
                    isinstance(row, list) and len(row) == 2 and all(isinstance(x, str) for x in row) for row in raw
                ):
                    raise CheckpointCorruptionError("corrupt rft_data.json")
                data = raw
            else:
                acc = algos.rejection_sample(model, list(prompts), verify, hp["n"], hp.get("temperature", 1.0), hp["max_new"],
                                             torch.Generator().manual_seed(seed + 17), codec=codec)
                data = [list(x) for x in list(gold) + acc]
                train_guard.guard_training_rows([{"prompt": p, "response": c} for p, c in acc], holdout=holdout_rows,
                                                references=references)      # self-generated rows can echo eval text
                _atomic_write_bytes(dpath, json.dumps(data, allow_nan=False).encode("utf-8"))
                _fsync_dir(dpath.parent)
            info = _sft_steps(name, model, [tuple(x) for x in data], codec, ck, hp["steps"], hp["lr"], hp["bs"], seed + 1,
                              hp.get("ckpt_every", 10), stop.get(name))
            info["accepted"] = len(data) - len(gold)
        else:
            info = _grpo(name, model, prompts, verify, codec, ck, hp, seed, stop.get(name))
        ev = eval_fn(model)
        report["evals"][name] = ev
        report["stages"][name] = info
        if ev["acc"] < prev - regression_tol:
            report["stopped"] = f"stage {name} regressed acc {prev:.3f} -> {ev['acc']:.3f} (tol {regression_tol})"
            return report
        ck.mark_done(name, {"eval": ev, **{k: v for k, v in info.items() if k != "log"}})
        prev = ev["acc"]
    return report


def _grpo(name, model, prompts, verify, codec, ck, hp, seed, stop_after):
    ref = _AdapterOff(model)
    opt = _opt(model, hp["lr"])
    start = ck.restore(name, model, opt)
    gen = torch.Generator().manual_seed(seed * 7919)
    shuffle_rng = random.Random(seed * 131071 + 7)
    rates = None
    if start:                    # resume the rollout sampler, shuffle rng and band filter exactly where left off
        extra = (ck.latest(name) or {}).get("extra", {})
        if "gen" in extra:
            _validate_torch_rng(extra["gen"], expected_len=int(gen.get_state().numel()), label="extra.gen")
            gen.set_state(extra["gen"])
        if "shuffle_rng" in extra and extra["shuffle_rng"] is not None:
            shuffle_rng.setstate(_decode_py_rng(extra["shuffle_rng"]))
        if "rates" in extra and extra["rates"] is not None:
            raw_rates = extra["rates"]
            if (not isinstance(raw_rates, list) or len(raw_rates) != len(prompts)
                    or not all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) for x in raw_rates)):
                raise CheckpointSecurityError("invalid GRPO band rates in checkpoint")
            rates = [float(x) for x in raw_rates]
    T, max_new, lo, hi = hp.get("temperature", 1.0), hp["max_new"], *hp.get("band", (0.1, 0.8))
    ppo_epochs = int(hp.get("ppo_epochs", 2))
    clip = float(hp.get("clip", 0.2))
    clip_high = hp.get("clip_high")
    adv_mode = str(hp.get("adv_mode", "grpo"))
    adv_clip = hp.get("adv_clip")
    rollout_chunk_seqs = hp.get("rollout_chunk_seqs")
    micro_batch_seqs = hp.get("micro_batch_seqs")
    max_epoch_kl = hp.get("max_epoch_kl")
    log, stopped = [], None
    model.train()
    for it in range(start, hp["iters"]):
        if it % hp.get("refilter_every", 10) == 0 or rates is None:
            rates = [sum(verify(p, c) for c in cs) / hp["G"] for p, cs in
                     zip(prompts, codec.generate(model, list(prompts), max_new, T, hp["G"], gen))]
        pool = [p for p, r in zip(prompts, rates) if lo <= r <= hi]
        if len(pool) < hp["P"]:
            stopped = f"band pool {len(pool)} < P at iter {it}"
            break
        ps = random.Random(seed * 104729 + it).sample(pool, hp["P"])
        batch = GRPO.collect_rollout_batch(
            model, ref, ps, hp["G"], lambda p, c: float(verify(p, c)),
            codec=codec, temperature=T, max_new=max_new, gen=gen,
            adv_mode=adv_mode, adv_clip=adv_clip,
            rollout_chunk_seqs=rollout_chunk_seqs, micro_batch_seqs=micro_batch_seqs,
            need_ref_logp=bool(hp["beta"]),
        )
        met = GRPO.grpo_update_epochs(
            model, opt, batch,
            ppo_epochs=ppo_epochs, clip=clip, clip_high=clip_high, beta=hp["beta"],
            micro_batch_seqs=micro_batch_seqs, grad_clip=1.0, max_epoch_kl=max_epoch_kl,
            shuffle_rng=shuffle_rng,
        )
        log.append({"it": it, **{k: v for k, v in met.items() if k != "epoch_metrics"}})
        state_extra = {"gen": gen.get_state(), "rates": rates, "shuffle_rng": _encode_py_rng(shuffle_rng.getstate())}
        if (it + 1) % hp.get("ckpt_every", 5) == 0:
            ck.save(name, it + 1, model, opt, state_extra)
        if met["kl"] > hp.get("kl_stop", 0.5):
            stopped = f"kl {met['kl']:.3f} > kl_stop at iter {it}"
            break
        if stop_after is not None and it + 1 >= stop_after:
            raise KeyboardInterrupt(f"simulated preemption after iter {it + 1}")
    ck.save(name, len(log) + start, model, opt,
            {"gen": gen.get_state(), "rates": rates, "shuffle_rng": _encode_py_rng(shuffle_rng.getstate())})
    return {"resumed_from": start, "iters_run": len(log), "ppo_epochs": ppo_epochs, "stopped": stopped, "log": log}


# ------------------------------------------------------------------ Databricks job JSON (never submitted here)
def databricks_job(cfg: Dict[str, Any], node_type: str = "<OPERATOR: RTX PRO 6000 Blackwell node type>", n_gpus: int = 1,
                   notebook: str = "/Workspace/Repos/vincent-ai/notebooks/10_staged_qlora") -> Dict[str, Any]:
    """Jobs API 2.1 payload: one task per stage chained with depends_on; DRY_RUN defaults to 'true' in every task."""
    tasks, prev = [], None
    for name in cfg["stages"]:
        t = {"task_key": f"stage_{name}", "notebook_task": {"notebook_path": notebook, "base_parameters": {
                "DRY_RUN": "true", "STAGE": name, "CONFIG": cfg.get("config_path", "configs/staged_qlora_rtxpro6000.yaml"),
                "APPROVAL_TOKEN": "<OPERATOR>", "REGRESSION_EVIDENCE": "<OPERATOR: path to passing gate JSON>"}},
             "job_cluster_key": "gpu", "max_retries": 2, "min_retry_interval_millis": 60000, "retry_on_timeout": True,
             # a retry re-runs the notebook: the stage is idempotent (DONE marker skip, mid-stage resume from the newest
             # SHA-verified checkpoint, config_hash mismatch refuses to mix runs), so retries never restart from step 0
             "timeout_seconds": 36 * 3600}
        if prev:
            t["depends_on"] = [{"task_key": prev}]
        tasks.append(t)
        prev = t["task_key"]
    return {"name": "vincent-staged-qlora-qwen3-32b", "max_concurrent_runs": 1, "timeout_seconds": 72 * 3600,
            "tags": {"project": "vincent", "dry_run_generated": "true"},
            "job_clusters": [{"job_cluster_key": "gpu", "new_cluster": {
                "spark_version": "<OPERATOR: ML GPU runtime with CUDA >= 12.8 (sm_120)>", "node_type_id": node_type,
                "num_workers": 0, "spark_conf": {"spark.databricks.cluster.profile": "singleNode", "spark.master": "local[*]"},
                "custom_tags": {"ResourceClass": "SingleNode", "gpus": str(n_gpus)}}}],
            "tasks": tasks}
