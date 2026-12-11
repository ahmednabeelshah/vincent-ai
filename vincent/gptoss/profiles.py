"""GPT-OSS-20B hardware profiles (G08 conservative, G09 optimized, A10G feasibility, A10G quality).

Profiles live in ``configs/gptoss/profiles/*.yaml``. Loading validates invariants and
never repairs a profile silently:
  * model repo/revision equal the pinned ones
  * thresholds equal the canonical values (1e-3 relative L2, 4x control, 1e-4 loss);
    a different value, weaker or stronger, is refused so receipts stay comparable
  * placement/precision values come from a closed vocabulary
  * the estimated peak memory fits the card at the profile's stop fraction
  * the optimized profile changes capacity (adapters, sequence length) but not numerics
    (precision and placement equal the conservative profile's)
  * a profile with ``reference_profile`` (the A10G quality candidate) trains exactly the reference's
    configuration: model, adapters, train hyper-parameters, thresholds, compute/head/adapter dtypes,
    optimizer and checkpointing are equal. It may differ only in exact execution settings (packed MXFP4
    expert storage, chunked_eager attention, loss chunking, reference-path activation offload), its
    platform and its stop fraction (``check_quality_candidate``). Its equivalence reference path must
    fit the card too.
"""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

from vincent.gptoss import PINNED_REPO, PINNED_REVISION
from vincent.gptoss.adapters import AdapterConfig
from vincent.gptoss.memory import MemoryPlan, estimate, fits

ROOT = Path(__file__).resolve().parents[2]
PROFILE_DIR = ROOT / "configs" / "gptoss" / "profiles"
PROFILES = {"gptoss_rtx6000_conservative": "rtx6000_conservative.yaml",
            "gptoss_rtx6000_optimized": "rtx6000_optimized.yaml",
            "gptoss_a10g_feasibility": "a10g_feasibility.yaml",
            "gptoss_a10g_quality": "a10g_quality.yaml"}
CARD_GIB = {"rtx_pro_6000_blackwell": 94.97, "a10g": 22.0}   # usable GiB as torch reports (approximate)
CANONICAL_THRESHOLDS = {"max_relative_l2": 1.0e-3, "control_multiplier": 4.0, "max_loss_abs_diff": 1.0e-4}
VOCAB = {
    "expert_storage": {"bf16", "mxfp4"},
    "compute_dtype": {"bfloat16"},
    "optimizer": {"gpu_fp32_adamw", "cpu_fp32_adamw"},
    "placement_device": {"gpu", "cpu"},
    "attention_kernel": {"eager", "chunked_eager"},
    "reference_activation_offload": {"none", "cpu"},
}
# execution settings a quality candidate may change relative to its reference (each exact; memsave.py)
EXACT_EXECUTION = {"precision": {"expert_storage"},
                   "placement": {"attention_kernel", "attention_score_elems", "loss_chunk_tokens",
                                 "reference_activation_offload"}}
PLACEMENT_DEFAULTS = {"attention_kernel": "eager", "attention_score_elems": 1 << 25, "loss_chunk_tokens": None,
                      "reference_activation_offload": "none"}


class ProfileError(ValueError):
    pass


def load(name: str, profile_dir: Path = PROFILE_DIR) -> Dict[str, Any]:
    if name not in PROFILES:
        raise ProfileError(f"unknown profile {name!r}")
    p = yaml.safe_load((profile_dir / PROFILES[name]).read_text())
    validate(p, profile_dir)
    return p


def placement(p: Dict[str, Any]) -> Dict[str, Any]:
    """The profile's placement with the execution defaults filled in (profiles predating them use eager attention
    and the unchunked loss)."""
    return {**PLACEMENT_DEFAULTS, **p["placement"]}


def adapter_config(p: Dict[str, Any]) -> AdapterConfig:
    return AdapterConfig(**p["adapters"])


def memory_plan(p: Dict[str, Any]) -> MemoryPlan:
    pl = placement(p)
    return MemoryPlan(expert_storage=p["precision"]["expert_storage"], seq_len=p["train"]["seq_len"],
                      micro_batch=p["train"]["micro_batch"],
                      gradient_checkpointing=pl["gradient_checkpointing"],
                      optimizer_on_gpu=pl["optimizer"].startswith("gpu"),
                      attention=pl["attention_kernel"], score_elems=int(pl["attention_score_elems"]),
                      ce_chunk=pl["loss_chunk_tokens"], reference_offload=pl["reference_activation_offload"] == "cpu")


def _int_or_none(v) -> bool:
    return v is None or (isinstance(v, int) and not isinstance(v, bool) and v > 0)


def validate(p: Dict[str, Any], profile_dir: Path = PROFILE_DIR) -> None:
    errs: List[str] = []
    if p.get("model") != {"repo": PINNED_REPO, "revision": PINNED_REVISION}:
        errs.append(f"model must be {PINNED_REPO}@{PINNED_REVISION}")
    th = p.get("thresholds", {})
    if th != CANONICAL_THRESHOLDS:
        errs.append(f"thresholds {th} differ from canonical {CANONICAL_THRESHOLDS}; never changed per profile")
    pr, pl = p.get("precision", {}), p.get("placement", {})
    if pr.get("expert_storage") not in VOCAB["expert_storage"]:
        errs.append(f"expert_storage {pr.get('expert_storage')!r}")
    if pr.get("compute_dtype") not in VOCAB["compute_dtype"]:
        errs.append(f"compute_dtype {pr.get('compute_dtype')!r}")
    if pl.get("optimizer") not in VOCAB["optimizer"]:
        errs.append(f"optimizer {pl.get('optimizer')!r}")
    for k in ("experts", "attention", "embed", "head"):
        if pl.get(k) not in VOCAB["placement_device"]:
            errs.append(f"placement.{k} {pl.get(k)!r}")
    full = {**PLACEMENT_DEFAULTS, **pl}
    for k in ("attention_kernel", "reference_activation_offload"):
        if full[k] not in VOCAB[k]:
            errs.append(f"placement.{k} {full[k]!r}")
    if not _int_or_none(full["attention_score_elems"]) or full["attention_score_elems"] is None:
        errs.append(f"placement.attention_score_elems {full['attention_score_elems']!r} must be a positive integer")
    if not _int_or_none(full["loss_chunk_tokens"]):
        errs.append(f"placement.loss_chunk_tokens {full['loss_chunk_tokens']!r} must be a positive integer or absent")
    if full["loss_chunk_tokens"] is not None and p.get("train", {}).get("aux_coef", 0) != 0:
        errs.append("placement.loss_chunk_tokens requires train.aux_coef 0 (the chunked loss has no router aux term)")
    gb = (p.get("evaluation") or {}).get("generation_batch", 1)
    if not (isinstance(gb, int) and not isinstance(gb, bool) and gb > 0):
        errs.append(f"evaluation.generation_batch {gb!r} must be a positive integer")
    if p.get("platform") not in CARD_GIB:
        errs.append(f"platform {p.get('platform')!r}")
    if not 0 < p.get("limits", {}).get("vram_stop_fraction", 0) <= 0.90:
        errs.append("vram_stop_fraction must be in (0, 0.90]")
    try:
        AdapterConfig(**p.get("adapters", {}))
    except (TypeError, ValueError) as e:
        errs.append(f"adapters: {e}")
    if errs:
        raise ProfileError("; ".join(errs))
    ref_name = p.get("reference_profile")
    if ref_name is not None:
        if ref_name not in PROFILES:
            raise ProfileError(f"reference_profile {ref_name!r} unknown")
        ref = yaml.safe_load((profile_dir / PROFILES[ref_name]).read_text())
        if ref.get("reference_profile") is not None:
            raise ProfileError("a reference profile may not itself have a reference_profile")
        validate(ref, profile_dir)
        probs = check_quality_candidate(p, ref)
        if probs:
            raise ProfileError("quality candidate differs from " + ref_name + ": " + "; ".join(probs))
    est = estimate(memory_plan(p), adapter_config(p))
    f = fits(est, CARD_GIB[p["platform"]], p["limits"]["vram_stop_fraction"])
    if not f["fits"]:
        raise ProfileError(f"estimated {f['estimate_gib']:.1f} GiB exceeds budget {f['budget_gib']:.1f} GiB")
    if (full["reference_activation_offload"] == "cpu" or p.get("reference_profile") is not None) \
            and est["reference_path_gib"] > f["budget_gib"]:
        raise ProfileError(f"equivalence reference path estimated {est['reference_path_gib']:.1f} GiB exceeds budget "
                           f"{f['budget_gib']:.1f} GiB")


def numerics_key(p: Dict[str, Any]) -> Dict[str, Any]:
    return {"precision": p["precision"], "placement": p["placement"], "thresholds": p["thresholds"]}


def check_quality_candidate(cand: Dict[str, Any], ref: Dict[str, Any]) -> List[str]:
    """Everything that defines what is trained must equal the reference; only exact execution settings may differ."""
    probs = []
    for k in ("model", "adapters", "train", "thresholds"):
        if cand.get(k) != ref.get(k):
            probs.append(f"{k} differs ({_first_diff(cand.get(k), ref.get(k))})")
    for sect in ("precision", "placement"):
        a = {**(PLACEMENT_DEFAULTS if sect == "placement" else {}), **cand.get(sect, {})}
        b = {**(PLACEMENT_DEFAULTS if sect == "placement" else {}), **ref.get(sect, {})}
        for k in sorted(set(a) | set(b)):
            if k in EXACT_EXECUTION[sect]:
                continue
            if a.get(k) != b.get(k):
                probs.append(f"{sect}.{k} {a.get(k)!r} != reference {b.get(k)!r}")
    if cand.get("precision", {}).get("expert_storage") not in VOCAB["expert_storage"]:
        probs.append("expert_storage outside the exact set {bf16, mxfp4}")
    return probs


def _first_diff(a: Any, b: Any) -> str:
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if a.get(k) != b.get(k):
                return f"{k}: {a.get(k)!r} vs {b.get(k)!r}"
    return f"{a!r} vs {b!r}"


def check_optimized_against_conservative(opt: Dict[str, Any], cons: Dict[str, Any]) -> List[str]:
    probs = []
    if numerics_key(opt) != numerics_key(cons):
        probs.append("optimized profile changes precision/placement/thresholds relative to conservative")
    if opt["platform"] != cons["platform"]:
        probs.append("platform differs")
    return probs


def report(name: str) -> Dict[str, Any]:
    p = load(name)
    est = estimate(memory_plan(p), adapter_config(p))
    return {"profile": name, "platform": p["platform"], "estimate": est,
            "fit": fits(est, CARD_GIB[p["platform"]], p["limits"]["vram_stop_fraction"]),
            "requires": p.get("requires", [])}


def training_config(p: Dict[str, Any], dataset: Dict[str, Any]) -> Dict[str, Any]:
    """The exact configuration a training run uses; receipts bind to this."""
    return copy.deepcopy({"profile": p["profile"], "platform": p["platform"], "model": p["model"],
                          "precision": p["precision"], "placement": p["placement"], "adapters": p["adapters"],
                          "train": p["train"], "thresholds": p["thresholds"], "limits": p["limits"],
                          "dataset": dataset})
