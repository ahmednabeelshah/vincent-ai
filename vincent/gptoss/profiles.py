"""GPT-OSS-20B hardware profiles (G08 conservative, G09 optimized, A10G feasibility).

Profiles live in ``configs/gptoss/profiles/*.yaml``. Loading validates invariants and
never repairs a profile silently:
  * model repo/revision equal the pinned ones
  * thresholds equal the canonical values (1e-3 relative L2, 4x control, 1e-4 loss);
    a different value, weaker or stronger, is refused so receipts stay comparable
  * placement/precision values come from a closed vocabulary
  * the estimated peak memory fits the card at the profile's stop fraction
  * the optimized profile changes capacity (adapters, sequence length) but not numerics
    (precision and placement equal the conservative profile's)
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
            "gptoss_a10g_feasibility": "a10g_feasibility.yaml"}
CARD_GIB = {"rtx_pro_6000_blackwell": 94.97, "a10g": 22.0}   # usable GiB as torch reports (approximate)
CANONICAL_THRESHOLDS = {"max_relative_l2": 1.0e-3, "control_multiplier": 4.0, "max_loss_abs_diff": 1.0e-4}
VOCAB = {
    "expert_storage": {"bf16", "mxfp4"},
    "compute_dtype": {"bfloat16"},
    "optimizer": {"gpu_fp32_adamw", "cpu_fp32_adamw"},
    "placement_device": {"gpu", "cpu"},
}


class ProfileError(ValueError):
    pass


def load(name: str, profile_dir: Path = PROFILE_DIR) -> Dict[str, Any]:
    if name not in PROFILES:
        raise ProfileError(f"unknown profile {name!r}")
    p = yaml.safe_load((profile_dir / PROFILES[name]).read_text())
    validate(p)
    return p


def adapter_config(p: Dict[str, Any]) -> AdapterConfig:
    return AdapterConfig(**p["adapters"])


def memory_plan(p: Dict[str, Any]) -> MemoryPlan:
    return MemoryPlan(expert_storage=p["precision"]["expert_storage"], seq_len=p["train"]["seq_len"],
                      micro_batch=p["train"]["micro_batch"],
                      gradient_checkpointing=p["placement"]["gradient_checkpointing"],
                      optimizer_on_gpu=p["placement"]["optimizer"].startswith("gpu"))


def validate(p: Dict[str, Any]) -> None:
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
    est = estimate(memory_plan(p), adapter_config(p))
    f = fits(est, CARD_GIB[p["platform"]], p["limits"]["vram_stop_fraction"])
    if not f["fits"]:
        raise ProfileError(f"estimated {f['estimate_gib']:.1f} GiB exceeds budget {f['budget_gib']:.1f} GiB")


def numerics_key(p: Dict[str, Any]) -> Dict[str, Any]:
    return {"precision": p["precision"], "placement": p["placement"], "thresholds": p["thresholds"]}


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
