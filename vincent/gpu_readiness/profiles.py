"""Hardware profiles, recipe invariants and profile selection for the locked Qwen3-32B rank-64 QLoRA recipe.

A profile = the unchanged V7 recipe (configs/quant_a10g_32b_v7_quality.yaml, validated by a10g_offload_spec) plus a
placement and limits for one platform. Three profiles exist (configs/rtx6000/):

  a10g_v7                A10G, the validated placement (disk FP32 endpoints, CPU AdamW, activation offload)
  rtx6000_conservative   RTX PRO 6000 Blackwell, the SAME placement and limits as A10G
  rtx6000_optimized      RTX PRO 6000 Blackwell, GPU-resident endpoints / optimizer / activations; needs receipts

Invariants (any violation raises ProfileError, nothing is ever silently reduced):
  * model identity, revision, 32,762,123,264 logical parameters, NF4 double-quant base with BF16 compute, SDPA,
    gradient checkpointing, LoRA rank 64 / alpha 128 / all-linear / 448 targets / 536,870,912 FP32 trainable
    parameters: all taken from the locked spec; a profile may not restate them differently
  * micro-batch 1; training length 1024 (longer lengths are ladder STRESS rungs, gated by receipts)
  * vram_stop_fraction <= the locked 0.90 (stricter allowed)
  * placement values from a closed vocabulary; the A10G profile must keep the locked offload placement

select() decides which profile a run uses from detected hardware, the request, receipts and the purpose.
"""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml

from vincent.gpu_readiness import hardware as HW
from vincent.gpu_readiness import receipts as RC

ROOT = Path(__file__).resolve().parents[2]
PROFILE_DIR = ROOT / "configs" / "rtx6000"
PROFILES = ("a10g_v7", "rtx6000_conservative", "rtx6000_optimized")
PLATFORM_PROFILES = {"a10g": ("a10g_v7",), "rtx_pro_6000_blackwell": ("rtx6000_conservative", "rtx6000_optimized")}
IDENTITY_KEYS = ("base_model", "revision", "logical_parameters", "quantized_logical_parameters", "architecture",
                 "quantization", "attn_implementation", "gradient_checkpointing", "lora")
PLACEMENT_VOCAB = {
    "endpoints": {"disk_fp32_cpu", "gpu_embed_cpu_head", "gpu_fp32"},
    "optimizer": {"cpu_fp32_adamw", "gpu_fp32_adamw"},
    "gradients": {"per_parameter_cpu"},
    "activation_offload": {True, False},
    "allocator": {"expandable_segments:True"},
}
LOCKED_PLACEMENT = {"endpoints": "disk_fp32_cpu", "optimizer": "cpu_fp32_adamw", "gradients": "per_parameter_cpu"}
GiB = 2 ** 30


class ProfileError(ValueError):
    pass


def locked() -> Dict[str, Any]:
    from vincent.quant.training import a10g_offload_spec as S
    return copy.deepcopy(S.LOCKED)


def load_recipe(path: Path) -> Dict[str, Any]:
    """The recipe YAML, refused if its locked section drifted from the validated architecture."""
    from vincent.quant.training import a10g_offload_spec as S
    data = yaml.safe_load(path.read_text())
    if data.get("locked") != S.LOCKED:
        raise ProfileError(f"{path}: locked section differs from the validated architecture")
    return data


def check_invariants(p: Dict[str, Any]) -> None:
    name = p.get("profile")
    if name not in PROFILES:
        raise ProfileError(f"unknown profile {name!r}")
    L = locked()
    for k in IDENTITY_KEYS:                       # a profile may not restate identity fields differently
        if k in p and p[k] != L[k]:
            raise ProfileError(f"{name}: {k} differs from the locked recipe")
    for k in ("lora_r", "rank", "lora_rank", "alpha", "lora_alpha", "target_modules", "quant_type", "dtype"):
        if k in p or k in (p.get("limits") or {}) or k in (p.get("placement") or {}):
            raise ProfileError(f"{name}: {k} may not be set by a hardware profile")
    plat = p.get("platform")
    if name not in PLATFORM_PROFILES.get(plat, ()):
        raise ProfileError(f"{name}: platform {plat!r} does not own this profile")
    pl = p.get("placement") or {}
    if set(pl) != set(PLACEMENT_VOCAB):
        raise ProfileError(f"{name}: placement must set exactly {sorted(PLACEMENT_VOCAB)}")
    for k, allowed in PLACEMENT_VOCAB.items():
        if pl[k] not in allowed:
            raise ProfileError(f"{name}: placement.{k}={pl[k]!r} not in {sorted(map(str, allowed))}")
    if plat == "a10g" and any(pl[k] != v for k, v in LOCKED_PLACEMENT.items()):
        raise ProfileError(f"{name}: the A10G profile must keep the validated offload placement")
    lim = p.get("limits") or {}
    if lim.get("micro_batch") != L["batching"]["micro_batch"]:
        raise ProfileError(f"{name}: micro_batch must stay {L['batching']['micro_batch']}")
    if lim.get("seq_len") != L["sequence_limit_validated"]:
        raise ProfileError(f"{name}: training seq_len must stay {L['sequence_limit_validated']} (longer = ladder rungs)")
    vf = lim.get("vram_stop_fraction")
    if not isinstance(vf, (int, float)) or not 0.5 <= vf <= L["memory_guards"]["vram_stop_fraction"]:
        raise ProfileError(f"{name}: vram_stop_fraction must be in [0.5, {L['memory_guards']['vram_stop_fraction']}]")
    prev = L["sequence_limit_validated"]
    for rung in p.get("ladder") or []:
        if rung["seq_len"] <= prev:
            raise ProfileError(f"{name}: ladder rungs must increase")
        prev = rung["seq_len"]
        rb = rung.get("rollback") or {}
        if not 0 < rb.get("peak_reserved_fraction", 0) <= vf or not rb.get("nonfinite", False):
            raise ProfileError(f"{name}: rung {rung['name']} needs a rollback fraction <= the stop fraction and "
                               "nonfinite rollback")


def load_profile(name: str, root: Path = ROOT) -> Dict[str, Any]:
    path = root / "configs" / "rtx6000" / f"{name}.yaml"
    p = yaml.safe_load(path.read_text())
    check_invariants(p)
    recipe = load_recipe(root / p["recipe"])
    p["_locked"] = recipe["locked"]
    p["_training"] = recipe["training"]
    p["_recipe_widgets"] = recipe.get("v7_notebook_widgets", {})
    return p


EQUIVALENCE_PLACEMENT_KEYS = ("endpoints", "optimizer", "activation_offload")


def find_equivalence(store: "RC.ReceiptStore", profile: str, placement: Dict[str, Any], vkw: Dict[str, Any]
                     ) -> Tuple[Optional[Dict[str, Any]], str]:
    """Newest valid, passing equivalence receipt whose MEASURED placement is the profile's training placement
    (endpoints, optimizer, activation offload). A receipt measured in another configuration is not evidence."""
    want = {k: placement[k] for k in EQUIVALENCE_PLACEMENT_KEYS}
    best, why = None, []
    for r in store.all():
        if r.get("kind") != "equivalence" or r.get("profile") != profile:
            continue
        problems = RC.verify(r, kind="equivalence", profile=profile, **vkw)
        got = (r.get("measured") or {}).get("placement")
        if not problems and got != want:
            problems = [f"measured placement {got} is not the training placement {want}"]
        if problems:
            why += problems
        elif best is None or r["created_unix"] > best["created_unix"]:
            best = r
    return best, "; ".join(why) or f"no equivalence receipt for {profile}"


def resolved_identity(p: Dict[str, Any]) -> Dict[str, Any]:
    """What the run will train: always the locked identity. Reported in every plan so a reduction is visible."""
    L = p["_locked"]
    return {"base_model": L["base_model"], "revision": L["revision"], "logical_parameters": L["logical_parameters"],
            "lora_rank": L["lora"]["rank"], "lora_alpha": L["lora"]["alpha"], "target_count": L["lora"]["target_count"],
            "trainable_parameters": L["lora"]["trainable_parameters"], "quant_type": L["quantization"]["quant_type"],
            "compute_dtype": L["quantization"]["compute_dtype"], "seq_len": p["limits"]["seq_len"],
            "micro_batch": p["limits"]["micro_batch"]}


# ==================================================================================================================
# memory ESTIMATES (from the owner-measured A10G V6 figures plus analytic terms; never a measurement)
# ==================================================================================================================
A10G_V6_ADAPTER_ALLOCATED_GIB = 17.068           # runs/gpu_smoke/quant_32b_a10_v6_stress_fail_20261209.json
ENDPOINT_FP32_BYTES = 1555824640 * 4           # embed_tokens + lm_head, 151,936 x 5,120 each
EMBED_FP32_BYTES = ENDPOINT_FP32_BYTES // 2
ADAMW_FP32_STATE_BYTES = 536870912 * 4 * 3      # masters + two moments


def estimate_memory(p: Dict[str, Any], seq_len: Optional[int] = None, total_gib: Optional[float] = None
                    ) -> Dict[str, Any]:
    from vincent.quant.training import v7_memory as V7
    seq = int(seq_len or p["limits"]["seq_len"])
    pl = p["placement"]
    base = A10G_V6_ADAPTER_ALLOCATED_GIB * GiB
    terms = {"a10g_v6_measured_adapter_state": base}
    if pl["endpoints"] == "gpu_fp32":
        terms["fp32_endpoints_on_gpu"] = ENDPOINT_FP32_BYTES
    elif pl["endpoints"] == "gpu_embed_cpu_head":
        terms["fp32_embedding_on_gpu"] = EMBED_FP32_BYTES
    if pl["optimizer"] == "gpu_fp32_adamw":
        terms["adamw_fp32_state_on_gpu"] = ADAMW_FP32_STATE_BYTES
    act = V7.activation_memory_estimate(seq, activation_offload=bool(pl["activation_offload"]),
                                        lora_dropout=p["_training"].get("lora_dropout", 0.05))
    terms["one_step_activations_and_transients"] = act["step_above_adapter_state_bytes"]
    peak = sum(terms.values())
    out = {"seq_len": seq, "terms_gib": {k: round(v / GiB, 3) for k, v in terms.items()},
           "estimated_peak_allocated_gib": round(peak / GiB, 3), "kind": "ESTIMATE",
           "basis": "owner-measured A10G V6 adapter state + analytic activation terms (v7_memory)",
           "excludes": "allocator fragmentation / cached-unused blocks (V6 showed up to 2.1 GiB)"}
    if total_gib:
        limit = p["limits"]["vram_stop_fraction"] * total_gib
        out.update(limit_gib=round(limit, 3), estimated_headroom_gib=round(limit - peak / GiB, 3))
    return out


# ==================================================================================================================
# selection
# ==================================================================================================================
def select(facts: HW.HostFacts, *, request: str = "auto", mode: str = "conservative", purpose: str = "stress",
           store: Optional[RC.ReceiptStore] = None, allow_a10g_fallback: bool = False,
           code: Optional[str] = None, now: Optional[float] = None, max_age_days: float = RC.DEFAULT_MAX_AGE_DAYS,
           accept_simulated: bool = False) -> Dict[str, Any]:
    """Decide the profile for one run.

    request  auto | a10g | rtx6000     which platform the owner asked for
    mode     conservative | optimized  (RTX only; optimized needs receipts, else conservative is used and said so)
    purpose  stress | train            train needs a fresh passing stress receipt for the chosen profile
    Returns {"allowed", "profile", "platform", "reasons", "fallback", "identity", "hardware"}; allowed False with a
    reason when nothing may run. Never picks a profile that trains a smaller model or a lower rank.
    """
    if request not in ("auto", "a10g", "rtx6000") or mode not in ("conservative", "optimized") or \
            purpose not in ("stress", "train"):
        raise ProfileError("request auto|a10g|rtx6000, mode conservative|optimized, purpose stress|train")
    hw = HW.classify(facts)
    out: Dict[str, Any] = {"allowed": False, "profile": None, "platform": hw["class"], "reasons": [],
                           "fallback": False, "hardware": hw, "request": request, "mode": mode, "purpose": purpose}
    if not hw.get("supported"):
        out["reasons"] += [f"hardware not usable: {hw['class']}"] + list(hw.get("problems", []))
        return out
    plat = hw["class"]
    wanted = {"a10g": "a10g", "rtx6000": "rtx_pro_6000_blackwell", "auto": plat}[request]
    if wanted != plat:
        if request == "rtx6000" and plat == "a10g" and allow_a10g_fallback:
            out["fallback"] = True
            out["reasons"].append("RTX PRO 6000 requested but A10G detected; authorized A10G fallback")
        else:
            out["reasons"].append(f"requested {request} but detected {plat}"
                                  + ("; A10G fallback not authorized" if plat == "a10g" else ""))
            return out
    fp = HW.fingerprint(facts)
    store = store or RC.ReceiptStore(Path("/nonexistent-receipts"))
    vkw = dict(fingerprint=fp, code=code, now=now, max_age_days=max_age_days, accept_simulated=accept_simulated)
    if plat == "a10g":
        name = "a10g_v7"
        if mode == "optimized":
            out["reasons"].append("optimized placement exists only for RTX PRO 6000; A10G uses its validated profile")
    else:
        name = "rtx6000_conservative"
        if mode == "optimized":
            prof = load_profile("rtx6000_optimized")
            missing = []
            for req in prof["requires"]:
                if req["kind"] == "equivalence":        # must have measured exactly this profile's placement
                    r, why = find_equivalence(store, req["profile"], prof["placement"], vkw)
                    if r is None:
                        missing.append(f"{req['kind']}:{req['profile']} ({why})")
                elif store.find(kind=req["kind"], profile=req["profile"], **vkw) is None:
                    missing.append(f"{req['kind']}:{req['profile']} ("
                                   + "; ".join(store.explain(kind=req["kind"], profile=req["profile"], **vkw)) + ")")
            if missing:
                out["reasons"].append("optimized placement not yet validated, using conservative: missing "
                                      + ", ".join(missing))
            else:
                name = "rtx6000_optimized"
    prof = load_profile(name)
    if purpose == "train":
        r = store.find(kind="stress", profile=name, **vkw)
        if r is None:
            out["reasons"].append(f"full training needs a fresh passing stress receipt for {name}: "
                                  + "; ".join(store.explain(kind="stress", profile=name, **vkw)))
            out["profile"] = name
            out["identity"] = resolved_identity(prof)
            return out
        out["stress_receipt"] = r["digest"]
    out.update(allowed=True, profile=name, identity=resolved_identity(prof), fingerprint=fp,
               estimate=estimate_memory(prof, total_gib=hw.get("total_gib")))
    return out
