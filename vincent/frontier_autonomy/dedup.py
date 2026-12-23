"""Permanent deduplication registry with canonical fingerprints, semantic similarity, and atomic reservations."""
from __future__ import annotations

import hashlib
import json
import re
import time
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

STOPWORDS = frozenset({
    "the", "and", "for", "with", "that", "this", "from", "into", "over", "under",
    "than", "using", "based", "only", "new", "test", "arm", "arms", "model",
    "control", "matched", "experiment", "hypothesis", "native", "run", "seed",
    "seeds", "cpu", "vincent", "public", "synthetic", "eval", "evaluation",
    "training", "train", "step", "steps", "on", "of", "in", "to", "a", "an", "vs",
    "by", "or", "is", "are", "be", "as", "at", "per",
})
SEMANTIC_DUP_THRESHOLD = 0.82
JUSTIFIED_REPEAT_KINDS = frozenset({"replication", "ablation", "followup", "confirmation", "repair"})


def _canonicalize(obj: Any) -> Any:
    if isinstance(obj, float):
        return round(obj, 8)
    if isinstance(obj, dict):
        return {str(k): _canonicalize(v) for k, v in sorted(obj.items())}
    if isinstance(obj, (list, tuple)):
        return [_canonicalize(v) for v in obj]
    return obj


def canonical_fingerprint(spec: Dict[str, Any]) -> str:
    """Compute a deterministic SHA-256 fingerprint independent of branch, run_id, or time."""
    seeds = sorted(int(s) for s in spec.get("seeds", []))
    core = {
        "track": str(spec.get("track", "")),
        "mechanism": str(spec.get("mechanism", "")),
        "tier": str(spec.get("tier", "")),
        "topology": str(spec.get("topology", "compact_native_lm")),
        "optimizer": str(spec.get("optimizer", "adamw")),
        "params": _canonicalize(spec.get("params", {})),
        "ablation_target": spec.get("ablation_target"),
        "seeds": seeds,
        "steps": int(spec.get("steps", 0)),
        "split_policy": str(spec.get("split_policy", "group_disjoint_v1")),
    }
    blob = json.dumps(core, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def semantic_tokens(spec_or_text: Any) -> Set[str]:
    """Extract normalized semantic token set for cross-campaign duplicate detection."""
    if isinstance(spec_or_text, dict):
        parts = [
            str(spec_or_text.get("track", "")),
            str(spec_or_text.get("mechanism", "")),
            str(spec_or_text.get("tier", "")),
            str(spec_or_text.get("statement", "")),
            str(spec_or_text.get("optimizer", "")),
            str(spec_or_text.get("ablation_target") or ""),
        ]
        for k, v in sorted((spec_or_text.get("params") or {}).items()):
            parts.append(f"{k}_{v}")
        text = " ".join(parts)
    else:
        text = str(spec_or_text)
    raw = re.findall(r"[a-z0-9]+", text.lower().replace("_", " ").replace("-", " "))
    return {t for t in raw if len(t) >= 2 and t not in STOPWORDS}


def semantic_similarity(a: Set[str], b: Set[str]) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def new_registry() -> Dict[str, Any]:
    return {
        "schema": 1,
        "entries": {},           # fingerprint -> record
        "reservations": {},      # fingerprint -> {exp_id, run_id, owner, reserved_at, lease_expires_at}
        "historical_imports": [],
        "counters": {
            "duplicates_prevented": 0,
            "semantic_duplicates_prevented": 0,
            "replications_allowed": 0,
            "ablations_allowed": 0,
            "followups_allowed": 0,
            "reclaimed_interrupted": 0,
        },
    }


def seed_historical_entries(registry: Dict[str, Any]) -> Dict[str, int]:
    """Import immutable fingerprints from all known prior Vincent campaigns so they are never repeated."""
    added = 0
    imports = registry.setdefault("historical_imports", [])
    existing_sources = {item["source"] for item in imports}

    historical_records: List[Tuple[str, Dict[str, Any]]] = [
        (
            "public_evolution_3438",
            {
                "id": "HIST-LEGACY-EVOLUTION-3438",
                "track": "novel_arch_learning",
                "mechanism": "legacy_41k_mlp_8_mutations_ucb",
                "tier": "legacy_6domain_saturated",
                "topology": "numpy_mlp_41473",
                "optimizer": "adam",
                "params": {"depth": 2, "width": 192, "activation": "tanh", "features": "both", "lr": 0.002, "rank": 0.0},
                "seeds": [],
                "steps": 12000,
                "statement": "Legacy 41473-parameter numpy MLP evolution with 8 discrete operators saturated at 99.69 percent accuracy after 3438 trials",
                "status": "HISTORICAL_SATURATED_LEGACY",
                "source_ref": "research/vincent-public-evolution-state@653063c5",
                "do_not_repeat": True,
            },
        ),
        (
            "nextgen_cd_native160",
            {
                "id": "HIST-NEXTGEN-CD-NATIVE160",
                "track": "reasoning_generalization",
                "mechanism": "token_weight_3x_copy_derived",
                "tier": "nextgen_standin_native160",
                "topology": "bank_lm_standin",
                "optimizer": "adamw",
                "params": {"weight": 3.0, "rehearsal": False},
                "seeds": [0, 1, 2, 3, 4],
                "steps": 160,
                "statement": "Nextgen cd-native160 weight 3.0 on copy and derived numbers without rehearsal NOT_SUPPORTED template guard failed",
                "status": "HISTORICAL_NOT_SUPPORTED",
                "source_ref": "research/vincent-nextgen-state@38b1911f",
                "do_not_repeat": True,
            },
        ),
        (
            "nextgen_cd2_native160",
            {
                "id": "HIST-NEXTGEN-CD2-NATIVE160",
                "track": "reasoning_generalization",
                "mechanism": "token_weight_2x_copy_derived",
                "tier": "nextgen_standin_native160",
                "topology": "bank_lm_standin",
                "optimizer": "adamw",
                "params": {"weight": 2.0, "rehearsal": False},
                "seeds": [0, 1, 2, 3, 4],
                "steps": 160,
                "statement": "Nextgen cd2-native160 weight 2.0 on copy and derived numbers NOT_SUPPORTED mean gain 0.0274 below 0.03",
                "status": "HISTORICAL_NOT_SUPPORTED",
                "source_ref": "research/vincent-nextgen-state@38b1911f",
                "do_not_repeat": True,
            },
        ),
        (
            "nextgen_cdr_native160",
            {
                "id": "HIST-NEXTGEN-CDR-NATIVE160",
                "track": "continual_retention",
                "mechanism": "token_weight_3x_rehearsal",
                "tier": "nextgen_standin_native160",
                "topology": "bank_lm_standin",
                "optimizer": "adamw",
                "params": {"weight": 3.0, "rehearsal": True},
                "seeds": [0, 1, 2, 3, 4],
                "steps": 160,
                "statement": "Nextgen cdr-native160 weight 3.0 with rehearsal NOT_SUPPORTED content acc minus 0.0301 template minus 0.1652",
                "status": "HISTORICAL_NOT_SUPPORTED",
                "source_ref": "research/vincent-nextgen-state@38b1911f",
                "do_not_repeat": True,
            },
        ),
        (
            "sgca_mechanism8_rejected",
            {
                "id": "HIST-SGCA-MECH8-REJECTED",
                "track": "adaptive_fusion",
                "mechanism": "sgca_procrustes_donor_asym_pcgrad",
                "tier": "sgca_fixture_d24",
                "topology": "vincent_native_d24",
                "optimizer": "adamw",
                "params": {"rank": 12, "adaptive_strength": 0.35},
                "seeds": [13, 31, 59, 79, 103],
                "steps": 240,
                "statement": "SGCA mechanism 8 Procrustes alignment donor absorption asymmetric PCGrad rejected on baseline gain localization and controls",
                "status": "HISTORICAL_REJECTED_DO_NOT_REPEAT",
                "source_ref": "research/sgca-mechanism8-20261221@ede983e",
                "do_not_repeat": True,
            },
        ),
        (
            "sgca_specialization_rejected",
            {
                "id": "HIST-SGCA-SPEC-REJECTED",
                "track": "adaptive_fusion",
                "mechanism": "sgca_specialization_gated_absorption",
                "tier": "sgca_fixture_spec",
                "topology": "vincent_native_spec",
                "optimizer": "adamw",
                "params": {"budget": 256},
                "seeds": [11, 29, 47, 83, 101],
                "steps": 160,
                "statement": "SGCA specialization gated absorption lost to matched controls by 7.42 pp rejected",
                "status": "HISTORICAL_REJECTED_DO_NOT_REPEAT",
                "source_ref": "research/sgca-specialization-gated-absorption-20261221@11d87fd",
                "do_not_repeat": True,
            },
        ),
        (
            "antigravity_nlb_norm_matched_dual_cone",
            {
                "id": "HIST-AG-NLB-DUAL-CONE",
                "track": "continual_retention",
                "mechanism": "norm_matched_dual_cone_grad_surgery",
                "tier": "tier1_modular",
                "topology": "compact_native_lm",
                "optimizer": "adamw",
                "params": {"params_budget": 528},
                "seeds": [17, 37, 53, 73, 97],
                "steps": 220,
                "statement": "Norm matched dual cone gradient surgery artificially inflates 0.00016x retention norm rejected vs plain sum",
                "status": "HISTORICAL_REJECTED",
                "source_ref": "research/antigravity-native-learning@297d1ef",
                "do_not_repeat": True,
            },
        ),
        (
            "antigravity_nlb_sparse_top1_orig",
            {
                "id": "HIST-AG-NLB-SPARSE-TOP1",
                "track": "adaptive_fusion",
                "mechanism": "contextual_sparse_top1_no_bypass",
                "tier": "tier1_modular",
                "topology": "compact_native_lm",
                "optimizer": "adamw",
                "params": {"params_budget": 192, "tau": 0.5, "null_bypass": False},
                "seeds": [17, 37, 53, 73, 97],
                "steps": 220,
                "statement": "Contextual sparse top 1 adaptive weighting without null bypass reached 37.81 percent but retention dropped to 88.33 percent",
                "status": "HISTORICAL_REJECTED_RETENTION",
                "source_ref": "research/antigravity-native-learning@297d1ef",
                "do_not_repeat": False,
            },
        ),
        (
            "antigravity_nlb_contextual_unbounded_tier1",
            {
                "id": "HIST-AG-NLB-UNBOUNDED-TIER1",
                "track": "adaptive_fusion",
                "mechanism": "contextual_unbounded_tanh_prior",
                "tier": "tier1_modular",
                "topology": "compact_native_lm",
                "optimizer": "adamw",
                "params": {"cap": 1.5, "prior": 0.1, "params_budget": 192},
                "seeds": [17, 37, 53, 73, 97],
                "steps": 220,
                "statement": "Contextual unbounded 1.5 tanh with 0.1 base prior accepted on synthetic tier1 at 41.77 percent plus 16.04 pp",
                "status": "HISTORICAL_ACCEPTED_SYNTHETIC",
                "source_ref": "research/antigravity-native-learning@297d1ef",
                "do_not_repeat": False,
            },
        ),
        (
            "lane_d_real_617m_554421616622376",
            {
                "id": "HIST-LANE-D-REAL-617M",
                "track": "adaptive_fusion",
                "mechanism": "lane_d_wc_unbounded_native_617m_300steps",
                "tier": "actual_617m_databricks_cpu",
                "topology": "vincent_617m_v9b",
                "optimizer": "adamw",
                "params": {"cap": 1.5, "prior": 0.0, "steps_per_arm": 100},
                "seeds": [0],
                "steps": 100,
                "statement": "Actual 617M Databricks lane D run 554421616622376 verified 399 paths REJECT_SCALE zero exact generation",
                "status": "HISTORICAL_NATIVE_REJECT_SCALE",
                "source_ref": "issue#8:run=554421616622376",
                "do_not_repeat": True,
            },
        ),
    ]

    for source_key, rec in historical_records:
        if source_key in existing_sources:
            continue
        fp = canonical_fingerprint(rec)
        registry["entries"][fp] = {
            "id": rec["id"],
            "fingerprint": fp,
            "semantic_tokens": sorted(semantic_tokens(rec)),
            "status": rec["status"],
            "track": rec["track"],
            "mechanism": rec["mechanism"],
            "tier": rec["tier"],
            "kind": "historical",
            "source_ref": rec["source_ref"],
            "do_not_repeat": rec["do_not_repeat"],
            "recorded_at": 0.0,
        }
        imports.append({"source": source_key, "fingerprint": fp, "id": rec["id"]})
        added += 1
    return {"added": added, "total_entries": len(registry["entries"])}


def reclaim_expired_reservations(registry: Dict[str, Any], now: Optional[float] = None) -> List[str]:
    """Reclaim leases whose holder crashed/timed out without committing completion."""
    ts = time.time() if now is None else float(now)
    reclaimed: List[str] = []
    res = registry.setdefault("reservations", {})
    for fp, info in list(res.items()):
        if float(info.get("lease_expires_at", 0.0)) <= ts:
            reclaimed.append(str(info.get("exp_id", fp[:12])))
            del res[fp]
            registry["counters"]["reclaimed_interrupted"] = registry["counters"].get("reclaimed_interrupted", 0) + 1
    return reclaimed


def check_duplicate(
    registry: Dict[str, Any],
    spec: Dict[str, Any],
    *,
    now: Optional[float] = None,
    threshold: float = SEMANTIC_DUP_THRESHOLD,
) -> Dict[str, Any]:
    """Check canonical fingerprint + semantic similarity against all known and active records."""
    reclaim_expired_reservations(registry, now=now)
    fp = canonical_fingerprint(spec)
    kind = str(spec.get("kind", "novel"))
    parent_id = spec.get("parent_hypothesis_id")
    has_material_justification = kind in JUSTIFIED_REPEAT_KINDS and bool(parent_id or kind == "replication")

    # 1. Active reservation check (even replications cannot collide on identical fingerprint while live).
    if fp in registry.get("reservations", {}):
        registry["counters"]["duplicates_prevented"] += 1
        return {
            "allowed": False,
            "reason": "ACTIVE_RESERVATION_COLLISION",
            "fingerprint": fp,
            "matched_id": registry["reservations"][fp].get("exp_id"),
            "similarity": 1.0,
        }

    # 2. Exact canonical fingerprint check.
    if fp in registry.get("entries", {}):
        prev = registry["entries"][fp]
        registry["counters"]["duplicates_prevented"] += 1
        return {
            "allowed": False,
            "reason": "DUPLICATE_FINGERPRINT",
            "fingerprint": fp,
            "matched_id": prev.get("id"),
            "matched_status": prev.get("status"),
            "similarity": 1.0,
        }

    # 3. Semantic similarity check across all prior mechanisms/hypotheses.
    cand_toks = semantic_tokens(spec)
    best_sim = 0.0
    best_entry: Optional[Dict[str, Any]] = None
    for entry in registry.get("entries", {}).values():
        prev_toks = set(entry.get("semantic_tokens", ()))
        sim = semantic_similarity(cand_toks, prev_toks)
        if sim > best_sim:
            best_sim = sim
            best_entry = entry

    if best_sim >= threshold and best_entry is not None:
        if best_entry.get("do_not_repeat") and not has_material_justification:
            registry["counters"]["semantic_duplicates_prevented"] += 1
            return {
                "allowed": False,
                "reason": "DO_NOT_REPEAT_REJECTED_MECHANISM",
                "fingerprint": fp,
                "matched_id": best_entry.get("id"),
                "similarity": round(best_sim, 4),
            }
        if not has_material_justification:
            registry["counters"]["semantic_duplicates_prevented"] += 1
            return {
                "allowed": False,
                "reason": "DUPLICATE_SEMANTIC",
                "fingerprint": fp,
                "matched_id": best_entry.get("id"),
                "similarity": round(best_sim, 4),
            }

    if kind == "replication":
        registry["counters"]["replications_allowed"] += 1
    elif kind == "ablation":
        registry["counters"]["ablations_allowed"] += 1
    elif kind in ("followup", "confirmation", "repair"):
        registry["counters"]["followups_allowed"] += 1

    return {
        "allowed": True,
        "reason": "UNIQUE" if best_sim < threshold else f"JUSTIFIED_{kind.upper()}",
        "fingerprint": fp,
        "matched_id": best_entry.get("id") if best_entry else None,
        "similarity": round(best_sim, 4),
    }


def reserve_atomic(
    registry: Dict[str, Any],
    spec: Dict[str, Any],
    *,
    run_id: str,
    owner: str = "frontier-autonomy",
    ttl_s: float = 900.0,
    now: Optional[float] = None,
) -> Dict[str, Any]:
    """Check deduplication and atomically place a TTL-bounded reservation."""
    ts = time.time() if now is None else float(now)
    verdict = check_duplicate(registry, spec, now=ts)
    if not verdict["allowed"]:
        return verdict
    fp = verdict["fingerprint"]
    registry.setdefault("reservations", {})[fp] = {
        "exp_id": spec["id"],
        "fingerprint": fp,
        "run_id": str(run_id),
        "owner": str(owner),
        "reserved_at": ts,
        "lease_expires_at": ts + float(ttl_s),
        "kind": str(spec.get("kind", "novel")),
    }
    return {**verdict, "reserved": True, "lease_expires_at": ts + float(ttl_s)}


def complete_reservation(
    registry: Dict[str, Any],
    spec: Dict[str, Any],
    *,
    status: str,
    run_id: str,
    do_not_repeat: bool = False,
    now: Optional[float] = None,
) -> str:
    """Release an active reservation and permanently record the experiment fingerprint."""
    ts = time.time() if now is None else float(now)
    fp = canonical_fingerprint(spec)
    registry.get("reservations", {}).pop(fp, None)
    registry.setdefault("entries", {})[fp] = {
        "id": spec["id"],
        "fingerprint": fp,
        "semantic_tokens": sorted(semantic_tokens(spec)),
        "status": str(status),
        "track": str(spec.get("track", "")),
        "mechanism": str(spec.get("mechanism", "")),
        "tier": str(spec.get("tier", "")),
        "kind": str(spec.get("kind", "novel")),
        "parent_hypothesis_id": spec.get("parent_hypothesis_id"),
        "source_ref": f"run:{run_id}",
        "do_not_repeat": bool(do_not_repeat),
        "recorded_at": ts,
    }
    return fp
