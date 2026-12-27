"""Pairwise compatibility matrix and safe stack composition evaluator.

Prevents naive multiplication of overlapping speedups and enforces explicit
conflict/dependency checks before Stage D/E/F combination experiments.
"""

from __future__ import annotations

from typing import Any, Dict, List, Set, Tuple

from .registry import build_master_registry

# Relations:
#   CONFLICT    - mathematically or operationally mutually exclusive
#   OVERLAPPING - compatible but target the same bottleneck (do NOT multiply speedups)
#   SYNERGISTIC - target distinct bottlenecks (e.g. compute vs optimizer RAM vs active banks)
#   CONDITIONAL - compatible only when specific preconditions hold (e.g. linear gate, verifier)
#   COMPATIBLE  - safely composable without known interference
RELATION_PRIORITY = {
    "CONFLICT": 5,
    "OVERLAPPING": 4,
    "CONDITIONAL": 3,
    "SYNERGISTIC": 2,
    "COMPATIBLE": 1,
}

# Explicit high-signal pairwise rules (symmetric).
_EXPLICIT_PAIRS: Dict[Tuple[str, str], Tuple[str, str]] = {
    ("OPT-001", "OPT-003"): ("CONFLICT", "Exact bridge folding retains bridges; direct compiled training discards them."),
    ("OPT-001", "OPT-020"): ("CONFLICT", "Ternary QAT changes frozen/linear weights; breaks exact FP32 folding parity unless refolded per step."),
    ("OPT-031", "OPT-032"): ("CONFLICT", "Synchronous AllReduce and staleness-bounded async/DiLoCo are mutually exclusive sync protocols."),
    ("OPT-022", "OPT-026"): ("CONFLICT", "Selective backward conflicts with forward-only zeroth-order replacement."),
    ("OPT-022", "OPT-027"): ("CONFLICT", "Selective backward conflicts with local predictive-coding relaxation rule."),
    ("OPT-001", "OPT-012"): ("OVERLAPPING", "Both reduce linear bank matmul time; measure end-to-end instead of multiplying speedups."),
    ("OPT-001", "OPT-011"): ("OVERLAPPING", "Both reduce frozen INT8 dequant/matmul cost; measure combined gain directly."),
    ("OPT-001", "OPT-014"): ("OVERLAPPING", "Folded PyTorch vs native SIMD C kernel both accelerate the same bank matmuls."),
    ("OPT-011", "OPT-012"): ("OVERLAPPING", "INT8 and BF16 target the same GEMM precision/bandwidth bottleneck."),
    ("OPT-046", "OPT-051"): ("OVERLAPPING", "LVPA and LR-KV-SR both compress KV cache representations."),
    ("OPT-001", "OPT-009"): ("SYNERGISTIC", "Artifact cache eliminates repeated fold compilation startup cost."),
    ("OPT-001", "OPT-018"): ("SYNERGISTIC", "Larger effective batches amortize fixed per-update fold/unfold cost."),
    ("OPT-001", "OPT-029"): ("SYNERGISTIC", "Folding lowers compute while compressed optimizer lowers resident RAM."),
    ("OPT-001", "OPT-033"): ("SYNERGISTIC", "Folding recovers throughput lost by retention anchoring (Batch 3 +35-39% step penalty)."),
    ("OPT-012", "OPT-016"): ("SYNERGISTIC", "BF16 lowers compute/activations while selective checkpointing bounds peak RSS."),
    ("OPT-029", "OPT-030"): ("SYNERGISTIC", "Low-rank optimizer compression reduces bytes paged to/from SSD."),
    ("OPT-037", "OPT-038"): ("SYNERGISTIC", "CKA specialization gating prevents destructive collapse in conditional bank routing."),
    ("OPT-037", "OPT-049"): ("SYNERGISTIC", "mmap + selective streaming keeps large sparse bank sets within RAM."),
    ("OPT-041", "OPT-052"): ("SYNERGISTIC", "Verifier gate (VGAD) makes adaptive depth correctness-safe on verifiable tasks."),
    ("OPT-042", "OPT-043"): ("SYNERGISTIC", "Function-preserving zero-init enables safe 128->256 core widening."),
    ("OPT-002", "OPT-037"): ("CONDITIONAL", "ASODD is exact only for linear mixtures and binary/binned gates."),
    ("OPT-040", "OPT-059"): ("SYNERGISTIC", "Null-bypass routing complements PCA-aligned dual-ridge donor overlays."),
}


def _pair_relation(a: Dict[str, Any], b: Dict[str, Any]) -> Tuple[str, str]:
    aid, bid = a["method_id"], b["method_id"]
    if aid == bid:
        return ("SELF", "Same method.")
    key = (min(aid, bid), max(aid, bid))
    if key in _EXPLICIT_PAIRS:
        return _EXPLICIT_PAIRS[key]
    if bid in a.get("conflicts_with", []) or aid in b.get("conflicts_with", []):
        return ("CONFLICT", "Declared conflict in method registry.")
    if a.get("classification") == "previously_rejected" or b.get("classification") == "previously_rejected":
        return ("CONDITIONAL", "One method was previously rejected; require explicit repair hypothesis.")
    atags: Set[str] = set(a.get("compatibility_tags", []))
    btags: Set[str] = set(b.get("compatibility_tags", []))
    if ("low_precision" in atags and "low_precision" in btags) or ("kv_cache" in atags and "kv_cache" in btags):
        return ("OVERLAPPING", "Shared bottleneck category; never multiply individual speedups.")
    if ("exact_fold" in atags and "optimizer" in btags) or ("kernel" in atags and "memory_saving" in btags):
        return ("SYNERGISTIC", "Distinct bottlenecks (compute vs optimizer/memory).")
    return ("COMPATIBLE", "No known conflict; validate interaction experimentally.")


def build_compatibility_matrix(registry: Dict[str, Any] | None = None) -> Dict[str, Any]:
    """Build a symmetric pairwise compatibility matrix for all registry methods."""
    reg = registry if registry is not None else build_master_registry()
    methods = reg["methods"]
    ids = [m["method_id"] for m in methods]
    matrix: Dict[str, Dict[str, str]] = {mid: {} for mid in ids}
    rationale: List[Dict[str, str]] = []
    counts: Dict[str, int] = {}

    for i, a in enumerate(methods):
        matrix[a["method_id"]][a["method_id"]] = "SELF"
        for j in range(i + 1, len(methods)):
            b = methods[j]
            rel, why = _pair_relation(a, b)
            matrix[a["method_id"]][b["method_id"]] = rel
            matrix[b["method_id"]][a["method_id"]] = rel
            counts[rel] = counts.get(rel, 0) + 1
            if rel in ("CONFLICT", "OVERLAPPING", "SYNERGISTIC"):
                rationale.append(
                    {
                        "a": a["method_id"],
                        "b": b["method_id"],
                        "relation": rel,
                        "reason": why,
                    }
                )

    return {
        "schema_version": "1.0.0",
        "method_count": len(ids),
        "method_ids": ids,
        "pair_relation_counts": counts,
        "highlighted_pairs": rationale,
        "matrix": matrix,
    }


def evaluate_stack_compatibility(
    method_ids: List[str],
    compat_matrix: Dict[str, Any],
) -> Dict[str, Any]:
    """Check whether a candidate stack of methods is conflict-free and flag overlaps."""
    matrix = compat_matrix["matrix"]
    conflicts: List[Dict[str, str]] = []
    overlaps: List[Dict[str, str]] = []
    synergies: List[Dict[str, str]] = []
    unique_ids = list(dict.fromkeys(method_ids))

    for i, a in enumerate(unique_ids):
        for j in range(i + 1, len(unique_ids)):
            b = unique_ids[j]
            rel = matrix.get(a, {}).get(b, "COMPATIBLE")
            if rel == "CONFLICT":
                conflicts.append({"a": a, "b": b})
            elif rel == "OVERLAPPING":
                overlaps.append({"a": a, "b": b})
            elif rel == "SYNERGISTIC":
                synergies.append({"a": a, "b": b})

    return {
        "method_ids": unique_ids,
        "compatible": len(conflicts) == 0,
        "conflicts": conflicts,
        "overlapping_pairs": overlaps,
        "synergistic_pairs": synergies,
        "allow_multiplicative_speedup_estimate": False,
        "note": "Always measure composed stack end-to-end; never multiply overlapping speedups.",
    }
