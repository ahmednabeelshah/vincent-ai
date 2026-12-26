"""Unified resumable autonomous benchmark engine (Stages A through G)."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from .cache import ResultCache, make_cache_key
from .compatibility import build_compatibility_matrix, evaluate_stack_compatibility
from .kernels import PROBES, detect_hardware_profile
from .native_runner import (
    DEFAULT_CONFIRMATION_SEEDS,
    MethodBenchmarkFn,
    StackSeedTrainFn,
    run_stage_c_native_methods,
    run_stage_f_five_seed_confirmation,
)
from .registry import build_master_registry, build_source_coverage_audit

CONFIRMATION_SEEDS = list(DEFAULT_CONFIRMATION_SEEDS)

# Recovered verified native baselines from docs/research_intelligence/UNIFIED_EXECUTION_RECEIPTS_20261225.md
RECOVERED_BASELINES = {
    "v9b_reference": {
        "total_semantic_coefficients": 617_426_443,
        "trainable_coefficients": 73_586_059,
        "frozen_coefficients": 543_840_384,
        "peer_banks": 27,
        "expansion_blocks": 56,
        "restore_time_s": 9.229,
        "peak_rss_mib": 1309.3,
        "source": "docs/research_intelligence/UNIFIED_EXECUTION_RECEIPTS_20261225.md#Section-2",
    },
    "batch3_terminal": {
        "job_id": "944927129470496",
        "run_id": "421849029666980",
        "status": "TERMINATED/SUCCESS",
        "control_u2": {"s_per_step": 20.552, "content": 0.6099, "copy": 0.4959, "derive": 0.5959, "ret_ce": 3.6811, "tf_ce": 0.3261},
        "retention_u1": {"s_per_step": 28.483, "content": 0.5842, "copy": 0.4467, "derive": 0.5566, "ret_ce": 0.9615, "tf_ce": 0.3978},
        "work_remaining": 1,
        "source": "docs/research_intelligence/UNIFIED_EXECUTION_RECEIPTS_20261225.md#Section-3",
    },
    "fpoc_synthetic": {
        "run_id": "51438394449",
        "unfolded_ms_per_tok": 120.413,
        "folded_ms_per_tok": 12.978,
        "speedup": 9.278,
        "greedy_match": "32/32",
        "max_abs_diff": 5.96e-7,
        "actual_model": False,
        "source": "HANDOFF.md",
    },
    "four_source_ws3_2seed": {
        "deepseek_1214_eval_ce_delta_seed0": -0.0017,
        "deepseek_1214_eval_ce_delta_seed1": -0.0019,
        "qwen4_bank28_eval_ce_delta_seed0": -0.0018,
        "qwen4_bank28_eval_ce_delta_seed1": -0.0020,
        "combined_seed0_eval_ce_delta": -0.0051,
        "promoted": False,
        "source": "docs/research_intelligence/UNIFIED_EXECUTION_RECEIPTS_20261225.md#Section-4",
    },
}

# Candidate stacks evaluated via successive halving in Stage E (no naive multiplication).
CANDIDATE_STACKS: List[Dict[str, Any]] = [
    {"stack_id": "STACK-01-EXACT-CORE", "methods": ["OPT-001", "OPT-009", "OPT-018", "OPT-033"]},
    {"stack_id": "STACK-02-EXACT-PLUS-OPT-COMP", "methods": ["OPT-001", "OPT-009", "OPT-018", "OPT-029", "OPT-033"]},
    {"stack_id": "STACK-03-COMPILED-DIRECT", "methods": ["OPT-003", "OPT-005", "OPT-029", "OPT-033"]},
    {"stack_id": "STACK-04-INFERENCE-EXACT", "methods": ["OPT-001", "OPT-002", "OPT-006", "OPT-009", "OPT-046", "OPT-049"]},
    {"stack_id": "STACK-05-SPARSE-ROUTED", "methods": ["OPT-001", "OPT-029", "OPT-033", "OPT-037", "OPT-038", "OPT-040"]},
    {"stack_id": "STACK-06-EXPANSION-128-256", "methods": ["OPT-001", "OPT-018", "OPT-029", "OPT-033", "OPT-042", "OPT-043"]},
    {"stack_id": "STACK-07-VERIFIED-INFER", "methods": ["OPT-001", "OPT-041", "OPT-047", "OPT-048", "OPT-052"]},
    {"stack_id": "STACK-08-CONFLICT-NEGATIVE", "methods": ["OPT-001", "OPT-003", "OPT-031", "OPT-032"]},
]


@dataclass
class EngineConfig:
    cache_dir: str = ".vincent_opt_cache"
    source_digest: str = "main"
    seed: int = 0
    stages: List[str] = field(default_factory=lambda: ["A", "B", "C", "D", "E", "F", "G"])
    native_checkpoint_dir: Optional[str] = None
    resume: bool = True
    halving_ratio: float = 0.5
    confirmation_seeds: List[int] = field(default_factory=lambda: list(CONFIRMATION_SEEDS))
    retention_eps: float = 0.05
    require_native_deps: bool = True


class UnifiedOptimizationEngine:
    """Resumable Stage A-G autonomous optimization benchmark engine."""

    def __init__(
        self,
        config: EngineConfig,
        *,
        method_runner: Optional[MethodBenchmarkFn] = None,
        stack_runner: Optional[StackSeedTrainFn] = None,
    ):
        self.config = config
        self.method_runner = method_runner
        self.stack_runner = stack_runner
        self.cache = ResultCache(config.cache_dir)
        self.registry = build_master_registry()
        self.audit = build_source_coverage_audit()
        self.compat = build_compatibility_matrix(self.registry)
        self.hw = detect_hardware_profile()

    def run(self) -> Dict[str, Any]:
        state = self.cache.load_state() if self.config.resume else {"schema_version": "1.0.0", "completed_stages": [], "stage_results": {}}
        runners = {
            "A": self._stage_a_baselines,
            "B": self._stage_b_screening,
            "C": self._stage_c_native_eval,
            "D": self._stage_d_interactions,
            "E": self._stage_e_successive_halving,
            "F": self._stage_f_five_seed_confirmation,
            "G": self._stage_g_scale_readiness,
        }
        for stage in self.config.stages:
            if stage not in runners:
                raise ValueError(f"Unknown stage: {stage}")
            if self.config.resume and stage in state["completed_stages"] and stage in state["stage_results"]:
                continue
            t0 = time.perf_counter()
            res = runners[stage](state)
            res["elapsed_ms"] = (time.perf_counter() - t0) * 1000.0
            state["stage_results"][stage] = res
            if stage not in state["completed_stages"]:
                state["completed_stages"].append(stage)
            self.cache.save_state(state)

        return {
            "schema_version": "1.0.0",
            "hardware_profile": self.hw,
            "source_digest": self.config.source_digest,
            "completed_stages": state["completed_stages"],
            "cache_entries": self.cache.count_entries(),
            "stage_results": state["stage_results"],
        }

    def _stage_a_baselines(self, _state: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "status": "COMPLETED",
            "deduplicated_method_count": self.registry["deduplicated_method_count"],
            "mandatory_checklist_covered": f"{self.registry['mandatory_checklist_covered']}/{self.registry['mandatory_checklist_count']}",
            "recovered_baselines": RECOVERED_BASELINES,
        }

    def _stage_b_screening(self, _state: Dict[str, Any]) -> Dict[str, Any]:
        outcomes: Dict[str, Dict[str, Any]] = {}
        summary = {"PASS": 0, "FAIL": 0, "INCONCLUSIVE": 0, "REUSED_PRIOR_RECEIPT": 0, "REJECTED_PRIOR": 0, "BLOCKED_NATIVE_OR_KERNEL": 0}
        for m in self.registry["methods"]:
            mid = m["method_id"]
            key = make_cache_key(
                mid, "B", {"probe": m.get("screening_probe")}, seed=self.config.seed,
                source_digest=self.config.source_digest, hardware_profile=self.hw["backend"],
            )
            cached = self.cache.get(key)
            if cached is not None and self.config.resume:
                outcomes[mid] = cached
                st = cached.get("status", "INCONCLUSIVE")
                summary[st] = summary.get(st, 0) + 1
                continue

            probe_name = m.get("screening_probe")
            if m["classification"] == "previously_rejected":
                res = {"method_id": mid, "status": "REJECTED_PRIOR", "reason": m["vincent_previous_results"], "measured": False}
            elif probe_name and probe_name in PROBES:
                p_out = PROBES[probe_name](self.config.seed)
                res = {"method_id": mid, **p_out}
            elif m["classification"] == "validated_on_vincent":
                res = {"method_id": mid, "status": "REUSED_PRIOR_RECEIPT", "reason": m["vincent_previous_results"], "measured": False}
            else:
                res = {
                    "method_id": mid,
                    "status": "BLOCKED_NATIVE_OR_KERNEL",
                    "reason": "Requires native 617M checkpoint or custom SIMD/GPU kernel execution on Databricks.",
                    "measured": False,
                }
            self.cache.put(key, res)
            outcomes[mid] = res
            st = res["status"]
            summary[st] = summary.get(st, 0) + 1

        return {"status": "COMPLETED", "summary_counts": summary, "outcomes": outcomes}

    def _stage_c_native_eval(self, state: Dict[str, Any]) -> Dict[str, Any]:
        b_outcomes = state.get("stage_results", {}).get("B", {}).get("outcomes", {})
        if b_outcomes:
            method_ids = [
                mid for mid, o in b_outcomes.items()
                if o.get("status") in ("PASS", "REUSED_PRIOR_RECEIPT", "BLOCKED_NATIVE_OR_KERNEL", "INCONCLUSIVE")
            ]
        else:
            method_ids = [
                m["method_id"]
                for m in self.registry["methods"]
                if m["classification"] != "previously_rejected"
            ]
        return run_stage_c_native_methods(
            method_ids=method_ids,
            checkpoint_dir=self.config.native_checkpoint_dir,
            cache=self.cache,
            source_digest=self.config.source_digest,
            seed=self.config.seed,
            resume=self.config.resume,
            method_runner=self.method_runner,
            require_deps=self.config.require_native_deps,
        )

    def _stage_d_interactions(self, _state: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "status": "COMPLETED",
            "pair_relation_counts": self.compat["pair_relation_counts"],
            "highlighted_pair_count": len(self.compat["highlighted_pairs"]),
            "stack_checks": [
                {"stack_id": s["stack_id"], **evaluate_stack_compatibility(s["methods"], self.compat)}
                for s in CANDIDATE_STACKS
            ],
        }

    def _stage_e_successive_halving(self, state: Dict[str, Any]) -> Dict[str, Any]:
        b_outcomes = state.get("stage_results", {}).get("B", {}).get("outcomes", {})
        d_checks = state.get("stage_results", {}).get("D", {}).get("stack_checks", [])
        check_by_id = {c["stack_id"]: c for c in d_checks}

        ranked: List[Dict[str, Any]] = []
        rejected: List[Dict[str, Any]] = []
        for s in CANDIDATE_STACKS:
            sid = s["stack_id"]
            chk = check_by_id.get(sid) or evaluate_stack_compatibility(s["methods"], self.compat)
            if not chk["compatible"]:
                rejected.append({"stack_id": sid, "reason": "CONFLICT", "conflicts": chk["conflicts"]})
                continue
            pass_cnt = sum(1 for mid in s["methods"] if b_outcomes.get(mid, {}).get("status") in ("PASS", "REUSED_PRIOR_RECEIPT"))
            syn_cnt = len(chk["synergistic_pairs"])
            ov_cnt = len(chk["overlapping_pairs"])
            score = round(pass_cnt * 1.0 + syn_cnt * 0.5 - ov_cnt * 0.25, 3)
            ranked.append({
                "stack_id": sid,
                "methods": s["methods"],
                "screening_pass_or_reused": pass_cnt,
                "synergies": syn_cnt,
                "overlaps": ov_cnt,
                "priority_score": score,
                "multiplicative_speedup_claimed": False,
            })
        ranked.sort(key=lambda r: r["priority_score"], reverse=True)
        keep_n = max(1, int(round(len(ranked) * self.config.halving_ratio)))
        return {
            "status": "COMPLETED",
            "round_0_candidates": len(ranked),
            "promoted_to_stage_f": ranked[:keep_n],
            "eliminated_stacks": ranked[keep_n:] + rejected,
            "note": "Ranking prioritizes conflict-free synergistic stacks for Databricks Stage F; no speedup is multiplied or claimed.",
        }

    def _stage_f_five_seed_confirmation(self, state: Dict[str, Any]) -> Dict[str, Any]:
        promoted = state.get("stage_results", {}).get("E", {}).get("promoted_to_stage_f", [])
        return run_stage_f_five_seed_confirmation(
            promoted_stacks=promoted,
            checkpoint_dir=self.config.native_checkpoint_dir,
            cache=self.cache,
            source_digest=self.config.source_digest,
            seeds=self.config.confirmation_seeds,
            retention_eps=self.config.retention_eps,
            resume=self.config.resume,
            stack_runner=self.stack_runner,
            require_deps=self.config.require_native_deps,
        )

    def _stage_g_scale_readiness(self, _state: Dict[str, Any]) -> Dict[str, Any]:
        """Estimate storage/RAM feasibility across 617M -> 1B -> 2B -> 10B -> 1T (stated assumptions)."""
        assumptions = {
            "adam_bytes_per_trainable_param": 16,
            "compressed_opt_bytes_per_param": 7,
            "dram_bw_gb_s": 20.0,
            "ssd_bw_gb_s": 3.0,
        }
        tiers = []
        for label, params in [("617M", 617_426_443), ("1B", 1_000_000_000), ("2B", 2_000_000_000), ("10B", 10_000_000_000), ("1T", 1_000_000_000_000)]:
            int8_gb = params / 1e9
            ternary_gb = params * 1.58 / 8 / 1e9
            dense_adam_gb = params * 16 / 1e9
            compressed_opt_gb = params * 7 / 1e9
            dense_tok_s_ceiling = assumptions["dram_bw_gb_s"] / max(int8_gb, 1e-6)
            tiers.append({
                "scale": label,
                "params": params,
                "int8_weights_gb": round(int8_gb, 3),
                "ternary_1_58b_weights_gb": round(ternary_gb, 3),
                "dense_fp32_adam_gb": round(dense_adam_gb, 3),
                "compressed_7b_opt_gb": round(compressed_opt_gb, 3),
                "dense_int8_dram_ceiling_tok_s": round(dense_tok_s_ceiling, 2),
                "fits_32gb_ram_dense_train": dense_adam_gb <= 24.0,
                "fits_32gb_ram_int8_infer": int8_gb <= 24.0,
            })
        return {
            "status": "COMPLETED_ANALYTICAL_GATE",
            "assumptions": assumptions,
            "tiers": tiers,
            "measured_on_hardware": False,
        }
