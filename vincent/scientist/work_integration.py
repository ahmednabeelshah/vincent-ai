"""Sections 10 & 11: Unified Phase 1/2/3 Integration Adapter & Actual-617M Experiment Packages.

Maintains verified lineage across Phases 1, 2, and 3 under unified primary ownership:
  - Encodes ALL 3 verified actual private CPU runs (`428409781880058`, `697849198775270`,
    and completed full-local continuation `468794554374217`) and enforces strict
    duplicate-submission refusal (`assert_not_duplicate_private_run`).
  - Explicitly distinguishes engineering parity findings from intelligence acquisition
    claims (`intelligence_improvement_claimed=False`).
  - Produces reviewed, self-contained Actual-617M Experiment Packages (Tracks A–F)
    conforming to `WorkIntegrationEnvelope` (`vri-work-phase3-contract-v1`) and
    `PRIVATE_OPERATIONAL_CONTRACT_1_1.md`.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Tuple

from .contracts import (
    CANONICAL_NATIVE_BANKS,
    CANONICAL_NATIVE_BLOCKS,
    CANONICAL_NATIVE_PARAM_COUNT,
    WORK_INTEGRATION_CONTRACT_VERSION,
    ImmutableAcceptancePolicy,
    require,
    stable_digest,
)

PRIOR_VERIFIED_ACTUAL_RUNS: Dict[str, Dict[str, Any]] = {
    "428409781880058": {
        "run_id": 428409781880058,
        "scope": "private_actual_decision_diagnostic_zero_update",
        "status": "TERMINATED/SUCCESS",
        "application_status": "UNIFIED_DECISION_PROBE_COMPLETE",
        "optimizer_steps": 0,
        "parent_unchanged": True,
        "findings": {
            "train_only_pairs": 4,
            "decisions": 8,
            "top1_correct": 0,
            "mean_rank": 39.375,
            "centered_margin": 0.0139478,
            "gradient_norm_range_ratio": 202.47,
            "largest_gradient_bank_negative_omission": True,
            "avoid_gradient_only_bank_ranking": True,
        },
        "intelligence_improvement_claimed": False,
        "do_not_repeat": True,
    },
    "697849198775270": {
        "run_id": 697849198775270,
        "scope": "private_actual_native_content_history_zero_update_engineering",
        "status": "TERMINATED/SUCCESS",
        "application_status": "UNIFIED_CONTENT_ACTUAL_ENGINEERING_COMPLETE",
        "optimizer_steps": 0,
        "parent_unchanged": True,
        "findings": {
            "parent_banks": 27,
            "parent_blocks": 56,
            "extension_parameters": 16642,
            "disabled_and_initial_enabled_bitwise_identical": True,
            "reference_argmax_agreement": "8/8",
            "max_abs_logit_drift": 6.67572e-6,
            "peak_rss_bytes": 2402709504,
            "cached_speedup_prefix8": 1.584,
            "cached_speedup_prefix12": 1.827,
            "timings_exclude_reference_audit_overhead": True,
        },
        "intelligence_improvement_claimed": False,
        "do_not_repeat": True,
    },
    "468794554374217": {
        "run_id": 468794554374217,
        "job_id": 64021447070998,
        "task_run_id": 105268123664581,
        "source_commit": "f5b9df722f166c3bd2cfcd8cec8a248869c4d436",
        "scope": "private_actual_full_local_numeric_continuation",
        "status": "TERMINATED/SUCCESS",
        "application_status": "UNIFIED_FULL_LOCAL_ACTUAL_CONTINUATION_COMPLETE",
        "optimizer_steps": 3,
        "parent_unchanged": True,
        "findings": {
            "full_parameters": 617426443,
            "logical_tensors": 520,
            "checkpoint_bytes": 7409492036,
            "checkpoint_shards": 317,
            "segments": 977,
            "remote_bytes_written": 0,
            "weights_moments_clocks_rng_exact": True,
            "next_update_exact": True,
            "peak_rss_bytes": 3347021824,
            "elapsed_s": 533.9815,
            "save_seconds": 112.0013,
            "restore_seconds": 53.8896,
            "synthetic_stress_only": True,
        },
        "intelligence_improvement_claimed": False,
        "do_not_repeat": True,
    },
}

# Kept as None now that run 468794554374217 is independently verified TERMINATED/SUCCESS.
IN_FLIGHT_PRIVATE_RUN_REFERENCE: Optional[Dict[str, Any]] = None


@dataclass(frozen=True)
class Actual617MExperimentPackage:
    """Reviewed executable experiment specification for Actual-617M CPU execution."""

    package_id: str
    track: str
    title: str
    objective_kind: str
    target_branch_interfaces: Tuple[str, ...]
    reused_actual_findings: Tuple[str, ...]
    controls: Tuple[str, ...]
    retention_protection_mechanism: str
    falsification_gates: Tuple[str, ...]
    prerequisites: Tuple[str, ...]
    compute_constraints: Dict[str, Any]
    acceptance_policy_digest: str
    auto_promote: bool = False
    indefinite_scheduling: bool = False
    owner_approval_required: bool = True
    package_sha256: str = ""

    def __post_init__(self) -> None:
        require(self.auto_promote is False, "Auto-promotion prohibited")
        require(self.indefinite_scheduling is False, "Indefinite scheduling prohibited")
        require(self.owner_approval_required is True, "Owner approval required")
        if not self.package_sha256:
            body = {k: v for k, v in asdict(self).items() if k != "package_sha256"}
            object.__setattr__(self, "package_sha256", stable_digest(body))

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class Phase12IntegrationAdapter:
    """Bridges Phase 3 Autonomous Scientist with Phase 1/2 native infrastructure under unified ownership."""

    CONTRACT_VERSION = WORK_INTEGRATION_CONTRACT_VERSION
    PHASE12_BRANCH = "research/vincent-integrated-intelligence"

    def __init__(self, *, policy: Optional[ImmutableAcceptancePolicy] = None) -> None:
        self.policy = policy or ImmutableAcceptancePolicy()

    def assert_not_duplicate_private_run(self, proposed_scope: str) -> Dict[str, Any]:
        """Refuse re-running any already completed actual private engineering workload."""
        for rid, rec in PRIOR_VERIFIED_ACTUAL_RUNS.items():
            if rec["scope"] == proposed_scope and rec.get("do_not_repeat"):
                raise ValueError(
                    f"Duplicate private execution refused: scope '{proposed_scope}' already completed in run {rid}. "
                    "Reuse verified receipt instead."
                )
        return {"duplicate_check_passed": True, "prior_runs_checked": sorted(PRIOR_VERIFIED_ACTUAL_RUNS)}

    def build_actual_617m_experiment_packages(
        self,
        *,
        best_retention_mechanism: str,
        best_arch_graph_digest: str,
        best_math_formula: str,
    ) -> List[Actual617MExperimentPackage]:
        """Generate all 6 reviewed Actual-617M experiment packages (Tracks A–F)."""
        p_sha = self.policy.digest()
        common_compute = {
            "accelerator": "CPU",
            "paid_compute": False,
            "external_llm_api": False,
            "canonical_parameters": CANONICAL_NATIVE_PARAM_COUNT,
            "canonical_banks": CANONICAL_NATIVE_BANKS,
            "canonical_blocks": CANONICAL_NATIVE_BLOCKS,
            "immutable_parent_verified": True,
            "free_cpu_route": "research-cpu-v1",
            "verified_local_full_state_baseline_run": 468794554374217,
        }
        common_prereqs = (
            "Verify distinct independent verifier principal & sealed non-overlapping acceptance panel",
            "Verify approved dataset rights/quarantine clearance (0 unapproved external shards)",
            "Verify remote CAS durable capacity & zero-transfer admission before persistent candidate publication",
        )

        return [
            Actual617MExperimentPackage(
                package_id="actual-617m-track-A-intelligence",
                track="A",
                title="Actual 617M Intelligence Acquisition via Combined Answer-Focused Distillation + First-Divergence Credit",
                objective_kind="combined_distill_first_divergence_credit",
                target_branch_interfaces=(
                    "vincent/neural_fusion/decision_credit.py::freeze_pairs",
                    "vincent/neural_fusion/decision_credit.py::credit_loss",
                    "vincent/scientist/distill_credit_research.py::train_combined_distill_credit",
                    "bridge/native_cas_journal.py::CASJournal",
                ),
                reused_actual_findings=(
                    "428409781880058 (0/8 top-1, avoid gradient-only bank selection)",
                    "468794554374217 (full 617M exact weights/moments/clocks/RNG continuation verified, 3.35GB peak RSS)",
                ),
                controls=("conventional_native_ce", "shuffled_foil_control"),
                retention_protection_mechanism=best_retention_mechanism,
                falsification_gates=(
                    "Paired arm beats BOTH conventional CE and matched shuffled-foil control on fresh generated answers",
                    "retention_delta >= -0.02 across >= 2 seeds",
                    "immutable parent unchanged",
                ),
                prerequisites=common_prereqs,
                compute_constraints=common_compute,
                acceptance_policy_digest=p_sha,
            ),
            Actual617MExperimentPackage(
                package_id="actual-617m-track-B-retention",
                track="B",
                title="Actual 617M Knowledge Retention & Compositional Generalization",
                objective_kind="retention_preserving_plasticity",
                target_branch_interfaces=(
                    "vincent/scientist/distill_credit_research.py::CombinedDistillCreditLab",
                    "bridge/native_cas_journal.py::RootRegistry",
                ),
                reused_actual_findings=(
                    "428409781880058 (decision diagnostic)",
                    "468794554374217 (exact local 520-tensor full-state continuation)",
                ),
                controls=("parent_output_distillation", "first_divergence_credit"),
                retention_protection_mechanism=best_retention_mechanism,
                falsification_gates=(
                    "retention_delta >= -0.02 on sealed retention panel",
                    "compositional_generalization and OOD accuracy improve over untrained 617M baseline",
                ),
                prerequisites=common_prereqs,
                compute_constraints=common_compute,
                acceptance_policy_digest=p_sha,
            ),
            Actual617MExperimentPackage(
                package_id="actual-617m-track-C-architecture",
                track="C",
                title="Actual 617M Native Architecture Invention (Zero-Init Dynamic Primitive Attachment)",
                objective_kind="invented_architecture_native_attachment",
                target_branch_interfaces=(
                    "vincent/scientist/arch_invention.py::ExpandableInventedModule",
                    "vincent/factory/compiler.py::ArchitectureCompiler.attach_to_native",
                ),
                reused_actual_findings=(
                    "697849198775270 (27-bank/56-block zero-init attachment parity, 16,642 ext params)",
                    "468794554374217 (exact 617M local continuation verified)",
                ),
                controls=("unexpanded_617m_matched_steps", "parameter_matched_residual_extension"),
                retention_protection_mechanism=best_retention_mechanism,
                falsification_gates=(
                    f"Candidate graph {best_arch_graph_digest[:12]} preserves step-0 logits <= 1e-6",
                    "Beats parameter-matched featureless residual control on fresh confirmation panel",
                ),
                prerequisites=common_prereqs,
                compute_constraints=common_compute,
                acceptance_policy_digest=p_sha,
            ),
            Actual617MExperimentPackage(
                package_id="actual-617m-track-D-math",
                track="D",
                title="Actual 617M Discovered Mathematical Mechanism Evaluation",
                objective_kind="non_degenerate_discovered_math_law",
                target_branch_interfaces=(
                    "vincent/scientist/math_invention.py::AdvancedMathInventor",
                ),
                reused_actual_findings=(
                    "50239783251 negative result preserved: activation advmath-aceb9c939243 lost to Tanh (0.6524 vs 0.5661 MSE)",
                ),
                controls=("standard_silu_residual", "standard_tanh_residual", "standard_adamw"),
                retention_protection_mechanism=best_retention_mechanism,
                falsification_gates=(
                    f"Discovered law '{best_math_formula}' passes finite gradient & non-degeneracy checks",
                    "Beats strongest established baseline (SiLU/Tanh/AdamW) with equal or lower CPU cost",
                ),
                prerequisites=common_prereqs,
                compute_constraints=common_compute,
                acceptance_policy_digest=p_sha,
            ),
            Actual617MExperimentPackage(
                package_id="actual-617m-track-E-compute",
                track="E",
                title="Actual 617M Computational Efficiency & Exact Segmented Custody",
                objective_kind="prefix_cache_and_exact_segmented_custody",
                target_branch_interfaces=(
                    "experiments/vincent_unified/content_history.py",
                    "bridge/native_cas_journal.py",
                    "vincent/scientist/algo_engineering.py::ComputeEngineeringLab",
                ),
                reused_actual_findings=(
                    "697849198775270 (1.584x-1.827x cached speedup on 2 short prefixes; 8/8 argmax parity)",
                    "468794554374217 (7.409GB / 317 shards / 977 segments exact local save 112.0s / restore 53.9s)",
                ),
                controls=("exact_full_prefix_reference", "monolithic_checkpoint_reference"),
                retention_protection_mechanism="exact_state_custody_zero_drift",
                falsification_gates=(
                    "Bit-exact weight/moment/clock/RNG restoration & next-update match",
                    "Approximate codecs strictly separated from exact-state custody",
                ),
                prerequisites=common_prereqs,
                compute_constraints=common_compute,
                acceptance_policy_digest=p_sha,
            ),
            Actual617MExperimentPackage(
                package_id="actual-617m-track-F-expansion",
                track="F",
                title="Actual >617M Function-Preserving Progressive Expansion",
                objective_kind="beyond_617m_capacity_expansion",
                target_branch_interfaces=(
                    "vincent/factory/expansion.py::ProgressiveExpansionEngine",
                    "vincent/scientist/arch_invention.py::ExpandableArchitectureInventor.project_beyond_617m_scaling",
                ),
                reused_actual_findings=(
                    "697849198775270 (27-bank/56-block base verified)",
                    "468794554374217 (3.347GB peak RSS for 617M FP32 local full-state)",
                ),
                controls=("unexpanded_617m_matched_compute",),
                retention_protection_mechanism=best_retention_mechanism,
                falsification_gates=(
                    "arbitrary_parameter_ceiling is None",
                    "Demonstrated capacity saturation on 617M baseline prior to expansion",
                    "Exact step-0 preservation + retention_delta >= -0.02 + verified free-CPU RAM/storage feasibility",
                ),
                prerequisites=common_prereqs,
                compute_constraints=common_compute,
                acceptance_policy_digest=p_sha,
            ),
        ]

    def export_integration_summary(
        self,
        *,
        best_retention_mechanism: str,
        best_arch_graph_digest: str,
        best_math_formula: str,
    ) -> Dict[str, Any]:
        pkgs = self.build_actual_617m_experiment_packages(
            best_retention_mechanism=best_retention_mechanism,
            best_arch_graph_digest=best_arch_graph_digest,
            best_math_formula=best_math_formula,
        )
        return {
            "contract_version": self.CONTRACT_VERSION,
            "phase12_branch": self.PHASE12_BRANCH,
            "primary_owner": "gemini_unified_phases_1_2_3",
            "chatgpt_work_status": "discontinued",
            "reused_verified_actual_runs": PRIOR_VERIFIED_ACTUAL_RUNS,
            "in_flight_private_run": IN_FLIGHT_PRIVATE_RUN_REFERENCE,
            "duplicate_private_execution_blocked": True,
            "actual_617m_packages": [p.to_dict() for p in pkgs],
        }
