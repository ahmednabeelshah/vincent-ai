"""Section 12: Four Genuine Research Programmes for Vincent Autonomous Scientist.

Defines four substantive, open-ended research programmes (no predetermined solutions)
ready for both public CPU exploration and native 617.43M integration via ChatGPT Work:
  - Programme A — Neural Intelligence (reasoning, compositional generalization, unseen structures; trading-first)
  - Programme B — Architecture Invention (memory, propagation, cross-bank communication, adaptive depth/routing)
  - Programme C — Computational Engineering (training/inference acceleration, memory reduction, exact numerics)
  - Programme D — Progressive Intelligence Expansion (>617,426,443 params, retention-safe, compute-feasible)

Trading intelligence is explicitly preserved as Vincent's first specialization,
followed by broader general-purpose intelligence.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Tuple

from .contracts import (
    CANONICAL_NATIVE_BANKS,
    CANONICAL_NATIVE_BLOCKS,
    CANONICAL_NATIVE_PARAM_COUNT,
    SCIENTIST_SCHEMA_VERSION,
    stable_digest,
)


@dataclass(frozen=True)
class ResearchProgrammeSpec:
    """Formal specification of a multi-cycle autonomous scientific research programme."""

    programme_id: str
    code: str  # "A" | "B" | "C" | "D"
    title: str
    specialization_phase: str  # "trading_first" | "general_intelligence"
    open_scientific_questions: Tuple[str, ...]
    target_domains: Tuple[str, ...]
    retention_domains: Tuple[str, ...]
    required_controls: Tuple[str, ...]
    primary_metrics: Tuple[str, ...]
    falsification_gates: Tuple[str, ...]
    native_integration_hook: str
    predetermined_solution_assumed: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def digest(self) -> str:
        return stable_digest(self.to_dict())


def build_four_research_programmes() -> Dict[str, ResearchProgrammeSpec]:
    """Instantiate Programmes A, B, C, and D with trading-first priority preserved."""
    prog_a = ResearchProgrammeSpec(
        programme_id="prog-A-neural-intelligence",
        code="A",
        title="Programme A — Neural Intelligence (Trading-First & General Reasoning)",
        specialization_phase="trading_first",
        open_scientific_questions=(
            "Which inductive biases and trace-structured objectives improve compositional & OOD reasoning without degrading retained domains?",
            "Can discovered memory-gating laws outperform conventional replay on trading PnL/risk arithmetic and counterfactual causal chains?",
        ),
        target_domains=("trading", "causal", "composition", "conflicting"),
        retention_domains=("logic", "arithmetic"),
        required_controls=("conventional_unexpanded", "parameter_matched_residual", "fixed_search", "random_search"),
        primary_metrics=("fresh_confirmation_accuracy", "ood_accuracy", "counterfactual_consistency", "retention_delta"),
        falsification_gates=(
            "excess_over_strongest_control >= 0.02 on fresh confirmation panel",
            "retention_delta >= -0.02 across >= 2 seeds",
            "holm_adjusted_p <= 0.10",
        ),
        native_integration_hook="vincent.factory.orchestrator.NativeUnifiedBridge",
    )

    prog_b = ResearchProgrammeSpec(
        programme_id="prog-B-architecture-invention",
        code="B",
        title="Programme B — Autonomous Architecture Invention",
        specialization_phase="trading_first",
        open_scientific_questions=(
            "Can dynamically discovered composite primitives (cross-bank mixers, error-verification gates, latent routers) beat static cognitive templates?",
            "Which math-discovered activation/stability equations preserve gradient health across multi-hop depths?",
        ),
        target_domains=("causal", "relational", "contextual", "trading"),
        retention_domains=("logic",),
        required_controls=("conventional_unexpanded", "parameter_matched_residual", "fixed_search", "random_search"),
        primary_metrics=("fresh_confirmation_accuracy", "excess_over_strong_control", "step0_logit_preservation", "gain_per_cpu_second"),
        falsification_gates=(
            "max_abs_step0_logit_diff <= 1e-6 on 27-bank/56-block VincentNativeLM",
            "discovered primitive must beat parameter-matched featureless residual control",
        ),
        native_integration_hook="vincent.scientist.arch_invention.ExpandableArchitectureInventor.verify_native_617m_topology_compatibility",
    )

    prog_c = ResearchProgrammeSpec(
        programme_id="prog-C-computational-engineering",
        code="C",
        title="Programme C — Computational Engineering Research",
        specialization_phase="general_intelligence",
        open_scientific_questions=(
            "Which restricted-IR CPU algorithms (prefix cache reuse, microbatch chunking, blockwise int8 moment codecs, sparse participation) reduce wall time or peak RAM while keeping numeric drift below strict bounds?",
            "Do fused CPU kernels outperform PyTorch reference BLAS on Vincent's actual tensor widths, or should they be honestly rejected?",
        ),
        target_domains=("algorithmic", "trading"),
        retention_domains=("logic",),
        required_controls=("exact_dense_reference_cpu",),
        primary_metrics=("speedup_ratio", "memory_reduction_ratio", "max_abs_error", "security_audit_passed"),
        falsification_gates=(
            "static AST security audit passed",
            "max_abs_error <= algorithm_tolerance",
            "measured speedup >= 1.15x OR memory_reduction >= 1.5x",
        ),
        native_integration_hook="vincent.scientist.algo_engineering.ComputeEngineeringLab",
    )

    prog_d = ResearchProgrammeSpec(
        programme_id="prog-D-progressive-expansion",
        code="D",
        title="Programme D — Progressive Intelligence Expansion Beyond 617M Parameters",
        specialization_phase="trading_first",
        open_scientific_questions=(
            f"Under what capacity-saturation and retention conditions does expanding beyond {CANONICAL_NATIVE_PARAM_COUNT:,} parameters ({CANONICAL_NATIVE_BANKS} banks, {CANONICAL_NATIVE_BLOCKS} blocks) justify its free-CPU/RAM/storage cost?",
            "Can function-preserving expansion + anchor protection prevent forgetting while scaling trading-first and general reasoning capacity?",
        ),
        target_domains=("trading", "scientific", "planning", "causal"),
        retention_domains=("logic", "arithmetic"),
        required_controls=("unexpanded_617m_matched_steps", "parameter_matched_residual"),
        primary_metrics=("projected_total_parameters", "retention_delta", "fresh_confirmation_excess", "ram_feasibility"),
        falsification_gates=(
            "arbitrary_parameter_ceiling is None",
            "function_preserved == True at step 0",
            "immutable parent checkpoint digest unchanged",
            "separate private admission + owner approval required before actual 617M execution",
        ),
        native_integration_hook="vincent.factory.expansion.ProgressiveExpansionEngine",
    )
    return {"A": prog_a, "B": prog_b, "C": prog_c, "D": prog_d}


def export_programmes_manifest() -> Dict[str, Any]:
    progs = build_four_research_programmes()
    return {
        "schema": SCIENTIST_SCHEMA_VERSION,
        "trading_first_specialization": True,
        "canonical_baseline": {
            "parameters": CANONICAL_NATIVE_PARAM_COUNT,
            "banks": CANONICAL_NATIVE_BANKS,
            "blocks": CANONICAL_NATIVE_BLOCKS,
            "arbitrary_parameter_ceiling": None,
        },
        "programmes": {k: v.to_dict() for k, v in progs.items()},
    }
