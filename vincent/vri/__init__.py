"""Vincent Research Intelligence (VRI) — Autonomous Scientific Invention Engine."""
from __future__ import annotations

from .antithetic_guard import (
    AntitheticVRIModule,
    audit_non_degenerate_expression,
    collect_expr_variables,
    verify_antithetic_vri_native_27bank_56block,
)
from .arch_invention import (
    ARCH_PRIMITIVE_OPS,
    ArchGraphSpec,
    ArchNodeSpec,
    ArchitectureInventionEngine,
    InventedNeuralModule,
)
from .autonomy import SchedulerEntryPoint, VRIAutonomyController, VRISessionCheckpoint
from .contracts import (
    VIF_BRIDGE_CONTRACT_VERSION,
    VRI_SCHEMA_VERSION,
    EpistemicStatus,
    InventionCandidate,
    InventionKind,
    OperatingMode,
    ScientificHypothesis,
    VRIBudget,
    VerificationVerdict,
)
from .demo import run_vri_end_to_end_demo
from .math_discovery import (
    DifferentiableMathSearch,
    DiscoveredActivation,
    ExprNode,
    MathDiscoveryEngine,
    SymbolicProgram,
    SynthesizedOptimizerRule,
    check_dimensional_and_numerical_consistency,
    evaluate_expr,
)
from .memory import ResearchMemory
from .meta_research import (
    STRATEGY_ARMS,
    FixedSearchControl,
    GaussianProcessBO,
    MAPElitesArchive,
    MetaResearchEngine,
    MultiArmedBanditAllocator,
    RandomSearchControl,
    ResearchProposal,
)
from .reasoning import (
    ALL_MECHANISM_FAMILIES,
    ContradictionRecord,
    EvidenceAnalysisReport,
    ResearchOpportunity,
    ScientificReasoningEngine,
)
from .synthesis import (
    ALLOWED_IR_OPS,
    AlgorithmSynthesisEngine,
    SynthesisValidationReceipt,
    SynthesizedCandidateBundle,
    TypedAlgorithmIR,
    TypedIRInstruction,
)
from .verification import IndependentVerificationEngine, check_numerical_stability, paired_bootstrap_ci
from .vif_bridge import (
    IntegratedCycleReceipt,
    IntegratedVRIPipeline,
    VIFExperimentRequest,
    VIFExperimentResponse,
    VIFLaboratoryBridge,
)

__all__ = [
    "VRI_SCHEMA_VERSION",
    "VIF_BRIDGE_CONTRACT_VERSION",
    "OperatingMode",
    "EpistemicStatus",
    "InventionKind",
    "VRIBudget",
    "ScientificHypothesis",
    "InventionCandidate",
    "VerificationVerdict",
    "ALL_MECHANISM_FAMILIES",
    "ContradictionRecord",
    "ResearchOpportunity",
    "EvidenceAnalysisReport",
    "ScientificReasoningEngine",
    "ExprNode",
    "SymbolicProgram",
    "DiscoveredActivation",
    "SynthesizedOptimizerRule",
    "DifferentiableMathSearch",
    "MathDiscoveryEngine",
    "evaluate_expr",
    "check_dimensional_and_numerical_consistency",
    "collect_expr_variables",
    "audit_non_degenerate_expression",
    "AntitheticVRIModule",
    "verify_antithetic_vri_native_27bank_56block",
    "ARCH_PRIMITIVE_OPS",
    "ArchNodeSpec",
    "ArchGraphSpec",
    "InventedNeuralModule",
    "ArchitectureInventionEngine",
    "ALLOWED_IR_OPS",
    "TypedIRInstruction",
    "TypedAlgorithmIR",
    "SynthesisValidationReceipt",
    "SynthesizedCandidateBundle",
    "AlgorithmSynthesisEngine",
    "ResearchMemory",
    "STRATEGY_ARMS",
    "MultiArmedBanditAllocator",
    "GaussianProcessBO",
    "MAPElitesArchive",
    "ResearchProposal",
    "FixedSearchControl",
    "RandomSearchControl",
    "MetaResearchEngine",
    "paired_bootstrap_ci",
    "check_numerical_stability",
    "IndependentVerificationEngine",
    "VIFExperimentRequest",
    "VIFExperimentResponse",
    "VIFLaboratoryBridge",
    "IntegratedCycleReceipt",
    "IntegratedVRIPipeline",
    "VRISessionCheckpoint",
    "VRIAutonomyController",
    "SchedulerEntryPoint",
    "run_vri_end_to_end_demo",
]
