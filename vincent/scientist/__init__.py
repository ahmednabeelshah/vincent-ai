"""Vincent Research Intelligence — Phase 3: Autonomous Scientist (`vincent.scientist`)."""
from __future__ import annotations

from .algo_engineering import (
    ALLOWED_COMPUTE_PRIMITIVES,
    ComputeAlgorithmIR,
    ComputeBenchmarkReceipt,
    ComputeEngineeringLab,
)
from .arch_invention import (
    PHASE3_EXTRA_PRIMITIVES,
    DiscoveredPrimitiveSpec,
    DynamicPrimitiveRegistry,
    ExpandableArchSpec,
    ExpandableArchitectureInventor,
    ExpandableInventedModule,
    ExpandableNodeSpec,
)
from .contracts import (
    CANONICAL_NATIVE_BANKS,
    CANONICAL_NATIVE_BLOCKS,
    CANONICAL_NATIVE_PARAM_COUNT,
    SCIENTIST_SCHEMA_VERSION,
    WORK_INTEGRATION_CONTRACT_VERSION,
    ImmutableAcceptancePolicy,
    OperatingMode,
    Phase3Budget,
    WorkIntegrationEnvelope,
)
from .demo import run_phase3_validation_demo
from .distill_credit_research import (
    COMBINED_MECHANISMS,
    CombinedArmVerdict,
    CombinedDistillCreditLab,
    train_combined_distill_credit,
)
from .knowledge import KnowledgeEdge, ReplicationJustification, ScientificKnowledgeBase
from .math_invention import (
    AdvancedMathInventor,
    MathematicalDiscoveryRecord,
    MathematicalNoveltyReport,
    audit_expression_non_degeneracy,
    collect_used_variables,
    simplify_expr,
)
from .orchestrator import (
    AutonomousResearchOrchestrator,
    ContinuousResearchScheduler,
    DurableExperimentQueue,
    ExperimentQueueItem,
)
from .programmes import ResearchProgrammeSpec, build_four_research_programmes, export_programmes_manifest
from .queue_worker import run_spawn_concurrency_harness, worker_claim_and_complete
from .reasoning import (
    AutonomousScientificReasoner,
    DiscriminatingExperimentPlan,
    DynamicScientificHypothesis,
    NeuralAnomaly,
    compute_expected_information_gain,
)
from .retention_frontier import (
    FRONTIER_CONTROL_MECHANISMS,
    FRONTIER_MECHANISMS,
    FRONTIER_NEW_MECHANISMS,
    FrontierArmVerdict,
    RetentionFrontierLab,
    train_frontier_mechanism,
)
from .retention_learning import (
    RETENTION_MECHANISMS,
    SINGLE_RETENTION_MECHANISMS,
    RetentionAndAcquisitionLab,
    RetentionMechanismReceipt,
    train_with_retention_mechanism,
)
from .strategy import (
    PHASE3_STRATEGY_ARMS,
    AdaptiveResearchStrategyEngine,
    Phase3Proposal,
    compute_measured_information_gain_bits,
)
from .verification import ConfirmationVerdict, SealedVerificationAuthority
from .work_integration import (
    IN_FLIGHT_PRIVATE_RUN_REFERENCE,
    PRIOR_VERIFIED_ACTUAL_RUNS,
    Actual617MExperimentPackage,
    Phase12IntegrationAdapter,
)

__all__ = [
    "SCIENTIST_SCHEMA_VERSION",
    "WORK_INTEGRATION_CONTRACT_VERSION",
    "CANONICAL_NATIVE_PARAM_COUNT",
    "CANONICAL_NATIVE_BANKS",
    "CANONICAL_NATIVE_BLOCKS",
    "OperatingMode",
    "Phase3Budget",
    "ImmutableAcceptancePolicy",
    "WorkIntegrationEnvelope",
    "KnowledgeEdge",
    "ReplicationJustification",
    "ScientificKnowledgeBase",
    "NeuralAnomaly",
    "DiscriminatingExperimentPlan",
    "DynamicScientificHypothesis",
    "compute_expected_information_gain",
    "AutonomousScientificReasoner",
    "collect_used_variables",
    "simplify_expr",
    "audit_expression_non_degeneracy",
    "MathematicalNoveltyReport",
    "MathematicalDiscoveryRecord",
    "AdvancedMathInventor",
    "PHASE3_EXTRA_PRIMITIVES",
    "DiscoveredPrimitiveSpec",
    "DynamicPrimitiveRegistry",
    "ExpandableNodeSpec",
    "ExpandableArchSpec",
    "ExpandableInventedModule",
    "ExpandableArchitectureInventor",
    "ALLOWED_COMPUTE_PRIMITIVES",
    "ComputeAlgorithmIR",
    "ComputeBenchmarkReceipt",
    "ComputeEngineeringLab",
    "SINGLE_RETENTION_MECHANISMS",
    "RETENTION_MECHANISMS",
    "RetentionMechanismReceipt",
    "train_with_retention_mechanism",
    "RetentionAndAcquisitionLab",
    "COMBINED_MECHANISMS",
    "CombinedArmVerdict",
    "train_combined_distill_credit",
    "CombinedDistillCreditLab",
    "FRONTIER_CONTROL_MECHANISMS",
    "FRONTIER_NEW_MECHANISMS",
    "FRONTIER_MECHANISMS",
    "FrontierArmVerdict",
    "train_frontier_mechanism",
    "RetentionFrontierLab",
    "PHASE3_STRATEGY_ARMS",
    "compute_measured_information_gain_bits",
    "Phase3Proposal",
    "AdaptiveResearchStrategyEngine",
    "ConfirmationVerdict",
    "SealedVerificationAuthority",
    "ResearchProgrammeSpec",
    "build_four_research_programmes",
    "export_programmes_manifest",
    "ExperimentQueueItem",
    "DurableExperimentQueue",
    "AutonomousResearchOrchestrator",
    "ContinuousResearchScheduler",
    "worker_claim_and_complete",
    "run_spawn_concurrency_harness",
    "PRIOR_VERIFIED_ACTUAL_RUNS",
    "IN_FLIGHT_PRIVATE_RUN_REFERENCE",
    "Actual617MExperimentPackage",
    "Phase12IntegrationAdapter",
    "run_phase3_validation_demo",
]
