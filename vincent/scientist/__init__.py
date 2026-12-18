"""Vincent Research Intelligence — Phase 3: Autonomous Scientific Research & Invention (`vincent.scientist`)."""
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
from .knowledge import KnowledgeEdge, ReplicationJustification, ScientificKnowledgeBase
from .math_invention import (
    AdvancedMathInventor,
    MathematicalDiscoveryRecord,
    MathematicalNoveltyReport,
    simplify_expr,
)
from .orchestrator import (
    AutonomousResearchOrchestrator,
    ContinuousResearchScheduler,
    DurableExperimentQueue,
    ExperimentQueueItem,
)
from .programmes import ResearchProgrammeSpec, build_four_research_programmes, export_programmes_manifest
from .reasoning import (
    AutonomousScientificReasoner,
    DiscriminatingExperimentPlan,
    DynamicScientificHypothesis,
    NeuralAnomaly,
    compute_expected_information_gain,
)
from .strategy import PHASE3_STRATEGY_ARMS, AdaptiveResearchStrategyEngine, Phase3Proposal
from .verification import ConfirmationVerdict, SealedVerificationAuthority

__all__ = [
    "SCIENTIST_SCHEMA_VERSION",
    "WORK_INTEGRATION_CONTRACT_VERSION",
    "CANONICAL_NATIVE_PARAM_COUNT",
    "CANONICAL_NATIVE_BANKS",
    "CANONICAL_NATIVE_BLOCKS",
    "OperatingMode",
    "ImmutableAcceptancePolicy",
    "Phase3Budget",
    "WorkIntegrationEnvelope",
    "KnowledgeEdge",
    "ReplicationJustification",
    "ScientificKnowledgeBase",
    "NeuralAnomaly",
    "DiscriminatingExperimentPlan",
    "DynamicScientificHypothesis",
    "compute_expected_information_gain",
    "AutonomousScientificReasoner",
    "simplify_expr",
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
    "PHASE3_STRATEGY_ARMS",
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
    "run_phase3_validation_demo",
]
