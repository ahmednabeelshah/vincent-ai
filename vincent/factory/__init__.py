"""Vincent Intelligence Factory — reusable neural intelligence development platform.

Provides modular architecture compilation, 16 trainable cognitive mechanisms,
15-domain procedural curriculum generation, 11-mode failure-analysis diagnostics,
12-axis sealed scientific evaluation, function-preserving progressive expansion
(including AntitheticResidualBranch eliminating step-0 inner gradient dead zones),
fail-closed knowledge acquisition, unified training orchestration, bounded
experiment search, and a 12-step autonomous scientific improvement loop
compatible with VincentNativeLM and Unified.

No automatic promotion into canonical models, no external LLM API dependency,
no private checkpoint exposure, and no unverified dataset admission.
"""
from __future__ import annotations

from .antithetic import AntitheticResidualBranch
from .cognitive import (
    COGNITIVE_REGISTRY,
    DETERMINISTIC_UTILITY_REGISTRY,
    CognitiveModuleBase,
    MatchedResidualControl,
    build_cognitive_module,
    list_cognitive_modules,
)
from .compiler import (
    ArchitectureCompiler,
    ArchitectureRegistry,
    ArchitectureSpec,
    ComponentSpec,
    VincentFactoryLM,
    ZeroInitResidualBlock,
)
from .contracts import (
    FACTORY_SCHEMA_VERSION,
    CandidateStatus,
    ResearchHypothesis,
    ResourceBudget,
    assert_public_cpu_isolation,
    model_state_digest,
    require,
    stable_digest,
    tensor_state_digest,
)
from .curriculum import (
    DOMAINS,
    ContaminationFirewall,
    CurriculumEngine,
    CurriculumScheduler,
    CurriculumTask,
    normalize_answer,
)
from .demo import run_end_to_end_demo
from .diagnostics import (
    FAILURE_MODES,
    CapabilityProfile,
    DiagnosticObservation,
    FailureAnalysisEngine,
    compute_ece,
)
from .evaluator import (
    EvaluationReport,
    SealedEvaluationPanel,
    UniversalEvaluator,
    mcnemar_exact_p,
    wilson_ci,
)
from .expansion import (
    ExpansionEvidence,
    ExpansionReceipt,
    ProgressiveExpansionEngine,
)
from .knowledge import (
    DatasetRecord,
    KnowledgeAcquisitionEngine,
    QualificationReport,
)
from .loop import (
    AutonomousResearchLoop,
    CandidateRegistry,
    ResearchCycleReport,
    ReviewCandidateEntry,
)
from .orchestrator import (
    AsciiCodec,
    FactoryCheckpointStore,
    NativeUnifiedBridge,
    TrainingConfig,
    TrainingReceipt,
    UnifiedTrainingOrchestrator,
)
from .search import (
    BoundedArchitectureSearch,
    ExperimentLedger,
    SearchCandidateSpec,
    SearchOutcome,
    holm_bonferroni,
)

__all__ = [
    "FACTORY_SCHEMA_VERSION",
    "CandidateStatus",
    "ResourceBudget",
    "ResearchHypothesis",
    "stable_digest",
    "tensor_state_digest",
    "model_state_digest",
    "assert_public_cpu_isolation",
    "require",
    "AntitheticResidualBranch",
    "ArchitectureSpec",
    "ComponentSpec",
    "ArchitectureRegistry",
    "ArchitectureCompiler",
    "VincentFactoryLM",
    "ZeroInitResidualBlock",
    "COGNITIVE_REGISTRY",
    "DETERMINISTIC_UTILITY_REGISTRY",
    "CognitiveModuleBase",
    "MatchedResidualControl",
    "build_cognitive_module",
    "list_cognitive_modules",
    "DOMAINS",
    "CurriculumTask",
    "CurriculumEngine",
    "CurriculumScheduler",
    "ContaminationFirewall",
    "normalize_answer",
    "FAILURE_MODES",
    "DiagnosticObservation",
    "CapabilityProfile",
    "FailureAnalysisEngine",
    "compute_ece",
    "SealedEvaluationPanel",
    "EvaluationReport",
    "UniversalEvaluator",
    "wilson_ci",
    "mcnemar_exact_p",
    "ExpansionEvidence",
    "ExpansionReceipt",
    "ProgressiveExpansionEngine",
    "DatasetRecord",
    "QualificationReport",
    "KnowledgeAcquisitionEngine",
    "AsciiCodec",
    "TrainingConfig",
    "TrainingReceipt",
    "FactoryCheckpointStore",
    "UnifiedTrainingOrchestrator",
    "NativeUnifiedBridge",
    "SearchCandidateSpec",
    "SearchOutcome",
    "ExperimentLedger",
    "BoundedArchitectureSearch",
    "holm_bonferroni",
    "ReviewCandidateEntry",
    "CandidateRegistry",
    "ResearchCycleReport",
    "AutonomousResearchLoop",
    "run_end_to_end_demo",
]
