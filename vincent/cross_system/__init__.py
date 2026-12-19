"""Cross-system integration layer for Vincent's isolated research lines.

Connects adaptive routing and representation alignment (Codex), verified
learning and self-correction (Claude), and recursive reasoning with
adaptive computation (Gemini, rejected under matched compute and therefore
disabled by default) behind one config, one checkpoint-manifest contract
and one validation framework.  Native invariants (617,426,443 parameters,
27 banks, 56 expansion blocks, 29 dataset registrations) are preserved;
the parent checkpoint is never mutated and nothing is promoted
automatically.
"""
from .config import (
    SCHEMA_VERSION,
    SOURCE_BRANCHES,
    Conflict,
    IntegrationConfig,
    Mechanism,
    NativeInvariants,
)
from .integration import (
    CheckpointManifest,
    CrossSystemIntegrator,
    ForwardReport,
    load_shared_baseline,
)
from .learning import (
    Experience,
    ExperienceStore,
    SelfCorrector,
    curate,
    gradient_interference,
    mix_with_replay,
    project_retention_gradient,
)
from .reasoning import ComputeTelemetry, PrefixStateCache, RecursiveReasoner
from .routing import RoutingDecision, dispatch_banks, route_banks, routing_utilization
from .tensors import AlignmentBridge, fit_ridge_alignment
from .adapters import (
    AdapterUnavailable,
    ClaudeAdapter,
    CodexAdapter,
    GeminiAdapter,
    adapter_status,
)
from .checkpoint import (
    CheckpointState,
    OptimizerState,
    TensorRecord,
    adam_next_update,
    hash_files,
    load_state,
    save_state,
)
from .validation import (
    ArmResult,
    EvalOutcome,
    ValidationFramework,
    ValidationReceipt,
    gradient_diagnostics,
    intelligence_per_cpu_second,
    parameter_utilization,
)

__all__ = [
    "SCHEMA_VERSION",
    "SOURCE_BRANCHES",
    "AdapterUnavailable",
    "AlignmentBridge",
    "CheckpointState",
    "ClaudeAdapter",
    "CodexAdapter",
    "EvalOutcome",
    "GeminiAdapter",
    "OptimizerState",
    "TensorRecord",
    "adapter_status",
    "adam_next_update",
    "hash_files",
    "load_state",
    "save_state",
    "ArmResult",
    "CheckpointManifest",
    "ComputeTelemetry",
    "Conflict",
    "CrossSystemIntegrator",
    "Experience",
    "ExperienceStore",
    "ForwardReport",
    "IntegrationConfig",
    "Mechanism",
    "NativeInvariants",
    "PrefixStateCache",
    "RecursiveReasoner",
    "RoutingDecision",
    "SelfCorrector",
    "ValidationFramework",
    "ValidationReceipt",
    "curate",
    "dispatch_banks",
    "fit_ridge_alignment",
    "gradient_diagnostics",
    "gradient_interference",
    "intelligence_per_cpu_second",
    "load_shared_baseline",
    "mix_with_replay",
    "parameter_utilization",
    "project_retention_gradient",
    "route_banks",
    "routing_utilization",
]
