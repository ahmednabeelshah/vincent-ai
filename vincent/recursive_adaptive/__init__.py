"""Vincent AI — Recursive Reasoning and Adaptive Compute Optimization (`vincent.recursive_adaptive`)."""
from __future__ import annotations

from .adaptive_compute import (
    AdaptiveComputeController,
    ComputeTelemetry,
    LearnedHaltingHead,
    PrefixStateCache,
    logit_uncertainty_metrics,
    ponder_geometric_kl,
)
from .benchmark import (
    CompactAsciiCodec,
    CompactScreeningLM,
    ReasoningTask,
    build_benchmark_datasets,
    evaluate_adapter,
    oracle_solve,
    question_clustered_paired_test,
    run_matched_compute_study,
)
from .claude_bridge import (
    ClaudeIntegrationContract,
    export_claude_integration_contract,
    load_adapter_overlay,
    save_adapter_overlay,
    verify_baseline_fallback_and_init_parity,
    wrap_vincent_model,
)
from .config import RecursiveAdaptiveConfig, SCHEMA_VERSION, VALID_HALT_POLICIES, VALID_MODES
from .recursive_core import AntitheticSwiGLUBlock, RecursiveVincentAdapter, SharedRecursiveReasoner

__all__ = [
    "SCHEMA_VERSION",
    "VALID_MODES",
    "VALID_HALT_POLICIES",
    "RecursiveAdaptiveConfig",
    "AdaptiveComputeController",
    "ComputeTelemetry",
    "LearnedHaltingHead",
    "PrefixStateCache",
    "logit_uncertainty_metrics",
    "ponder_geometric_kl",
    "AntitheticSwiGLUBlock",
    "SharedRecursiveReasoner",
    "RecursiveVincentAdapter",
    "ClaudeIntegrationContract",
    "wrap_vincent_model",
    "verify_baseline_fallback_and_init_parity",
    "export_claude_integration_contract",
    "save_adapter_overlay",
    "load_adapter_overlay",
    "ReasoningTask",
    "CompactAsciiCodec",
    "CompactScreeningLM",
    "oracle_solve",
    "build_benchmark_datasets",
    "evaluate_adapter",
    "question_clustered_paired_test",
    "run_matched_compute_study",
]
