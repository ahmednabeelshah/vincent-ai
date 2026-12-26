"""Vincent AI Unified Hardware Optimization and Intelligence Research Engine.

Provides a machine-readable master research registry, source-to-method coverage
audit, pairwise compatibility matrix, content-addressed resumable result cache,
mathematical/numerical screening kernels, and a Stage A-G autonomous benchmark
engine compatible with CPU-first execution and future GPU variants.

Strict INR 0 policy: zero paid APIs, zero GPU requirements, zero modification
of immutable checkpoints or protected production paths.
"""

from .registry import (
    CHECKLIST_ITEMS,
    build_master_registry,
    build_source_coverage_audit,
    validate_registry,
)
from .compatibility import build_compatibility_matrix, evaluate_stack_compatibility
from .cache import ResultCache
from .engine import UnifiedOptimizationEngine, EngineConfig
from .native_runner import check_native_dependencies, verify_checkpoint_inventory
from .native_executors import (
    NativeExecutionConfig,
    build_default_native_runners,
    build_native_method_runner,
    build_native_stack_runner,
)
from .report import render_markdown_report

__all__ = [
    "CHECKLIST_ITEMS",
    "build_master_registry",
    "build_source_coverage_audit",
    "validate_registry",
    "build_compatibility_matrix",
    "evaluate_stack_compatibility",
    "ResultCache",
    "UnifiedOptimizationEngine",
    "EngineConfig",
    "check_native_dependencies",
    "verify_checkpoint_inventory",
    "NativeExecutionConfig",
    "build_default_native_runners",
    "build_native_method_runner",
    "build_native_stack_runner",
    "render_markdown_report",
]
