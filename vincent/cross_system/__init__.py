"""Lazy public API for the cross-system integration package.

Importing a single submodule must not eagerly import every adapter, checkpoint,
validation and reasoning module. Public symbols remain available through
module-level lazy resolution, while native diagnostics can import only the
specific compatibility surface they need.
"""
from __future__ import annotations

from importlib import import_module

_EXPORTS = {
    "SCHEMA_VERSION": "config",
    "SOURCE_BRANCHES": "config",
    "Conflict": "config",
    "IntegrationConfig": "config",
    "Mechanism": "config",
    "NativeInvariants": "config",
    "CheckpointManifest": "integration",
    "CrossSystemIntegrator": "integration",
    "ForwardReport": "integration",
    "load_shared_baseline": "integration",
    "Experience": "learning",
    "ExperienceStore": "learning",
    "SelfCorrector": "learning",
    "curate": "learning",
    "gradient_interference": "learning",
    "mix_with_replay": "learning",
    "project_retention_gradient": "learning",
    "ComputeTelemetry": "reasoning",
    "PrefixStateCache": "reasoning",
    "RecursiveReasoner": "reasoning",
    "RoutingDecision": "routing",
    "dispatch_banks": "routing",
    "route_banks": "routing",
    "routing_utilization": "routing",
    "AlignmentBridge": "tensors",
    "fit_ridge_alignment": "tensors",
    "AdapterUnavailable": "adapters",
    "ClaudeAdapter": "adapters",
    "CodexAdapter": "adapters",
    "GeminiAdapter": "adapters",
    "adapter_status": "adapters",
    "CheckpointState": "checkpoint",
    "OptimizerState": "checkpoint",
    "TensorRecord": "checkpoint",
    "adam_next_update": "checkpoint",
    "hash_files": "checkpoint",
    "load_state": "checkpoint",
    "save_state": "checkpoint",
    "ArmResult": "validation",
    "EvalOutcome": "validation",
    "ValidationFramework": "validation",
    "ValidationReceipt": "validation",
    "gradient_diagnostics": "validation",
    "intelligence_per_cpu_second": "validation",
    "parameter_utilization": "validation",
}

__all__ = tuple(_EXPORTS)


def __getattr__(name: str):
    module_name = _EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = import_module(f".{module_name}", __name__)
    value = getattr(module, name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
