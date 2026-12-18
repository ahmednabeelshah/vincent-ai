"""Vincent Intelligence Factory — reusable neural intelligence development platform.

Provides modular architecture compilation, trainable cognitive mechanisms,
procedural curriculum generation, failure-mode diagnostics, sealed scientific
evaluation, progressive function-preserving expansion, dataset qualification,
unified training orchestration, bounded experiment search, and an autonomous
scientific improvement loop compatible with VincentNativeLM and Unified.

No automatic promotion into canonical models, no external LLM API dependency,
no private checkpoint exposure, and no unverified dataset admission.
"""
from __future__ import annotations

from .contracts import (
    FACTORY_SCHEMA_VERSION,
    CandidateStatus,
    ResourceBudget,
    ResearchHypothesis,
    stable_digest,
    tensor_state_digest,
    require,
)

__all__ = [
    "FACTORY_SCHEMA_VERSION",
    "CandidateStatus",
    "ResourceBudget",
    "ResearchHypothesis",
    "stable_digest",
    "tensor_state_digest",
    "require",
]
