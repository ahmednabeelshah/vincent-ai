"""Vincent AI V11 — Additive Training, Distillation, and Intelligence Research Package.

Designed for the proposed ``dev/ai-studio-v11-research`` branch alongside Claude's
independent hardening of ``vincent/neural_fusion/v11_*.py``. Does not modify or
overwrite existing core V11 modules, V10 artifacts, production APIs, or checkpoints.
"""
from __future__ import annotations

PROPOSED_BRANCH = "dev/ai-studio-v11-research"
PINNED_BASE_COMMIT = "c035aa83ccd7d80a8814ee602b378b4bbe37cce9"
HISTORICAL_V10_CANDIDATE_MANIFEST_SHA256 = (
    "482adcf4a2c7d661bea4b181df4b62d0df9288f9cffd938bd182b5c6335e3566"
)
STRUCTURED_SPLIT_SHA256 = (
    "de12fa2bb561a5d7d753b5167fe18cbaac0ce2ebd53b90fd96dbf40376245a3c"
)

__all__ = [
    "PROPOSED_BRANCH",
    "PINNED_BASE_COMMIT",
    "HISTORICAL_V10_CANDIDATE_MANIFEST_SHA256",
    "STRUCTURED_SPLIT_SHA256",
]
