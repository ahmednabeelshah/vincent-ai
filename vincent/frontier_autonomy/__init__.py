"""Vincent AI autonomous frontier research engine (GitHub CPU exclusively).

Strict separation:
- Operates exclusively on authorized free GitHub Actions CPU runners.
- Zero Databricks calls, zero GPU requests, zero paid AI APIs, zero private
  weights/data, zero modifications to Claude's Databricks controller or state.
- Preserves all existing neural banks, checkpoints, main app, and production.
"""
from __future__ import annotations

SCHEMA_VERSION = 1
STATE_BRANCH = "research/vincent-frontier-autonomy-state"
STATE_PREFIX = "frontier_state"
LEGACY_STATE_BRANCH = "research/vincent-public-evolution-state"
NEXTGEN_STATE_BRANCH = "research/vincent-nextgen-state"
SCOPE = "PUBLIC_SYNTHETIC_CPU_ONLY"
DEFAULT_REPO = "ahmednabeelshah/vincent-ai"
PAUSE_ISSUE = 17
RECEIPT_ISSUE = 19

FRONTIER_TRACKS = (
    "novel_arch_learning",
    "adaptive_fusion",
    "reasoning_generalization",
    "continual_retention",
    "meta_self_supervised",
    "dynamic_growth",
    "algorithm_discovery",
    "math_reasoning",
    "self_code_correction",
    "hierarchical_memory",
    "adaptive_computation",
    "nonstandard_training",
    "efficiency_cpu",
    "scientific_discovery",
    "cpu_inference",
)
