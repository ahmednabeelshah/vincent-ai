# Vendored actual implementation. Source: vincent/recursive_adaptive/config.py @ research/gemini-recursive-adaptive-intelligence (cb52f2e95b755e460a62f68dc552e224d80c8e72).
# Original SHA-256: 00c16a25774f36145922784f91d45f1caa5444a1f94abdb0c481843d2026a385. Import rewrites: none.
"""Configuration schemas, feature switches, and safety invariants for Recursive & Adaptive Compute.

Design guarantees:
  - `enabled=False` guarantees exact deterministic passthrough (bitwise baseline identity).
  - `max_steps` is strictly bounded `[1, 8]` so infinite reasoning loops are impossible.
  - All configurations serialize deterministically and hash via SHA-256 for checkpoint lineage.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from typing import Any, Dict


SCHEMA_VERSION = "vincent-recursive-adaptive-v1"
VALID_MODES = frozenset({
    "baseline",
    "uniform_loop",
    "trm_latent",
    "hrm_dual",
    "adaptive_halting",
})
VALID_HALT_POLICIES = frozenset({
    "none",
    "learned_act",
    "confidence_margin",
    "hybrid_error_aware",
})


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


def stable_digest(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


@dataclass(frozen=True)
class RecursiveAdaptiveConfig:
    """Stable, checkpoint-compatible configuration for recursive reasoning & adaptive compute."""

    enabled: bool = False
    mode: str = "adaptive_halting"
    max_steps: int = 4
    min_steps: int = 1
    inner_cycles: int = 2
    bottleneck_rank: int = 24
    use_input_injection: bool = True
    use_antithetic_zero_init: bool = True
    use_dual_timescale: bool = False
    share_backbone_layers: bool = False
    halt_policy: str = "hybrid_error_aware"
    halt_prob_threshold: float = 0.85
    confidence_margin_threshold: float = 2.5
    entropy_threshold: float = 0.35
    convergence_delta_threshold: float = 0.08
    ponder_penalty: float = 0.015
    ponder_kl_weight: float = 0.01
    prior_halt_prob: float = 0.35
    deep_supervision: bool = True
    detach_between_steps: bool = True
    self_distill_weight: float = 0.12
    self_distill_temp: float = 2.0
    halt_calibration_weight: float = 0.20
    cache_frozen_prefix: bool = True
    retention_replay_ratio: float = 0.30
    init_std: float = 0.08
    seed: int = 261219

    def __post_init__(self) -> None:
        require(self.mode in VALID_MODES, f"Invalid recursive mode: {self.mode}")
        require(self.halt_policy in VALID_HALT_POLICIES, f"Invalid halt policy: {self.halt_policy}")
        require(1 <= self.min_steps <= self.max_steps <= 8, "Steps must satisfy 1 <= min_steps <= max_steps <= 8")
        require(1 <= self.inner_cycles <= 4, "inner_cycles must be in [1, 4]")
        require(self.bottleneck_rank >= 4, "bottleneck_rank must be >= 4")
        require(0.0 < self.halt_prob_threshold <= 1.0, "halt_prob_threshold must be in (0, 1]")
        require(self.confidence_margin_threshold >= 0.0, "confidence_margin_threshold must be >= 0")
        require(self.entropy_threshold >= 0.0, "entropy_threshold must be >= 0")
        require(self.convergence_delta_threshold >= 0.0, "convergence_delta_threshold must be >= 0")
        require(0.0 <= self.ponder_penalty <= 1.0, "ponder_penalty must be in [0, 1]")
        require(0.0 < self.prior_halt_prob < 1.0, "prior_halt_prob must be in (0, 1)")
        require(0.0 <= self.retention_replay_ratio <= 0.8, "retention_replay_ratio must be in [0, 0.8]")

    def to_dict(self) -> Dict[str, Any]:
        return {"schema": SCHEMA_VERSION, **asdict(self)}

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "RecursiveAdaptiveConfig":
        clean = {k: v for k, v in data.items() if k != "schema"}
        return cls(**clean)

    def digest(self) -> str:
        return stable_digest(self.to_dict())
