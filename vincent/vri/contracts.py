"""Core versioned contracts, budgets, and epistemic guards for Vincent Research Intelligence (VRI).

Enforces permanent Project Vincent constraints:
  - Authorized free CPU only (no GPUs, no paid compute)
  - Zero external LLM API dependency during autonomous operation
  - Zero automatic promotion into canonical Vincent models
  - Immutable parent checkpoints and cryptographic SHA-256 lineage binding
  - Honest scientific reporting (novelty != improvement; synthetic != frontier creativity)
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from vincent.factory.contracts import (
    ResourceBudget,
    assert_public_cpu_isolation,
    model_state_digest,
    process_memory_stats,
    require,
    stable_digest,
)

VRI_SCHEMA_VERSION = "vincent-research-intelligence-v1"
VIF_BRIDGE_CONTRACT_VERSION = "vri-vif-contract-v1"


class OperatingMode(str, Enum):
    """Progressive autonomy modes for VRI."""

    ASSISTED = "assisted"
    AUTONOMOUS = "autonomous"
    ADAPTIVE = "adaptive"


class EpistemicStatus(str, Enum):
    """Strict epistemic classification preventing conflation of correlation with causality."""

    CORRELATIONAL = "correlational"
    DIAGNOSTIC_INTERVENTION = "diagnostic_intervention"
    CAUSAL_SUPPORTED = "causal_supported"
    FALSIFIED = "falsified"
    UNRESOLVED = "unresolved"


class InventionKind(str, Enum):
    """Categories of genuinely synthesized neural/mathematical inventions."""

    MATHEMATICAL_ACTIVATION = "mathematical_activation"
    MATHEMATICAL_OPTIMIZER = "mathematical_optimizer"
    MATHEMATICAL_MEMORY_RULE = "mathematical_memory_rule"
    MATHEMATICAL_PROPAGATION = "mathematical_propagation"
    NEURAL_ARCHITECTURE_GRAPH = "neural_architecture_graph"
    HYBRID_ALGORITHMIC_MECHANISM = "hybrid_algorithmic_mechanism"


@dataclass(frozen=True)
class VRIBudget:
    """Bounded free-CPU resource budget for VRI discovery & VIF verification."""

    max_cpu_threads: int = 2
    max_ram_mib: int = 2048
    max_wall_seconds: float = 180.0
    max_training_tokens: int = 200_000
    max_disk_mib: int = 256
    max_candidates_per_cycle: int = 6
    max_steps_per_candidate: int = 80
    max_seeds_per_verification: int = 2
    max_evolution_generations: int = 6
    max_evolution_population: int = 12
    max_cycles_per_session: int = 4
    allow_gpu: bool = False
    allow_paid_compute: bool = False
    allow_external_llm_api: bool = False
    allow_auto_promotion: bool = False
    allow_indefinite_scheduling: bool = False
    allow_private_checkpoint_access: bool = False

    def __post_init__(self) -> None:
        require(1 <= self.max_cpu_threads <= 4, "max_cpu_threads must be in [1, 4]")
        require(128 <= self.max_ram_mib <= 13312, "max_ram_mib must be in [128, 13312]")
        require(self.max_wall_seconds > 0.0, "max_wall_seconds must be positive")
        require(self.max_training_tokens > 0, "max_training_tokens must be positive")
        require(self.max_disk_mib > 0, "max_disk_mib must be positive")
        require(1 <= self.max_candidates_per_cycle <= 16, "max_candidates_per_cycle out of bounds")
        require(1 <= self.max_steps_per_candidate <= 240, "max_steps_per_candidate out of bounds")
        require(1 <= self.max_seeds_per_verification <= 5, "max_seeds_per_verification out of bounds")
        require(1 <= self.max_cycles_per_session <= 20, "max_cycles_per_session out of bounds")
        require(self.allow_gpu is False, "GPU compute is prohibited")
        require(self.allow_paid_compute is False, "Paid compute is prohibited")
        require(self.allow_external_llm_api is False, "External LLM API dependency is prohibited")
        require(self.allow_auto_promotion is False, "Automatic canonical promotion is prohibited")
        require(
            self.allow_indefinite_scheduling is False,
            "Indefinite scheduling is prohibited prior to independent validation",
        )
        require(
            self.allow_private_checkpoint_access is False,
            "Public VRI budget forbids private checkpoint access",
        )

    def to_vif_budget(self) -> ResourceBudget:
        """Translate VRI budget into a validated VIF ResourceBudget."""
        return ResourceBudget(
            max_cpu_threads=self.max_cpu_threads,
            max_ram_mib=self.max_ram_mib,
            max_wall_seconds=self.max_wall_seconds,
            max_training_tokens=self.max_training_tokens,
            max_disk_mib=self.max_disk_mib,
            max_candidates=max(self.max_candidates_per_cycle, 2),
            max_steps_per_candidate=self.max_steps_per_candidate,
            allow_gpu=False,
            allow_paid_compute=False,
            allow_external_llm_api=False,
            allow_auto_promotion=False,
        )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def digest(self) -> str:
        return stable_digest(self.to_dict())

    @classmethod
    def from_json(cls, path: str | Path) -> "VRIBudget":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(**data)


@dataclass(frozen=True)
class ScientificHypothesis:
    """Falsifiable scientific hypothesis with explicit competing explanations & uncertainty."""

    hypothesis_id: str
    target_domain: str
    weakness_metric: str
    weakness_value: float
    claim: str
    mechanism_family: str
    falsification_criterion: str
    expected_direction: str  # "increase" | "decrease"
    minimum_effect_size: float
    max_retention_drop: float
    epistemic_status: str
    prior_confidence: float
    uncertainty_std: float
    competing_explanations: Tuple[str, ...]
    proposed_invention_kinds: Tuple[str, ...]
    parent_evidence_digests: Tuple[str, ...] = ()
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        require(bool(self.hypothesis_id), "hypothesis_id required")
        require(bool(self.falsification_criterion), "falsification_criterion required")
        require(0.0 <= self.prior_confidence <= 1.0, "prior_confidence must be in [0, 1]")
        require(0.0 <= self.uncertainty_std <= 1.0, "uncertainty_std must be in [0, 1]")
        require(
            self.epistemic_status in {e.value for e in EpistemicStatus},
            f"Invalid epistemic_status: {self.epistemic_status}",
        )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def digest(self) -> str:
        return stable_digest(self.to_dict())


@dataclass(frozen=True)
class InventionCandidate:
    """Machine-readable record of a genuinely synthesized candidate mechanism."""

    invention_id: str
    name: str
    invention_kind: str
    hypothesis_id: str
    strategy_origin: str
    novelty_score: float
    structural_descriptor: Tuple[float, ...]
    math_expression: Optional[Dict[str, Any]] = None
    arch_graph: Optional[Dict[str, Any]] = None
    ir_program: Optional[Dict[str, Any]] = None
    estimated_parameters: int = 0
    estimated_flops_per_token: int = 0
    estimated_ram_bytes: int = 0
    estimated_storage_bytes: int = 0
    parent_invention_id: Optional[str] = None
    novelty_implies_improvement: bool = False
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        require(
            self.novelty_implies_improvement is False,
            "Scientific guard violated: novelty must never imply improvement",
        )
        require(bool(self.invention_id) and bool(self.name), "invention_id and name required")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def fingerprint(self) -> str:
        """Content fingerprint independent of label/timestamp for deduplication."""
        core = {
            "invention_kind": self.invention_kind,
            "math_expression": self.math_expression,
            "arch_graph": self.arch_graph,
            "ir_program": self.ir_program,
        }
        return stable_digest(core)


@dataclass
class VerificationVerdict:
    """Comprehensive independent verification verdict for a candidate invention."""

    invention_id: str
    invention_name: str
    qualified_for_review: bool
    rejection_reasons: List[str]
    seeds_evaluated: List[int]
    mean_heldout_accuracy: float
    std_heldout_accuracy: float
    worst_seed_accuracy: float
    baseline_mean_accuracy: float
    accuracy_gain_vs_baseline: float
    accuracy_gain_vs_matched_control: float
    accuracy_gain_vs_random_control: float
    accuracy_gain_vs_fixed_control: float
    wilson_ci_low: float
    wilson_ci_high: float
    bootstrap_delta_ci_low: float
    bootstrap_delta_ci_high: float
    mcnemar_raw_p: float
    holm_adjusted_p: float
    ood_accuracy: float
    counterfactual_consistency: float
    retention_mean_accuracy: float
    retention_delta: float
    numerical_stability_ok: bool
    reproducibility_verified: bool
    contamination_free: bool
    wall_seconds: float
    peak_rss_bytes: int
    tokens_processed: int
    added_parameters: int
    gain_per_cpu_second: float
    gain_per_1k_tokens: float
    auto_promoted: bool = False
    novelty_implies_improvement: bool = False
    frontier_creativity_claimed: bool = False
    receipt_digest: str = ""

    def __post_init__(self) -> None:
        require(self.auto_promoted is False, "Auto-promotion is prohibited")
        require(self.novelty_implies_improvement is False, "Novelty != improvement")
        require(self.frontier_creativity_claimed is False, "Synthetic demo != frontier creativity")
        if not self.receipt_digest:
            payload = {k: v for k, v in asdict(self).items() if k != "receipt_digest"}
            self.receipt_digest = stable_digest(payload)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


__all__ = [
    "VRI_SCHEMA_VERSION",
    "VIF_BRIDGE_CONTRACT_VERSION",
    "OperatingMode",
    "EpistemicStatus",
    "InventionKind",
    "VRIBudget",
    "ScientificHypothesis",
    "InventionCandidate",
    "VerificationVerdict",
    "assert_public_cpu_isolation",
    "model_state_digest",
    "process_memory_stats",
    "require",
    "stable_digest",
]
