"""Phase 3 Versioned Contracts, Immutable Acceptance Policy & ChatGPT Work Integration Envelope.

Enforces permanent Project Vincent constraints on branch `research/vincent-autonomous-scientist`:
  - Authorized free CPU only (no GPUs, no paid compute)
  - Zero external LLM API dependency for core scientific research cycles
  - Immutable acceptance criteria that cannot be weakened by the research controller
  - Immutable parent checkpoints and zero automatic promotion into canonical models
  - Strict refusal of indefinite scheduling prior to actual-model qualification + owner approval
  - Trading intelligence preserved as Vincent's first specialization
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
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
from vincent.vri.contracts import OperatingMode, VRIBudget

SCIENTIST_SCHEMA_VERSION = "vincent-autonomous-scientist-v3"
WORK_INTEGRATION_CONTRACT_VERSION = "vri-work-phase3-contract-v1"
CANONICAL_NATIVE_PARAM_COUNT = 617_426_443
CANONICAL_NATIVE_BANKS = 27
CANONICAL_NATIVE_BLOCKS = 56


@dataclass(frozen=True)
class ImmutableAcceptancePolicy:
    """Cryptographically sealed scientific acceptance criteria.

    The autonomous research controller receives only a read-only reference and
    cannot weaken thresholds, drop controls, or bypass confirmation panels.
    """

    policy_id: str = "vincent-phase3-strict-v1"
    min_gain_vs_untrained_baseline: float = 0.05
    min_excess_over_strong_control: float = 0.02
    max_retention_drop: float = 0.02
    min_confirmation_seeds: int = 2
    max_holm_alpha: float = 0.10
    require_fresh_confirmation_panel: bool = True
    require_numerical_stability: bool = True
    require_reproducibility: bool = True
    require_contamination_free: bool = True
    allow_auto_promotion: bool = False

    def __post_init__(self) -> None:
        require(self.min_gain_vs_untrained_baseline >= 0.01, "Baseline gain floor cannot be <= 0")
        require(self.min_excess_over_strong_control >= 0.0, "Strong-control excess floor cannot be negative")
        require(0.0 <= self.max_retention_drop <= 0.05, "Retention drop tolerance must stay within [0.0, 0.05]")
        require(self.min_confirmation_seeds >= 2, "At least 2 confirmation seeds required")
        require(0.0 < self.max_holm_alpha <= 0.15, "Holm alpha must remain in (0, 0.15]")
        require(self.require_fresh_confirmation_panel is True, "Fresh confirmation panel is mandatory")
        require(self.require_numerical_stability is True, "Numerical stability check is mandatory")
        require(self.require_reproducibility is True, "Reproducibility check is mandatory")
        require(self.require_contamination_free is True, "Contamination firewall is mandatory")
        require(self.allow_auto_promotion is False, "Automatic canonical promotion is forbidden")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def digest(self) -> str:
        return stable_digest(self.to_dict())

    def assert_not_weakened_relative_to(self, reference: "ImmutableAcceptancePolicy") -> None:
        """Fail closed with PermissionError if any threshold was relaxed relative to reference."""
        if (
            self.min_gain_vs_untrained_baseline < reference.min_gain_vs_untrained_baseline
            or self.min_excess_over_strong_control < reference.min_excess_over_strong_control
            or self.max_retention_drop > reference.max_retention_drop
            or self.min_confirmation_seeds < reference.min_confirmation_seeds
            or self.max_holm_alpha > reference.max_holm_alpha
            or not self.require_fresh_confirmation_panel
            or not self.require_numerical_stability
            or not self.require_reproducibility
            or not self.require_contamination_free
            or self.allow_auto_promotion
        ):
            raise PermissionError(
                f"Attempted weakening of ImmutableAcceptancePolicy detected: "
                f"candidate={self.digest()[:12]} vs reference={reference.digest()[:12]}"
            )


@dataclass(frozen=True)
class Phase3Budget:
    """Authorized free-CPU budget for Phase 3 Autonomous Scientist operations."""

    max_cpu_threads: int = 2
    max_ram_mib: int = 2048
    max_wall_seconds: float = 240.0
    max_training_tokens: int = 250_000
    max_disk_mib: int = 256
    max_candidates_per_cycle: int = 6
    max_steps_per_candidate: int = 80
    max_seeds_per_confirmation: int = 2
    max_cycles_per_session: int = 6
    max_parallel_tracks: int = 2
    lease_timeout_seconds: float = 120.0
    max_transient_retries: int = 2
    allow_gpu: bool = False
    allow_paid_compute: bool = False
    allow_external_llm_api: bool = False
    allow_auto_promotion: bool = False
    allow_indefinite_scheduling: bool = False
    allow_private_checkpoint_access: bool = False
    allow_production_deployment: bool = False

    def __post_init__(self) -> None:
        require(1 <= self.max_cpu_threads <= 4, "max_cpu_threads must be in [1, 4]")
        require(128 <= self.max_ram_mib <= 13312, "max_ram_mib must be in [128, 13312]")
        require(self.max_wall_seconds > 0.0, "max_wall_seconds must be positive")
        require(self.max_training_tokens > 0, "max_training_tokens must be positive")
        require(self.max_disk_mib > 0, "max_disk_mib must be positive")
        require(1 <= self.max_candidates_per_cycle <= 16, "max_candidates_per_cycle out of bounds")
        require(1 <= self.max_steps_per_candidate <= 240, "max_steps_per_candidate out of bounds")
        require(1 <= self.max_seeds_per_confirmation <= 5, "max_seeds_per_confirmation out of bounds")
        require(1 <= self.max_cycles_per_session <= 24, "max_cycles_per_session out of bounds")
        require(1 <= self.max_parallel_tracks <= 2, "max_parallel_tracks bounded to [1, 2] on public CPU")
        require(self.lease_timeout_seconds > 0.0, "lease_timeout_seconds must be positive")
        require(0 <= self.max_transient_retries <= 3, "max_transient_retries must be in [0, 3]")
        require(self.allow_gpu is False, "GPU compute is prohibited")
        require(self.allow_paid_compute is False, "Paid compute is prohibited")
        require(self.allow_external_llm_api is False, "External LLM APIs are prohibited")
        require(self.allow_auto_promotion is False, "Automatic canonical promotion is prohibited")
        require(self.allow_indefinite_scheduling is False, "Indefinite scheduling is prohibited prior to approval")
        require(self.allow_private_checkpoint_access is False, "Unauthorized private checkpoint access prohibited")
        require(self.allow_production_deployment is False, "Production deployment is prohibited")

    def to_vri_budget(self) -> VRIBudget:
        return VRIBudget(
            max_cpu_threads=self.max_cpu_threads,
            max_ram_mib=self.max_ram_mib,
            max_wall_seconds=self.max_wall_seconds,
            max_training_tokens=self.max_training_tokens,
            max_disk_mib=self.max_disk_mib,
            max_candidates_per_cycle=self.max_candidates_per_cycle,
            max_steps_per_candidate=self.max_steps_per_candidate,
            max_seeds_per_verification=self.max_seeds_per_confirmation,
            max_cycles_per_session=self.max_cycles_per_session,
            allow_gpu=False,
            allow_paid_compute=False,
            allow_external_llm_api=False,
            allow_auto_promotion=False,
            allow_indefinite_scheduling=False,
            allow_private_checkpoint_access=False,
        )

    def to_vif_budget(self) -> ResourceBudget:
        return self.to_vri_budget().to_vif_budget()

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def digest(self) -> str:
        return stable_digest(self.to_dict())

    @classmethod
    def from_json(cls, path: str | Path) -> "Phase3Budget":
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))


@dataclass(frozen=True)
class WorkIntegrationEnvelope:
    """Versioned coordination envelope exchanged between Phase 3 Scientist and ChatGPT Work.

    Covers all 13 mandatory integration facets so Work can consume Phase 3 outputs
    without modifying Phase 3 internals or duplicating orchestration logic.
    """

    contract_version: str
    envelope_id: str
    source_branch: str
    research_objectives: List[Dict[str, Any]]
    scientific_hypotheses: List[Dict[str, Any]]
    architecture_and_algorithm_specs: List[Dict[str, Any]]
    candidate_compilation_receipts: List[Dict[str, Any]]
    experiment_submissions: List[Dict[str, Any]]
    resource_budget: Dict[str, Any]
    execution_receipts: List[Dict[str, Any]]
    independent_verification: Dict[str, Any]
    research_memory_snapshot: Dict[str, Any]
    checkpoint_references: List[Dict[str, Any]]
    candidate_qualification: List[Dict[str, Any]]
    scheduler_state: Dict[str, Any]
    human_approval_requirements: Dict[str, Any]
    trading_first_specialization: bool = True
    auto_promoted: bool = False
    external_llm_api_used: bool = False
    envelope_sha256: str = ""

    def __post_init__(self) -> None:
        require(self.contract_version == WORK_INTEGRATION_CONTRACT_VERSION, "Invalid Work contract version")
        require(self.auto_promoted is False, "Auto-promotion must remain False")
        require(self.external_llm_api_used is False, "External LLM API usage must remain False")
        require(self.trading_first_specialization is True, "Trading must remain first specialization")
        if not self.envelope_sha256:
            body = {k: v for k, v in asdict(self).items() if k != "envelope_sha256"}
            object.__setattr__(self, "envelope_sha256", stable_digest(body))

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


__all__ = [
    "SCIENTIST_SCHEMA_VERSION",
    "WORK_INTEGRATION_CONTRACT_VERSION",
    "CANONICAL_NATIVE_PARAM_COUNT",
    "CANONICAL_NATIVE_BANKS",
    "CANONICAL_NATIVE_BLOCKS",
    "OperatingMode",
    "ImmutableAcceptancePolicy",
    "Phase3Budget",
    "WorkIntegrationEnvelope",
    "assert_public_cpu_isolation",
    "model_state_digest",
    "process_memory_stats",
    "require",
    "stable_digest",
]
