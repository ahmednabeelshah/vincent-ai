"""Cross-system integration configuration and compatibility contracts.

This module is the single schema that reconciles the four isolated Vincent
research lines recovered on 2026-12-19:

* Claude  ``research/vincent-unified-intelligence-20261219``
  verified learning, self-correction and experience curation
  (``vincent/unified``, ``vincent/learning_core``).
* Native  ``research/vincent-unified-native-20261219``
  617M execution artifacts; parent checkpoint is immutable.
* Codex   ``research/codex-adaptive-neural-intelligence``
  adaptive bank routing, representation alignment, retention projection
  (``vincent/research/codex_adaptive``).
* Gemini  ``research/gemini-recursive-adaptive-intelligence``
  recursive reasoning and adaptive computation
  (``vincent/recursive_adaptive``).  Its matched-compute screen REJECTED
  recursive/adaptive training, so those mechanisms stay disabled by default
  and additionally require an explicit experimental acknowledgement.

Every mechanism is disabled by default.  With everything disabled the
integration layer is an exact no-op (bitwise parity with the baseline).
No scheduler is created here and no mechanism is promoted automatically.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

SCHEMA_VERSION = "vincent-cross-system-v1"

# Source branches and the heads recovered for this integration.  These are
# provenance records only; this branch never writes to them.
SOURCE_BRANCHES: Dict[str, Dict[str, str]] = {
    "claude_unified": {
        "branch": "research/vincent-unified-intelligence-20261219",
        "head": "a9b35c24dec679c173beb16079258aed43ee855c",
        "owns": "verified_learning,self_correction,experience_curation",
    },
    "native": {
        "branch": "research/vincent-unified-native-20261219",
        "head": "11b6371320d340593e0b06bd3ea1bd15edc9ce4b",
        "owns": "native_checkpoint_invariants,execution_artifacts",
    },
    "codex_adaptive": {
        "branch": "research/codex-adaptive-neural-intelligence",
        "head": "e15b41879a89d73a1938bf409f67b4f3b696b835",
        "owns": "adaptive_routing,representation_alignment,retention_projection",
    },
    "gemini_recursive": {
        "branch": "research/gemini-recursive-adaptive-intelligence",
        "head": "cb52f2e95b755e460a62f68dc552e224d80c8e72",
        "owns": "recursive_reasoning,adaptive_computation",
    },
}


class Mechanism(str, Enum):
    """The six intelligence strategies connected by this layer."""

    ADAPTIVE_ROUTING = "adaptive_routing"            # Codex
    REPRESENTATION_ALIGNMENT = "representation_alignment"  # Codex
    VERIFIED_LEARNING = "verified_learning"          # Claude
    SELF_CORRECTION = "self_correction"              # Claude
    RECURSIVE_REASONING = "recursive_reasoning"      # Gemini (rejected: opt-in)
    ADAPTIVE_COMPUTATION = "adaptive_computation"    # Gemini (rejected: opt-in)


# Mechanisms whose matched-compute evidence is negative.  They must never be
# enabled by default or by accident; see Conflict detection below.
REJECTED_BY_DEFAULT = frozenset(
    {Mechanism.RECURSIVE_REASONING, Mechanism.ADAPTIVE_COMPUTATION}
)


@dataclass(frozen=True)
class NativeInvariants:
    """Immutable native-model topology that every integration must preserve."""

    parameters: int = 617_426_443
    neural_banks: int = 27
    expansion_blocks: int = 56
    dataset_registrations: int = 29

    def validate(self, other: Mapping[str, Any]) -> List[str]:
        problems: List[str] = []
        expected = asdict(self)
        for key, want in expected.items():
            got = other.get(key)
            if got != want:
                problems.append(f"native invariant {key}: expected {want}, got {got!r}")
        return problems


@dataclass(frozen=True)
class Conflict:
    severity: str  # "error" | "warning"
    code: str
    message: str

    def to_dict(self) -> Dict[str, str]:
        return asdict(self)


@dataclass
class IntegrationConfig:
    """Unified, disabled-by-default switches for all six mechanisms.

    Field names deliberately mirror the source schemas so configuration can
    be translated losslessly: Codex ``route_banks(enabled, top_k,
    confidence)``, Gemini ``RecursiveAdaptiveConfig(enabled, max_steps,
    halt_prob_threshold, ...)`` and Claude's loop ``replay_share`` /
    ``allow_gold``.
    """

    enabled: Dict[str, bool] = field(
        default_factory=lambda: {m.value: False for m in Mechanism}
    )
    # Codex adaptive routing
    routing_top_k: Optional[int] = None
    routing_confidence: float = 0.0
    routing_sparse: bool = False
    num_banks: int = 27
    # Codex representation alignment / knowledge transfer
    alignment_strength: float = 1.0
    alignment_ridge: float = 0.001
    alignment_anchors: int = 0
    # Claude verified learning / curation
    replay_share: float = 0.3
    cap_per_cell: int = 400
    proposer: str = "model"
    verifier: str = "learning_core.audit"
    # Claude self-correction
    max_correction_attempts: int = 3
    allow_gold_correction: bool = True
    # Gemini recursive reasoning / adaptive computation (rejected evidence)
    recursive_max_steps: int = 4
    recursive_min_steps: int = 1
    halt_prob_threshold: float = 0.85
    confidence_margin_threshold: float = 2.5
    entropy_threshold: float = 0.35
    convergence_delta_threshold: float = 0.08
    experimental_acknowledged: bool = False
    # Retention / gradient-conflict policy (Codex directional projection)
    retention_projection: bool = False
    retention_min_cosine: float = 0.0
    locked_groups: Tuple[str, ...] = ()
    # Shape contract shared by every mechanism.  Strict: when any mechanism
    # is enabled hidden_dim must be declared explicitly; dimensions are
    # never inferred or broadcast.  native_mode additionally pins the bank
    # count to the native topology (27) with no bypass.
    hidden_dim: int = 0
    native_mode: bool = False
    seed: int = 261219

    # -- helpers ---------------------------------------------------------
    def is_enabled(self, mechanism: Mechanism) -> bool:
        return bool(self.enabled.get(mechanism.value, False))

    def enable(self, *mechanisms: Mechanism) -> "IntegrationConfig":
        for mechanism in mechanisms:
            self.enabled[mechanism.value] = True
        return self

    def any_enabled(self) -> bool:
        return any(self.enabled.get(m.value, False) for m in Mechanism)

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["locked_groups"] = list(self.locked_groups)
        data["schema"] = SCHEMA_VERSION
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "IntegrationConfig":
        """Strict load: unknown keys and wrong schema are hard errors."""
        payload = dict(data)
        schema = payload.pop("schema", SCHEMA_VERSION)
        if schema != SCHEMA_VERSION:
            raise ValueError(f"unsupported cross-system schema {schema!r}")
        known = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        unknown = sorted(set(payload) - known)
        if unknown:
            raise ValueError(f"unknown integration config keys: {unknown}")
        if "locked_groups" in payload:
            payload["locked_groups"] = tuple(payload["locked_groups"])
        cfg = cls(**payload)
        # Normalise the switch map so every mechanism is always present.
        merged = {m.value: False for m in Mechanism}
        for key, value in (cfg.enabled or {}).items():
            if key not in merged:
                raise ValueError(f"unknown mechanism switch {key!r}")
            if type(value) is not bool:
                raise ValueError(f"mechanism switch {key!r} must be boolean")
            merged[key] = value
        cfg.enabled = merged
        return cfg

    def digest(self) -> str:
        canonical = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    # -- schema translation from the source branches ---------------------
    @classmethod
    def from_gemini_config(cls, data: Mapping[str, Any]) -> "IntegrationConfig":
        """Translate Gemini ``RecursiveAdaptiveConfig`` dicts losslessly for
        the fields this layer owns; unknown Gemini fields are reported by
        the caller, never silently enabled."""
        cfg = cls(
            recursive_max_steps=int(data.get("max_steps", 4)),
            recursive_min_steps=int(data.get("min_steps", 1)),
            halt_prob_threshold=float(data.get("halt_prob_threshold", 0.85)),
            confidence_margin_threshold=float(
                data.get("confidence_margin_threshold", 2.5)
            ),
            entropy_threshold=float(data.get("entropy_threshold", 0.35)),
            convergence_delta_threshold=float(
                data.get("convergence_delta_threshold", 0.08)
            ),
            replay_share=float(data.get("retention_replay_ratio", 0.3)),
            seed=int(data.get("seed", 261219)),
        )
        if data.get("enabled"):
            cfg.enable(Mechanism.RECURSIVE_REASONING, Mechanism.ADAPTIVE_COMPUTATION)
        return cfg

    @classmethod
    def from_codex_kwargs(cls, **kwargs: Any) -> "IntegrationConfig":
        """Translate Codex ``route_banks`` / ``apply_alignment`` kwargs."""
        cfg = cls(
            routing_top_k=kwargs.get("top_k"),
            routing_confidence=float(kwargs.get("confidence", 0.0)),
            routing_sparse=bool(kwargs.get("sparse", False)),
            alignment_strength=float(kwargs.get("strength", 1.0)),
        )
        if kwargs.get("enabled"):
            cfg.enable(Mechanism.ADAPTIVE_ROUTING)
        return cfg

    # -- conflict detection ----------------------------------------------
    def conflicts(self) -> List[Conflict]:
        """Detect incompatible mechanism combinations before any compute."""
        out: List[Conflict] = []
        add = lambda sev, code, msg: out.append(Conflict(sev, code, msg))  # noqa: E731

        for mechanism in REJECTED_BY_DEFAULT:
            if self.is_enabled(mechanism) and not self.experimental_acknowledged:
                add(
                    "error",
                    "rejected_strategy_not_acknowledged",
                    f"{mechanism.value} was rejected under matched compute on the "
                    "Gemini branch; set experimental_acknowledged=True to run it "
                    "as an explicitly experimental arm",
                )
        if self.is_enabled(Mechanism.ADAPTIVE_COMPUTATION) and not self.is_enabled(
            Mechanism.RECURSIVE_REASONING
        ):
            add(
                "error",
                "adaptive_compute_without_recursion",
                "adaptive computation requires recursive reasoning",
            )
        if self.is_enabled(Mechanism.REPRESENTATION_ALIGNMENT) and self.alignment_anchors <= 0:
            add(
                "error",
                "alignment_without_anchors",
                "representation alignment must be fitted on development-train "
                "anchors (alignment_anchors > 0); an unfitted bridge is not "
                "knowledge transfer",
            )
        if self.is_enabled(Mechanism.VERIFIED_LEARNING) and self.proposer == self.verifier:
            add(
                "error",
                "proposer_equals_verifier",
                "verified learning requires independent proposer and verifier "
                "identities (Claude unified verification contract)",
            )
        if self.is_enabled(Mechanism.SELF_CORRECTION) and self.max_correction_attempts < 1:
            add("error", "correction_attempts", "max_correction_attempts must be >= 1")
        if self.routing_top_k is not None and not (1 <= self.routing_top_k <= self.num_banks):
            add(
                "error",
                "routing_top_k_range",
                f"routing_top_k must be within [1, {self.num_banks}] banks",
            )
        if not (0.0 <= self.routing_confidence <= 1.0):
            add("error", "routing_confidence_range", "routing_confidence must be in [0, 1]")
        if not (1 <= self.recursive_min_steps <= self.recursive_max_steps <= 8):
            add(
                "error",
                "recursive_step_bounds",
                "recursive steps must satisfy 1 <= min <= max <= 8 "
                "(Gemini bounded-loop guarantee)",
            )
        if not (0.0 <= self.replay_share <= 1.0):
            add("error", "replay_share_range", "replay_share must be in [0, 1]")
        if self.retention_projection and self.locked_groups and self.is_enabled(
            Mechanism.VERIFIED_LEARNING
        ):
            add(
                "warning",
                "retention_vs_acquisition",
                "retention projection plus locked groups can starve verified "
                "acquisition (Codex screen: retention 93.42% but acquisition "
                "31.71%); measure both, do not assume a combined gain",
            )
        if self.any_enabled() and self.hidden_dim <= 0:
            add(
                "error",
                "hidden_dim_not_declared",
                "hidden_dim must be declared explicitly when any mechanism "
                "is enabled; strict native tensor dimensions are enforced, "
                "never inferred",
            )
        if self.native_mode and self.num_banks != NativeInvariants().neural_banks:
            add(
                "error",
                "native_bank_count",
                f"native_mode requires exactly {NativeInvariants().neural_banks} "
                f"neural banks, got {self.num_banks}",
            )
        if self.num_banks <= 0:
            add("error", "bank_count_positive", "num_banks must be positive")
        if self.is_enabled(Mechanism.ADAPTIVE_ROUTING) and self.routing_sparse and (
            self.routing_top_k is None
        ):
            add(
                "warning",
                "sparse_without_top_k",
                "sparse dispatch without top_k executes every bank row-wise; "
                "no compute is saved",
            )
        return out

    def require_valid(self) -> None:
        errors = [c for c in self.conflicts() if c.severity == "error"]
        if errors:
            raise ValueError(
                "integration config conflicts: "
                + "; ".join(f"{c.code}: {c.message}" for c in errors)
            )
