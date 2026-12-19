"""Cross-system integrator: one pipeline, six mechanisms, exact parity.

Pipeline order is deliberate and documented so ablations mean something:

    hidden -> [representation alignment] -> [adaptive routing dispatch]
           -> [recursive reasoning + adaptive halting] -> output

Verified learning / self-correction operate on the experience side and
feed curation; retention projection operates on gradients.  Checkpoint
compatibility is manifest-based: the shared baseline manifest is validated
against the native invariants, overlays are separate artifacts, and
optimizer continuity fields are preserved verbatim across overlay loads.
The parent checkpoint is never mutated by this layer.
"""
from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Mapping, Optional, Sequence

from .config import (
    SCHEMA_VERSION,
    SOURCE_BRANCHES,
    Conflict,
    IntegrationConfig,
    Mechanism,
    NativeInvariants,
)
from .learning import gradient_interference, project_retention_gradient
from .reasoning import ComputeTelemetry, RecursiveReasoner
from .routing import Bank, RoutingDecision, dispatch_banks, route_banks, routing_utilization
from .tensors import AlignmentBridge, Matrix, Vector, copy_matrix, shape

CHECKPOINT_SCHEMA = "vincent-cross-system-checkpoint-v1"


def _digest(payload: Mapping) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass
class CheckpointManifest:
    """Shared baseline identity plus separate, optional overlay state."""

    baseline_id: str
    native: Dict[str, int]
    optimizer: Dict[str, object]  # step, state_digest, groups: preserved verbatim
    config_digest: str = ""
    overlay: Optional[Dict[str, object]] = None
    schema: str = CHECKPOINT_SCHEMA

    def to_dict(self) -> dict:
        return {
            "schema": self.schema,
            "baseline_id": self.baseline_id,
            "native": dict(self.native),
            "optimizer": copy.deepcopy(self.optimizer),
            "config_digest": self.config_digest,
            "overlay": copy.deepcopy(self.overlay),
        }

    @classmethod
    def from_dict(cls, data: Mapping) -> "CheckpointManifest":
        if data.get("schema") != CHECKPOINT_SCHEMA:
            raise ValueError(f"unsupported checkpoint schema {data.get('schema')!r}")
        return cls(
            baseline_id=str(data["baseline_id"]),
            native=dict(data["native"]),
            optimizer=copy.deepcopy(dict(data["optimizer"])),
            config_digest=str(data.get("config_digest", "")),
            overlay=copy.deepcopy(data.get("overlay")),
        )

    def validate(self, invariants: NativeInvariants = NativeInvariants()) -> List[str]:
        problems = invariants.validate(self.native)
        for key in ("step", "state_digest", "groups"):
            if key not in self.optimizer:
                problems.append(f"optimizer continuity field missing: {key}")
        return problems

    def with_overlay(self, overlay: Mapping) -> "CheckpointManifest":
        """Return a new manifest; baseline and optimizer state are untouched."""
        problems = self.validate()
        if problems:
            raise ValueError("invalid baseline manifest: " + "; ".join(problems))
        return CheckpointManifest(
            baseline_id=self.baseline_id,
            native=dict(self.native),
            optimizer=copy.deepcopy(self.optimizer),
            config_digest=self.config_digest,
            overlay=copy.deepcopy(dict(overlay)),
        )

    def digest(self) -> str:
        return _digest(self.to_dict())


def load_shared_baseline(
    manifest_data: Mapping,
    *,
    invariants: NativeInvariants = NativeInvariants(),
    expected_config_digest: Optional[str] = None,
) -> CheckpointManifest:
    """Load and validate the shared baseline every arm must start from."""
    manifest = CheckpointManifest.from_dict(manifest_data)
    problems = manifest.validate(invariants)
    if problems:
        raise ValueError("shared baseline rejected: " + "; ".join(problems))
    if expected_config_digest and manifest.config_digest not in (
        "",
        expected_config_digest,
    ):
        raise ValueError(
            "checkpoint config digest mismatch: checkpoint was produced under "
            "a different integration config; refusing silent reinterpretation"
        )
    return manifest


@dataclass
class ForwardReport:
    output: Matrix
    routing: Optional[RoutingDecision] = None
    telemetry: Optional[ComputeTelemetry] = None
    utilization: Dict[str, object] = field(default_factory=dict)
    mechanisms_active: List[str] = field(default_factory=list)


class CrossSystemIntegrator:
    """Connects all six mechanisms behind one disabled-by-default config."""

    def __init__(
        self,
        config: Optional[IntegrationConfig] = None,
        *,
        alignment_bridge: Optional[AlignmentBridge] = None,
        refine_fn: Optional[Callable] = None,
    ) -> None:
        self.config = config or IntegrationConfig()
        self.config.require_valid()
        if self.config.is_enabled(Mechanism.REPRESENTATION_ALIGNMENT) and (
            alignment_bridge is None
        ):
            raise ValueError("alignment enabled but no fitted AlignmentBridge supplied")
        self.alignment_bridge = alignment_bridge
        self._refine_fn = refine_fn or (lambda state, anchor, step: copy_matrix(state))
        self._hidden_dim: Optional[int] = self.config.hidden_dim or None

    # -- provenance -------------------------------------------------------
    def provenance(self) -> dict:
        return {
            "schema": SCHEMA_VERSION,
            "config_digest": self.config.digest(),
            "sources": SOURCE_BRANCHES,
            "native_invariants": {
                "parameters": NativeInvariants().parameters,
                "neural_banks": NativeInvariants().neural_banks,
                "expansion_blocks": NativeInvariants().expansion_blocks,
                "dataset_registrations": NativeInvariants().dataset_registrations,
            },
        }

    def conflicts(self) -> List[Conflict]:
        return self.config.conflicts()

    # -- forward ----------------------------------------------------------
    def forward(
        self,
        hidden: Sequence[Sequence[float]],
        *,
        gate_logits: Optional[Sequence[Sequence[float]]] = None,
        banks: Optional[Sequence[Bank]] = None,
        logits_fn: Optional[Callable[[Matrix], Matrix]] = None,
        verifier_ok: Optional[Callable[[Matrix], bool]] = None,
    ) -> ForwardReport:
        cfg = self.config
        rows, dim = shape(hidden)
        if cfg.any_enabled() and dim != cfg.hidden_dim:
            raise ValueError(
                f"strict tensor dimension mismatch: config declares "
                f"hidden_dim={cfg.hidden_dim}, input has {dim}"
            )
        if self._hidden_dim is None:
            self._hidden_dim = dim
        elif dim != self._hidden_dim:
            raise ValueError(
                f"hidden dimension changed mid-stream: {self._hidden_dim} -> {dim}"
            )

        if not cfg.any_enabled():
            # Exact baseline parity: values are copied, never recomputed.
            return ForwardReport(output=copy_matrix(hidden))

        state = copy_matrix(hidden)
        active: List[str] = []
        routing: Optional[RoutingDecision] = None
        utilization: Dict[str, object] = {}

        if cfg.is_enabled(Mechanism.REPRESENTATION_ALIGNMENT):
            assert self.alignment_bridge is not None
            state = self.alignment_bridge.apply(
                state, strength=cfg.alignment_strength
            )
            active.append(Mechanism.REPRESENTATION_ALIGNMENT.value)

        if cfg.is_enabled(Mechanism.ADAPTIVE_ROUTING):
            if gate_logits is None or banks is None:
                raise ValueError("adaptive routing requires gate_logits and banks")
            # Strict bank-count validation with no native-default bypass:
            # the supplied banks and gate logits must match the configured
            # count exactly (27 in native_mode).
            if len(banks) != cfg.num_banks:
                raise ValueError(
                    f"bank count mismatch: config declares {cfg.num_banks} "
                    f"banks, {len(banks)} supplied"
                )
            gate_rows, gate_cols = shape(gate_logits)
            if gate_rows != rows or gate_cols != cfg.num_banks:
                raise ValueError(
                    f"gate logits shape {(gate_rows, gate_cols)} does not "
                    f"match (rows={rows}, banks={cfg.num_banks})"
                )
            routing = route_banks(
                gate_logits,
                enabled=True,
                top_k=cfg.routing_top_k,
                confidence=cfg.routing_confidence,
            )
            state = dispatch_banks(state, banks, routing, sparse=cfg.routing_sparse)
            utilization = routing_utilization(routing, sparse=cfg.routing_sparse)
            active.append(Mechanism.ADAPTIVE_ROUTING.value)

        telemetry: Optional[ComputeTelemetry] = None
        if cfg.is_enabled(Mechanism.RECURSIVE_REASONING) or cfg.is_enabled(
            Mechanism.ADAPTIVE_COMPUTATION
        ):
            reasoner = RecursiveReasoner(
                self._refine_fn,
                enabled=cfg.is_enabled(Mechanism.RECURSIVE_REASONING),
                adaptive=cfg.is_enabled(Mechanism.ADAPTIVE_COMPUTATION),
                max_steps=cfg.recursive_max_steps,
                min_steps=cfg.recursive_min_steps,
                halt_prob_threshold=cfg.halt_prob_threshold,
                entropy_threshold=cfg.entropy_threshold,
                convergence_delta_threshold=cfg.convergence_delta_threshold,
            )
            state, telemetry = reasoner.run(
                state, logits_fn=logits_fn, verifier_ok=verifier_ok
            )
            if cfg.is_enabled(Mechanism.RECURSIVE_REASONING):
                active.append(Mechanism.RECURSIVE_REASONING.value)
            if cfg.is_enabled(Mechanism.ADAPTIVE_COMPUTATION):
                active.append(Mechanism.ADAPTIVE_COMPUTATION.value)

        return ForwardReport(
            output=state,
            routing=routing,
            telemetry=telemetry,
            utilization=utilization,
            mechanisms_active=active,
        )

    # -- learning-side gradient policy ------------------------------------
    def gradient_step_policy(
        self,
        primary_gradient: Vector,
        retention_gradient: Optional[Vector] = None,
    ) -> dict:
        """Apply retention projection only when configured; always diagnose."""
        if retention_gradient is None:
            return {"gradient": list(primary_gradient), "diagnostics": None}
        diagnostics = gradient_interference(primary_gradient, retention_gradient)
        gradient = project_retention_gradient(
            primary_gradient,
            retention_gradient,
            enabled=self.config.retention_projection,
            min_cosine=self.config.retention_min_cosine,
        )
        return {"gradient": gradient, "diagnostics": diagnostics}
