"""Adapters binding the actual Claude, Codex and Gemini implementations.

Phase 1 mirrored their contracts in dependency-free code.  Phase 2 binds
the real modules when they are present in the tree (they live on their own
isolated branches today, so on this branch the adapters report
unavailability with exact provenance instead of silently falling back to a
stand-in).  When the branches are reconciled, these adapters delegate to:

* Claude  ``vincent.unified.{provenance,correction,curate,verification,
  promotion}`` — verified learning, self-correction, curation, gate.
* Codex   ``vincent.research.codex_adaptive.{fusion,learning,utilization}``
  — PyTorch routing/alignment/retention modules.
* Gemini  ``vincent.recursive_adaptive.{config,claude_bridge}`` — recursive
  adapter with native-compatible interface, disabled by default.

No functionality is duplicated here: translation and strict shape checks
only, then delegation.
"""
from __future__ import annotations

import importlib
import sys
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional, Sequence

from .config import SOURCE_BRANCHES, IntegrationConfig, Mechanism


class AdapterUnavailable(RuntimeError):
    """The real implementation is not in this tree; carries provenance."""


VENDORED = {
    "vincent.unified.provenance": "vincent.cross_system.vendor.claude_unified.provenance",
    "vincent.unified.correction": "vincent.cross_system.vendor.claude_unified.correction",
    "vincent.unified.curate": "vincent.cross_system.vendor.claude_unified.curate",
    "vincent.unified.verification": "vincent.cross_system.vendor.claude_unified.verification",
    "vincent.unified.promotion": "vincent.cross_system.vendor.claude_unified.promotion",
    "vincent.research.codex_adaptive.fusion": "vincent.cross_system.vendor.codex_adaptive.fusion",
    "vincent.research.codex_adaptive.learning": "vincent.cross_system.vendor.codex_adaptive.learning",
    "vincent.research.codex_adaptive.utilization": "vincent.cross_system.vendor.codex_adaptive.utilization",
    "vincent.recursive_adaptive.config": "vincent.cross_system.vendor.gemini_recursive.config",
    "vincent.recursive_adaptive.claude_bridge": "vincent.cross_system.vendor.gemini_recursive.claude_bridge",
}


def _import(module_name: str, source_key: str):
    """Bind the actual implementation: upstream module if present in the
    tree, otherwise the source-pinned vendored copy (see
    configs/cross_system_source_lock.json).  Never a stand-in."""
    try:
        return importlib.import_module(module_name)
    except ImportError:
        vendored = VENDORED.get(module_name)
        if vendored is not None:
            return importlib.import_module(vendored)
        source = SOURCE_BRANCHES[source_key]
        raise AdapterUnavailable(
            f"{module_name} is not present in this tree and has no vendored "
            f"pin; it lives on {source['branch']} @ {source['head']}."
        ) from None


def adapter_status() -> Dict[str, dict]:
    """Which real implementations are bindable in this tree, with provenance."""
    probes = {
        "claude_unified": ("vincent.unified.provenance", "claude_unified"),
        "codex_adaptive": ("vincent.research.codex_adaptive.fusion", "codex_adaptive"),
        "gemini_recursive": ("vincent.recursive_adaptive.config", "gemini_recursive"),
    }
    status: Dict[str, dict] = {}
    for name, (module_name, source_key) in probes.items():
        present = module_name in sys.modules
        bound_via = "upstream" if present else None
        if not present:
            try:
                importlib.import_module(module_name)
                present = True
                bound_via = "upstream"
            except Exception:
                vendored = VENDORED.get(module_name)
                if vendored is not None:
                    try:
                        importlib.import_module(vendored)
                        present = True
                        bound_via = "vendored_source_pinned"
                    except Exception as exc:
                        bound_via = f"unavailable: {exc}"
        status[name] = {
            "module": module_name,
            "present": present,
            "bound_via": bound_via,
            "source_branch": SOURCE_BRANCHES[source_key]["branch"],
            "source_head": SOURCE_BRANCHES[source_key]["head"],
        }
    return status


# --------------------------------------------------------------------------
# Claude: verified learning / self-correction / curation / promotion gate
# --------------------------------------------------------------------------

_ORIGIN_MAP = {
    "greedy": "model_greedy",
    "sample": "model_sample",
    "backtrack": "model_backtrack",
    "repair": "model_repair",
    "gold": "programmatic_gold",
}


@dataclass
class ClaudeAdapter:
    """Delegates to Claude's actual ``vincent.unified`` implementation."""

    provenance: Any
    correction: Any
    curate_module: Any
    verification: Any
    promotion: Any

    @classmethod
    def bind(cls) -> "ClaudeAdapter":
        return cls(
            provenance=_import("vincent.unified.provenance", "claude_unified"),
            correction=_import("vincent.unified.correction", "claude_unified"),
            curate_module=_import("vincent.unified.curate", "claude_unified"),
            verification=_import("vincent.unified.verification", "claude_unified"),
            promotion=_import("vincent.unified.promotion", "claude_unified"),
        )

    def to_claude_experience(
        self,
        *,
        kind: str,
        task: dict,
        candidate: str,
        origin: str,
        verdict: str,
        verifiers: Sequence[str],
        strict: bool,
        model_lineage: str,
        parent: Optional[str] = None,
        note: str = "",
    ):
        """Translate to Claude's Experience; its own validate() enforces
        proposer/verifier separation and verdict invariants."""
        if origin not in _ORIGIN_MAP:
            raise ValueError(f"unknown origin {origin!r}; expected {sorted(_ORIGIN_MAP)}")
        experience = self.provenance.Experience(
            kind=kind,
            task=task,
            candidate=candidate,
            origin=_ORIGIN_MAP[origin],
            verdict=verdict,
            verifiers=tuple(verifiers),
            strict=strict,
            model_lineage=model_lineage,
            parent=parent,
            note=note,
        )
        experience.validate()
        return experience

    def store(self, root: str):
        return self.provenance.ExperienceStore(root)

    def corrector(self, store, generate: Callable, **kwargs):
        # Claude signature: AnswerCorrector(store, generate, *, mode, lineage,
        # max_attempts, allow_gold, proposer)
        return self.correction.AnswerCorrector(store, generate, **kwargs)

    def curate(self, store, *, mode: str, **kwargs):
        # Claude signature: curate(store, *, mode, blocked_sids, cap_per_cell,
        # prefer_model_origin)
        return self.curate_module.curate(store, mode=mode, **kwargs)

    def verify_answer(self, task, text: str, mode: str, *, proposer: str, **kwargs):
        return self.verification.verify_answer(
            task, text, mode, proposer=proposer, **kwargs
        )

    def promotion_gate(self):
        return self.promotion.PromotionGate()


# --------------------------------------------------------------------------
# Codex: actual PyTorch routing / alignment / retention modules
# --------------------------------------------------------------------------

@dataclass
class CodexAdapter:
    """Delegates to Codex's actual PyTorch modules with strict shape checks."""

    fusion: Any
    learning: Any
    utilization: Any
    config: IntegrationConfig

    @classmethod
    def bind(cls, config: IntegrationConfig) -> "CodexAdapter":
        return cls(
            fusion=_import(
                "vincent.research.codex_adaptive.fusion", "codex_adaptive"
            ),
            learning=_import(
                "vincent.research.codex_adaptive.learning", "codex_adaptive"
            ),
            utilization=_import(
                "vincent.research.codex_adaptive.utilization", "codex_adaptive"
            ),
            config=config,
        )

    def _check_matrix(self, tensor, name: str, *, columns: Optional[int] = None):
        shape = tuple(tensor.shape)
        if len(shape) != 2:
            raise ValueError(f"{name} must be 2D [rows, features], got {shape}")
        if columns is not None and shape[1] != columns:
            raise ValueError(
                f"{name} has {shape[1]} columns, strict contract requires {columns}"
            )
        return shape

    def route_banks(self, logits, *, token_mask=None):
        cfg = self.config
        self._check_matrix(logits, "gate logits", columns=cfg.num_banks)
        return self.fusion.route_banks(
            logits,
            enabled=cfg.is_enabled(Mechanism.ADAPTIVE_ROUTING),
            top_k=cfg.routing_top_k,
            confidence=cfg.routing_confidence,
            token_mask=token_mask,
        )

    def dispatch_banks(self, hidden, banks, decision):
        cfg = self.config
        self._check_matrix(hidden, "hidden", columns=cfg.hidden_dim or None)
        if len(banks) != cfg.num_banks:
            raise ValueError(
                f"bank count mismatch: config declares {cfg.num_banks}, "
                f"{len(banks)} supplied"
            )
        return self.fusion.dispatch_banks(
            hidden, banks, decision, sparse=cfg.routing_sparse
        )

    def fit_alignment(self, source, target, *, ridge: float = 1e-4):
        if not self.config.is_enabled(Mechanism.REPRESENTATION_ALIGNMENT):
            raise ValueError("representation alignment is disabled in config")
        self._check_matrix(source, "alignment source")
        self._check_matrix(target, "alignment target", columns=self.config.hidden_dim or None)
        return self.fusion.fit_ridge_alignment(source, target, ridge=ridge)

    def apply_alignment(self, hidden, bridge):
        self._check_matrix(hidden, "hidden")
        return self.fusion.apply_alignment(hidden, bridge)

    def project_retention_gradients(self, primary, retention, **kwargs):
        return self.learning.project_retention_gradients(primary, retention, **kwargs)

    def parameter_utilization(self, *args, **kwargs):
        return self.utilization.parameter_utilization(*args, **kwargs)


# --------------------------------------------------------------------------
# Gemini: native-compatible recursive interface, disabled by default
# --------------------------------------------------------------------------

@dataclass
class GeminiAdapter:
    """Native-compatible interface to Gemini's recursive modules.

    Rejected mechanisms stay disabled: constructing the adapter never
    enables recursion, and enabling requires the config's explicit
    experimental acknowledgement (enforced by IntegrationConfig.validate).
    """

    config_module: Any
    config: IntegrationConfig
    _bridge_module: Any = None

    @classmethod
    def bind(cls, config: IntegrationConfig) -> "GeminiAdapter":
        # Config binds without torch; the bridge (torch) loads lazily on
        # wrap/parity so disabled-by-default checks run anywhere.
        return cls(
            config_module=_import(
                "vincent.recursive_adaptive.config", "gemini_recursive"
            ),
            config=config,
        )

    @property
    def bridge_module(self):
        if self._bridge_module is None:
            self._bridge_module = _import(
                "vincent.recursive_adaptive.claude_bridge", "gemini_recursive"
            )
        return self._bridge_module

    def recursive_config(self):
        cfg = self.config
        enabled = cfg.is_enabled(Mechanism.RECURSIVE_REASONING)
        if enabled and not cfg.experimental_acknowledged:
            raise ValueError(
                "recursive reasoning was rejected under matched compute; "
                "explicit experimental acknowledgement is required"
            )
        adaptive = cfg.is_enabled(Mechanism.ADAPTIVE_COMPUTATION)
        return self.config_module.RecursiveAdaptiveConfig(
            enabled=enabled,
            mode="adaptive_halting" if adaptive else "uniform_loop",
            max_steps=cfg.recursive_max_steps,
            halt_policy="hybrid_error_aware" if adaptive else "none",
            entropy_threshold=cfg.entropy_threshold,
        )

    def wrap_native_model(self, base_model):
        """Wrap a native model through Gemini's bridge; disabled config must
        preserve baseline behavior exactly (verified by their parity check)."""
        return self.bridge_module.wrap_vincent_model(
            base_model, self.recursive_config()
        )

    def verify_parity(self, base_model, probe_ids=None):
        # Gemini signature: verify_baseline_fallback_and_init_parity(
        # base_model, config, *, probe_ids)
        return self.bridge_module.verify_baseline_fallback_and_init_parity(
            base_model, self.recursive_config(), probe_ids=probe_ids
        )
