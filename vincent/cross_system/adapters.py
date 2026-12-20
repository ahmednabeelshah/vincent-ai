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
    """Use exactly the source-locked vendored implementation in this tree.

    An unrelated upstream import or dependency failure must never silently
    change the implementation while preserving the old provenance claim.
    """
    vendored = VENDORED.get(module_name)
    if vendored is None:
        raise AdapterUnavailable(f"no locked module for {source_key}: {module_name}")
    try:
        return importlib.import_module(vendored)
    except ImportError as exc:
        raise AdapterUnavailable(
            f"locked {source_key} implementation unavailable: {vendored}"
        ) from exc


def adapter_status() -> Dict[str, dict]:
    """Probe the complete adapter dependency surface, not just one config."""
    status = {}
    for source_key, prefix in (
        ("claude_unified", "vincent.unified."),
        ("codex_adaptive", "vincent.research.codex_adaptive."),
        ("gemini_recursive", "vincent.recursive_adaptive."),
    ):
        modules = [name for name in VENDORED if name.startswith(prefix)]
        missing = []
        for name in modules:
            try:
                _import(name, source_key)
            except Exception:
                missing.append(name)
        status[source_key] = {
            "module": modules[0],
            "modules": modules,
            "missing_modules": missing,
            "present": not missing,
            "bound_via": "vendored_source_pinned" if not missing else "unavailable",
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

    def _check_tensor(self, tensor, name: str, *, columns: Optional[int] = None):
        shape = tuple(tensor.shape)
        if len(shape) < 2 or any(d <= 0 for d in shape):
            raise ValueError(f"{name} must be nonempty [..., features], got {shape}")
        if columns is not None and shape[-1] != columns:
            raise ValueError(f"{name} feature dimension differs from {columns}")
        return shape

    def _bank_count(self, layer_bank_count):
        count = self.config.num_banks if layer_bank_count is None else layer_bank_count
        if type(count) is not int or not 1 <= count <= self.config.num_banks:
            raise ValueError("invalid layer-local bank count")
        return count

    def _top_k(self, count):
        k = self.config.routing_top_k
        if k is not None and (type(k) is not int or not 1 <= k <= count):
            raise ValueError("routing_top_k exceeds declared layer-local count")
        return k

    def route_banks(self, logits, *, token_mask=None, layer_bank_count=None):
        """Standalone router; native disabled parity uses forward_native_layer."""
        cfg = self.config
        cfg.require_valid()
        count = self._bank_count(layer_bank_count)
        self._check_tensor(logits, "gate logits", columns=count)
        enabled = cfg.is_enabled(Mechanism.ADAPTIVE_ROUTING)
        return self.fusion.route_banks(
            logits, enabled=enabled,
            top_k=self._top_k(count) if enabled else None,
            confidence=cfg.routing_confidence, token_mask=token_mask,
        )

    def dispatch_banks(self, hidden, banks, decision, *, layer_bank_count=None,
                       rowwise=False):
        cfg = self.config
        cfg.require_valid()
        count = self._bank_count(layer_bank_count)
        self._check_tensor(hidden, "hidden", columns=cfg.hidden_dim or None)
        if len(banks) != count:
            raise ValueError("bank count mismatch")
        if decision.enabled != cfg.is_enabled(Mechanism.ADAPTIVE_ROUTING):
            raise ValueError("routing decision mismatches current feature switch")
        return self.fusion.dispatch_banks(
            hidden, banks, decision, sparse=cfg.routing_sparse, rowwise=rowwise,
        )

    def forward_native_layer(self, layer, hidden, *, token_mask=None,
                             rowwise=False, omit_peer=None):
        cfg = self.config
        cfg.require_valid()
        enabled = cfg.is_enabled(Mechanism.ADAPTIVE_ROUTING)
        if not enabled:
            # Exact omission/top-k/RNG semantics of the original layer.
            return layer(hidden, omit_peer=omit_peer)
        self._check_tensor(hidden, "native hidden", columns=cfg.hidden_dim or None)
        count = self._bank_count(len(layer.peers))
        return self.fusion.forward_native_layer(
            layer, hidden, enabled=True, top_k=self._top_k(count),
            confidence=cfg.routing_confidence, token_mask=token_mask,
            sparse=cfg.routing_sparse, rowwise=rowwise, omit_peer=omit_peer,
        )

    def fit_alignment(self, source, target, *, ridge=None, token_mask=None):
        cfg = self.config
        cfg.require_valid()
        if not cfg.is_enabled(Mechanism.REPRESENTATION_ALIGNMENT):
            raise ValueError("representation alignment is disabled in config")
        self._check_tensor(source, "alignment source")
        self._check_tensor(target, "alignment target", columns=cfg.hidden_dim or None)
        return self.fusion.fit_ridge_alignment(
            source, target, ridge=cfg.alignment_ridge if ridge is None else ridge,
            token_mask=token_mask,
        )

    def apply_alignment(self, hidden, bridge):
        cfg = self.config
        if not cfg.is_enabled(Mechanism.REPRESENTATION_ALIGNMENT):
            return hidden
        cfg.require_valid()
        self._check_tensor(hidden, "hidden", columns=cfg.hidden_dim or None)
        return self.fusion.apply_alignment(
            hidden, bridge, enabled=True, strength=cfg.alignment_strength,
        )

    def project_retention_gradients(self, primary, retention, *, groups,
                                    chunk_elements=65_536):
        self.config.require_valid()
        return self.learning.project_retention_gradients(
            primary, retention, groups=groups,
            enabled=self.config.retention_projection,
            min_cosine=self.config.retention_min_cosine,
            chunk_elements=chunk_elements,
        )

    def parameter_utilization(self, *args, **kwargs):
        return self.learning.parameter_utilization(*args, **kwargs)

    def parameter_inventory(self, model):
        return self.utilization.parameter_inventory(model)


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
        cfg.require_valid()
        enabled = cfg.is_enabled(Mechanism.RECURSIVE_REASONING)
        if enabled and not cfg.experimental_acknowledged:
            raise ValueError(
                "recursive reasoning was rejected under matched compute; "
                "explicit experimental acknowledgement is required"
            )
        adaptive = cfg.is_enabled(Mechanism.ADAPTIVE_COMPUTATION)
        if adaptive and not enabled:
            raise ValueError("adaptive computation requires recursive reasoning")
        return self.config_module.RecursiveAdaptiveConfig(
            enabled=enabled,
            mode="adaptive_halting" if adaptive else "uniform_loop",
            # uniform_loop always executes the shared native backbone and
            # requires its learned step-gate/anchor-mix parameters. The
            # recursive core otherwise leaves them None when this is false.
            share_backbone_layers=enabled and not adaptive,
            max_steps=cfg.recursive_max_steps,
            min_steps=cfg.recursive_min_steps,
            halt_prob_threshold=cfg.halt_prob_threshold,
            confidence_margin_threshold=cfg.confidence_margin_threshold,
            convergence_delta_threshold=cfg.convergence_delta_threshold,
            retention_replay_ratio=cfg.replay_share,
            seed=cfg.seed,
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
