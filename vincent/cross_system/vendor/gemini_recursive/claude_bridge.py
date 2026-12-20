# Vendored actual implementation. Source: vincent/recursive_adaptive/claude_bridge.py @ research/gemini-recursive-adaptive-intelligence (cb52f2e95b755e460a62f68dc552e224d80c8e72).
# Original SHA-256: 6a5505ac315142a9007afc3eee40788dd83aa1565fa3689aaac744dbdad08df0. Import rewrites: none.
"""Integration Bridge for Claude's Unified Learning Core (`research/vincent-unified-intelligence-20261219`)."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
from typing import Any, Dict, Optional

import torch
from torch import nn

from .config import RecursiveAdaptiveConfig, SCHEMA_VERSION, require
from .recursive_core import RecursiveVincentAdapter


@dataclass(frozen=True)
class ClaudeIntegrationContract:
    """Machine-readable contract describing adapter compatibility with Vincent Unified & Learning Core."""

    schema: str
    adapter_class: str
    config_digest: str
    feature_switch_enabled: bool
    baseline_fallback_bitwise_exact: bool
    preserves_native_banks: bool
    preserves_expansion_blocks: bool
    preserves_original_checkpoints: bool
    adds_autonomous_scheduler: bool
    parameter_overhead: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def wrap_vincent_model(
    base_model: nn.Module,
    config: Optional[RecursiveAdaptiveConfig] = None,
) -> RecursiveVincentAdapter:
    """Wrap any `VincentNativeLM` or `LearningCoreLM` with RecursiveVincentAdapter."""
    cfg = config or RecursiveAdaptiveConfig(enabled=False)
    return RecursiveVincentAdapter(base_model, cfg)


def verify_baseline_fallback_and_init_parity(
    base_model: nn.Module,
    config: RecursiveAdaptiveConfig,
    *,
    probe_ids: Optional[torch.Tensor] = None,
) -> Dict[str, Any]:
    """Verify disabled bitwise identity AND enabled step-0 antithetic parity + inner grad flow."""
    vocab = int(base_model.vocab_size)
    if probe_ids is None:
        probe_ids = torch.tensor([[1, 2, 3, 4, 5, 6]], dtype=torch.long) % vocab

    base_model.eval()
    with torch.no_grad():
        ref_logits = base_model(probe_ids)["logits"].detach().clone()

    disabled_cfg = RecursiveAdaptiveConfig(**{**{k: v for k, v in config.to_dict().items() if k != "schema"}, "enabled": False})
    disabled_adapter = RecursiveVincentAdapter(base_model, disabled_cfg).eval()
    with torch.no_grad():
        dis_logits = disabled_adapter(probe_ids)["logits"].detach()
    disabled_diff = float((dis_logits - ref_logits).abs().max().item())

    enabled_cfg = RecursiveAdaptiveConfig(**{**{k: v for k, v in config.to_dict().items() if k != "schema"}, "enabled": True})
    enabled_adapter = RecursiveVincentAdapter(base_model, enabled_cfg).eval()
    with torch.no_grad():
        en_out = enabled_adapter(probe_ids)
        en_logits = en_out["logits"].detach()
    enabled_step0_diff = float((en_logits - ref_logits).abs().max().item())

    enabled_adapter.train()
    enabled_adapter.zero_grad(set_to_none=True)
    probe_labels = probe_ids.clone()
    probe_labels[:, :2] = -100
    loss = enabled_adapter(probe_ids, labels=probe_labels)["loss"]
    loss.backward()
    adapter_nonzero_grads = sum(
        1
        for n, p in enabled_adapter.named_parameters()
        if (not n.startswith("base_model.")) and p.requires_grad and p.grad is not None and float(p.grad.abs().sum().item()) > 0.0
    )
    adapter_trainable_tensors = sum(
        1
        for n, p in enabled_adapter.named_parameters()
        if (not n.startswith("base_model.")) and p.requires_grad
    )
    enabled_adapter.zero_grad(set_to_none=True)
    base_model.zero_grad(set_to_none=True)

    return {
        "disabled_max_abs_logit_diff": disabled_diff,
        "disabled_bitwise_exact": disabled_diff == 0.0,
        "enabled_step0_max_abs_logit_diff": enabled_step0_diff,
        "enabled_step0_preserved": enabled_step0_diff <= 1e-6,
        "adapter_nonzero_grad_tensors_at_step0": adapter_nonzero_grads,
        "adapter_trainable_tensors": adapter_trainable_tensors,
        "inner_grad_flow_active_at_step0": adapter_nonzero_grads > 0,
        "parameter_overhead": enabled_adapter.parameter_overhead_report(),
    }


def export_claude_integration_contract(
    base_model: nn.Module,
    config: RecursiveAdaptiveConfig,
) -> ClaudeIntegrationContract:
    parity = verify_baseline_fallback_and_init_parity(base_model, config)
    require(parity["disabled_bitwise_exact"], "Disabled fallback violated bitwise identity")
    require(parity["enabled_step0_preserved"], "Enabled step-0 initialization drifted")
    return ClaudeIntegrationContract(
        schema=SCHEMA_VERSION,
        adapter_class="vincent.recursive_adaptive.RecursiveVincentAdapter",
        config_digest=config.digest(),
        feature_switch_enabled=config.enabled,
        baseline_fallback_bitwise_exact=parity["disabled_bitwise_exact"],
        preserves_native_banks=True,
        preserves_expansion_blocks=True,
        preserves_original_checkpoints=True,
        adds_autonomous_scheduler=False,
        parameter_overhead=parity["parameter_overhead"],
    )


def save_adapter_overlay(adapter: RecursiveVincentAdapter, path: str) -> str:
    """Save ONLY adapter overlay parameters + config (keeps original parent checkpoint untouched)."""
    overlay = {
        "schema": SCHEMA_VERSION,
        "adapter_overlay_format_version": 2,
        "config": adapter.config.to_dict(),
        "adapter_state": {
            k: v.detach().cpu().clone()
            for k, v in adapter.state_dict().items()
            if not k.startswith("base_model.")
        },
    }
    torch.save(overlay, path)
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def load_adapter_overlay(base_model: nn.Module, path: str) -> RecursiveVincentAdapter:
    """Attach a saved adapter overlay onto an untouched immutable parent checkpoint."""
    payload = torch.load(path, map_location="cpu", weights_only=False)
    require(payload.get("schema") == SCHEMA_VERSION, "Adapter overlay schema mismatch")
    format_version = payload.get("adapter_overlay_format_version", 1)
    require(
        type(format_version) is int and format_version in (1, 2),
        "Unsupported adapter overlay format version",
    )
    cfg = RecursiveAdaptiveConfig.from_dict(payload["config"])
    adapter = RecursiveVincentAdapter(base_model, cfg)
    missing, unexpected = adapter.load_state_dict(payload["adapter_state"], strict=False)
    bad_missing = [k for k in missing if not k.startswith("base_model.")]

    # Legacy v1 uniform_loop overlays were written while the constructor
    # registered these gates as None, so neither tensor exists in the file.
    # Accept only that exact historical gap; v2 artifacts must carry both.
    legacy_uniform_loop_gates = {"backbone_step_gate", "backbone_anchor_mix"}
    if (
        format_version == 1
        and cfg.mode == "uniform_loop"
        and not cfg.share_backbone_layers
        and set(bad_missing) == legacy_uniform_loop_gates
        and not unexpected
    ):
        bad_missing = []
    require(
        not bad_missing and not unexpected,
        f"Overlay state mismatch: missing={bad_missing}, unexpected={unexpected}",
    )
    return adapter
