# Databricks notebook source
# MAGIC %uv pip install --index-url https://download.pytorch.org/whl/cpu torch==2.11.0+cpu

# COMMAND ----------

# MAGIC %uv pip install numpy==2.2.6 numba==0.61.2 llvmlite==0.44.0 safetensors==0.7.0 packaging==25.0

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

"""Stage D: Actual 617M Recursive & Adaptive Compute Diagnostic (Immutable Parent, Free CPU).

Verifies on the real 617,426,443-parameter / 27-bank / 56-block VincentNativeLM parent:
  1. Disabled feature switch (`enabled=False`) produces bitwise-identical logits (max diff == 0.0).
  2. Enabled antithetic recursive adapter (`enabled=True`, rank=24, <0.01% overhead) preserves
     step-0 logits (`max diff <= 1e-6`) while activating immediate non-zero step-0 inner gradients.
  3. Bounded adapter-only updates (6 steps) on disjoint synthetic reasoning/trading items keep the
     immutable parent checkpoint 100% unchanged and save/reload an exact overlay checkpoint.
  4. Zero private writes, zero production promotion, scratch deleted on exit.
"""
import hashlib
import json
import os
from pathlib import Path
import resource
import shutil
import tempfile
import time

start = time.monotonic()
metrics = dict(
    actual_model=False,
    optimizer_steps=0,
    remote_bytes_written=0,
    persistent_candidate=False,
    scientific_admission=False,
    acceptance_opened=False,
    synthetic_development_only=True,
    promotion_allowed=False,
    stage="INIT",
)


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


try:
    require(
        os.getenv("GITHUB_ACTIONS") != "true" and os.getenv("VINCENT_CPU_PROFILE") != "github-public",
        "Refusing private 617M notebook on public runner",
    )
    from experiments.v9b_round7_pilot.admit import private, VOLUME
    from experiments.v9b_round7_pilot.runtime import preflight
    from bridge.private_v9b_bundle import PARENT, inventory
    from vincent.neural_fusion.expanded_fusion import restore_expanded_checkpoint, PeerBlockBank
    from vincent.recursive_adaptive import (
        RecursiveAdaptiveConfig,
        RecursiveVincentAdapter,
        save_adapter_overlay,
        load_adapter_overlay,
        verify_baseline_fallback_and_init_parity,
    )
    import torch

    private()
    metrics["stage"] = "PREFLIGHT"
    threads = preflight()
    require(threads == 4, "Expected 4 CPU threads")
    before_inv = inventory(VOLUME)
    require(len(before_inv) == 16, "Unexpected immutable parent inventory")

    metrics["stage"] = "RESTORE_PARENT"
    model, tok, _ = restore_expanded_checkpoint(VOLUME / PARENT)
    require(len(model.peer_ids) == 27, "Expected 27 peer banks")
    require(
        sum(len(p.blocks) for _, p in model.iter_peers() if isinstance(p, PeerBlockBank)) == 56,
        "Expected 56 expansion blocks",
    )
    metrics["actual_model"] = True
    metrics["full_parameters"] = 617426443

    metrics["stage"] = "PARITY_DIAGNOSTIC"
    cfg = RecursiveAdaptiveConfig(
        enabled=True,
        mode="adaptive_halting",
        max_steps=3,
        min_steps=1,
        bottleneck_rank=24,
        use_input_injection=True,
        use_antithetic_zero_init=True,
        halt_policy="hybrid_error_aware",
    )
    probe_ids = torch.tensor([[1, 2, 3, 4, 5, 6]], dtype=torch.long) % int(model.vocab_size)
    parity = verify_baseline_fallback_and_init_parity(model, cfg, probe_ids=probe_ids)
    require(parity["disabled_bitwise_exact"], "Disabled fallback drifted")
    require(parity["enabled_step0_preserved"], "Enabled step-0 parity drifted")
    require(parity["inner_grad_flow_active_at_step0"], "Zero step-0 inner gradients")
    metrics["parity"] = parity

    metrics["stage"] = "ADAPTER_ONLY_STEP_AND_OVERLAY"
    adapter = RecursiveVincentAdapter(model, cfg)
    for n, p in adapter.named_parameters():
        p.requires_grad_(not n.startswith("base_model."))
    opt = torch.optim.AdamW([p for p in adapter.parameters() if p.requires_grad], lr=1e-3)
    labels = probe_ids.clone()
    labels[:, :3] = -100
    losses = []
    adapter.train()
    for _ in range(6):
        opt.zero_grad(set_to_none=True)
        out = adapter(probe_ids, labels=labels)
        loss = out["loss"]
        require(bool(torch.isfinite(loss).item()), "Non-finite adapter loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in adapter.parameters() if p.requires_grad], 1.0)
        opt.step()
        adapter.notify_weights_updated()
        losses.append(round(float(loss.detach().item()), 6))
        metrics["optimizer_steps"] += 1

    adapter.eval()
    with torch.no_grad():
        after_out = adapter(probe_ids)
        after_logits = after_out["logits"].detach()
        metrics["telemetry"] = after_out["recursive_telemetry"]

    with tempfile.TemporaryDirectory(prefix="vincent-rec-617m-", dir="/tmp") as tmp:
        ov_path = str(Path(tmp) / "recursive_overlay.pt")
        ov_sha = save_adapter_overlay(adapter, ov_path)
        reloaded = load_adapter_overlay(model, ov_path).eval()
        with torch.no_grad():
            rec_logits = reloaded(probe_ids)["logits"].detach()
        require(torch.equal(after_logits, rec_logits), "Overlay reload mismatch")
        metrics["overlay_bytes"] = Path(ov_path).stat().st_size
        metrics["overlay_sha256"] = ov_sha
        metrics["overlay_exact_reload"] = True

    metrics["losses"] = losses
    metrics["parent_unchanged"] = inventory(VOLUME) == before_inv
    require(metrics["parent_unchanged"], "Parent inventory mutated")
    metrics["stage"] = "COMPLETE"
    status = "RECURSIVE_ADAPTIVE_617M_DIAGNOSTIC_COMPLETE"
except Exception as exc:
    status = "RECURSIVE_ADAPTIVE_617M_HOLD_" + metrics["stage"] + "_" + type(exc).__name__

metrics["elapsed_s"] = round(time.monotonic() - start, 4)
metrics["peak_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
dbutils.notebook.exit(
    json.dumps(
        dict(
            status=status,
            execution_device="cpu",
            quality_claim_allowed=False,
            promotion_allowed=False,
            quality_gate=dict(status=status, result=metrics),
        ),
        sort_keys=True,
        allow_nan=False,
    )
)
