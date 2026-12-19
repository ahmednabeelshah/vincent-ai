# Databricks notebook source
# MAGIC %md
# MAGIC # Muse cross-system 617M compatibility diagnostic (source-pinned)
# MAGIC
# MAGIC Prepared on `research/muse-cross-system-integration` for SUBSEQUENT
# MAGIC AUTHORIZED execution only.  This notebook was NOT submitted by its
# MAGIC author.  It is read-only: it hashes checkpoint shards, verifies native
# MAGIC invariants, checks disabled-by-default parity interfaces and adapter
# MAGIC availability.  It never trains, never writes a checkpoint, never
# MAGIC promotes, and keeps rejected recursive/adaptive mechanisms disabled.
# MAGIC
# MAGIC Execution gates (all must hold):
# MAGIC * explicit owner authorization env `MUSE_617M_DIAGNOSTIC_AUTHORIZED=1`
# MAGIC * free CPU only; refuses GitHub Actions and GPU runtimes
# MAGIC * source pins in `configs/muse_cross_system_617m_diagnostic.json`
# MAGIC   verified by SHA-256 before any native code is imported
# MAGIC * parent checkpoint opened read-only; hashes compared before/after

# COMMAND ----------
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

PIN_PATH = Path("configs/muse_cross_system_617m_diagnostic.json")
EXPECTED_INVARIANTS = {
    "parameters": 617426443,
    "neural_banks": 27,
    "expansion_blocks": 56,
    "dataset_registrations": 29,
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_pins(root: Path, pin: dict) -> list:
    """Verify every pinned source file hash; return problems."""
    problems = []
    for relative, expected in sorted(pin["file_sha256"].items()):
        path = root / relative
        if not path.exists():
            problems.append(f"missing pinned file {relative}")
        elif sha256_file(path) != expected:
            problems.append(f"pin mismatch {relative}")
    if pin["native_invariants"] != EXPECTED_INVARIANTS:
        problems.append("native invariants in pin file do not match expected")
    return problems


def execution_gates() -> list:
    problems = []
    if os.environ.get("GITHUB_ACTIONS") == "true":
        problems.append("refusing GitHub Actions: private native diagnostic")
    if os.environ.get("MUSE_617M_DIAGNOSTIC_AUTHORIZED") != "1":
        problems.append(
            "owner authorization env MUSE_617M_DIAGNOSTIC_AUTHORIZED=1 required"
        )
    return problems


def self_test(root: Path) -> dict:
    """Offline contract self-test: pins + synthetic integrity only.
    Runs anywhere on free CPU; touches no native weights."""
    pin = json.loads((root / PIN_PATH).read_text(encoding="utf-8"))
    problems = verify_pins(root, pin)
    sys.path.insert(0, str(root))
    from vincent.cross_system import (
        CheckpointState,
        IntegrationConfig,
        OptimizerState,
        TensorRecord,
    )
    from vincent.cross_system.adapters import adapter_status

    cfg = IntegrationConfig()
    assert not cfg.any_enabled(), "mechanisms must be disabled by default"
    state = CheckpointState(
        tensors={"probe": TensorRecord("probe", [2], "float64", [1.0, 2.0])},
        optimizer=OptimizerState(step=0, learning_rate=0.0),
        native=dict(EXPECTED_INVARIANTS),
    )
    problems.extend(state.verify_against_manifest(state.manifest()))
    # Vendored-source reconstruction verification (offline).
    sys.path.insert(0, str(root / "experiments"))
    try:
        from verify_vendored_sources import verify as verify_vendored

        problems.extend(verify_vendored(root))
    except Exception as exc:
        problems.append(f"vendored source verification error: {exc}")
    return {
        "mode": "self_test",
        "problems": problems,
        "adapter_status": adapter_status(),
        "native_weights_touched": False,
        "databricks_submitted": False,
        "claims": {"actual_617m_intelligence_improvement": False},
    }


def _hash_tree(root_dir: Path) -> dict:
    return {
        str(p.relative_to(root_dir)): sha256_file(p)
        for p in sorted(root_dir.rglob("*"))
        if p.is_file()
    }


def _optimizer_rng_inventory(checkpoint_dir: Path) -> dict:
    """Locate optimizer/RNG custody files; hash and parse what exists.
    Absence is reported as a problem by the caller, never fabricated."""
    inventory = {"files": {}, "step": None, "rng_sha256": None}
    for path in sorted(checkpoint_dir.rglob("*")):
        if not path.is_file():
            continue
        name = path.name.lower()
        if any(k in name for k in ("optimizer", "rng", "trainer_state")):
            inventory["files"][str(path.relative_to(checkpoint_dir))] = (
                sha256_file(path)
            )
            if path.suffix == ".json":
                try:
                    data = json.loads(path.read_text(encoding="utf-8"))
                except Exception:
                    continue
                if isinstance(data, dict):
                    inventory["step"] = data.get(
                        "step", data.get("global_step", inventory["step"])
                    )
                    if "rng_state_hex" in data:
                        inventory["rng_sha256"] = hashlib.sha256(
                            bytes.fromhex(data["rng_state_hex"])
                        ).hexdigest()
    return inventory


def native_diagnostic(root: Path, checkpoint_dir: Path) -> dict:
    """Actual read-only parent load, measurement, parity and integrity.

    Uses the existing authorized loader (vendored, source-pinned
    ``load_vincent_checkpoint``), which verifies every shard SHA-256
    against the custody provenance manifest before constructing the
    model.  CPU-only is enforced before torch is imported.
    """
    gates = execution_gates()
    if gates:
        raise SystemExit("execution gates failed: " + "; ".join(gates))
    pin = json.loads((root / PIN_PATH).read_text(encoding="utf-8"))
    problems = verify_pins(root, pin)
    if problems:
        raise SystemExit("source pin verification failed: " + "; ".join(problems))
    if not checkpoint_dir.is_dir():
        raise SystemExit(f"checkpoint directory not found: {checkpoint_dir}")

    # CPU-only enforcement before any torch import.
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    os.environ.setdefault("MKL_NUM_THREADS", "2")

    before = _hash_tree(checkpoint_dir)
    if not any(name.endswith(".safetensors") for name in before):
        raise SystemExit(f"no safetensors shards under {checkpoint_dir}")
    optimizer_before = _optimizer_rng_inventory(checkpoint_dir)

    sys.path.insert(0, str(root))
    import torch

    torch.set_num_threads(2)
    if torch.cuda.is_available():
        raise SystemExit("CPU-only violation: CUDA visible to diagnostic")
    from vincent.cross_system import IntegrationConfig
    from vincent.cross_system.adapters import GeminiAdapter, adapter_status
    from vincent.cross_system.vendor.native.architecture import (
        CHECKPOINT_SCHEMA,
        load_vincent_checkpoint,
    )

    # Actual read-only load through custody loader (verifies shard hashes).
    model, tokenizer, manifest = load_vincent_checkpoint(checkpoint_dir)
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
        if param.device.type != "cpu":
            raise SystemExit("CPU-only violation: parameter not on CPU")

    # Measured invariants from the loaded model/config, not constants.
    config = model.config
    measured = {
        "parameters": sum(p.numel() for p in model.parameters())
        + sum(b.numel() for b in model.buffers()),
        "trainable_parameters": sum(
            p.numel() for p in model.parameters() if p.requires_grad
        ),
        "neural_banks": len(model.peer_ids),
        "layers": len(model.layers),
        "expansion_blocks": int(
            config.get(
                "expansion_blocks",
                manifest.get("extra_provenance", {}).get(
                    "expansion_blocks", len(model.layers)
                ),
            )
        ),
        "dataset_registrations": int(
            config.get(
                "dataset_registrations",
                manifest.get("extra_provenance", {}).get(
                    "dataset_registrations", 0
                ),
            )
        ),
        "tensor_count": len(model.state_dict()),
        "peer_ids": list(model.peer_ids),
        "d_model": model.d_model,
        "vocab_size": model.vocab_size,
    }
    invariant_problems = []
    for key in ("parameters", "neural_banks", "expansion_blocks",
                "dataset_registrations"):
        if measured[key] != EXPECTED_INVARIANTS[key]:
            invariant_problems.append(
                f"measured {key}={measured[key]} != expected "
                f"{EXPECTED_INVARIANTS[key]}"
            )

    # Actual-parent disabled-feature bitwise parity: Gemini wrap with
    # every mechanism disabled must reproduce baseline logits exactly.
    probe_ids = torch.tensor(
        [[1, 2, 3, 4, 5, 6, 7, 8]], dtype=torch.long
    ) % model.vocab_size
    with torch.no_grad():
        baseline_logits = model(probe_ids)["logits"]
    cfg = IntegrationConfig()
    cfg.hidden_dim = model.d_model
    assert not cfg.any_enabled()
    wrapped = GeminiAdapter.bind(cfg).wrap_native_model(model)
    wrapped.eval()
    with torch.no_grad():
        wrapped_out = wrapped(probe_ids)
    wrapped_logits = (
        wrapped_out["logits"] if isinstance(wrapped_out, dict) else wrapped_out
    )
    parity_exact = bool(torch.equal(baseline_logits, wrapped_logits))
    max_logit_diff = float((baseline_logits - wrapped_logits).abs().max())

    after = _hash_tree(checkpoint_dir)
    optimizer_after = _optimizer_rng_inventory(checkpoint_dir)
    unchanged = before == after and optimizer_before == optimizer_after
    if not unchanged:
        invariant_problems.append("checkpoint files changed during diagnostic")
    if not parity_exact:
        invariant_problems.append(
            f"disabled-feature parity failed: max_logit_diff={max_logit_diff}"
        )
    if not optimizer_before["files"]:
        invariant_problems.append(
            "no optimizer/RNG custody files found in checkpoint directory; "
            "moments/clocks/RNG integrity cannot be verified from this "
            "directory alone"
        )

    result = {
        "mode": "native_readonly_diagnostic",
        "checkpoint_dir": str(checkpoint_dir),
        "checkpoint_schema": CHECKPOINT_SCHEMA,
        "manifest_peer_count": manifest.get("peer_count"),
        "measured_invariants": measured,
        "expected_invariants": EXPECTED_INVARIANTS,
        "invariant_problems": invariant_problems,
        "disabled_parity_exact": parity_exact,
        "disabled_parity_max_logit_diff": max_logit_diff,
        "optimizer_rng_before": optimizer_before,
        "optimizer_rng_after": optimizer_after,
        "checkpoint_files_before": before,
        "parent_checkpoint_unchanged": unchanged,
        "cpu_only": True,
        "mechanisms_enabled": [],
        "training_performed": False,
        "checkpoint_written": False,
        "promotion": False,
        "adapter_status": adapter_status(),
        "claims": {"actual_617m_intelligence_improvement": False},
    }
    if invariant_problems:
        result["problems"] = invariant_problems
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--root", default=".")
    parser.add_argument("--checkpoint-dir", default="")
    args = parser.parse_args()
    root = Path(args.root)
    if args.self_test:
        result = self_test(root)
        print(json.dumps(result, indent=2, sort_keys=True))
        return 1 if result["problems"] else 0
    if not args.checkpoint_dir:
        raise SystemExit("--checkpoint-dir required for native diagnostic")
    result = native_diagnostic(root, Path(args.checkpoint_dir))
    print(json.dumps(result, indent=2, sort_keys=True))
    return 1 if result.get("problems") else 0


if __name__ == "__main__":
    raise SystemExit(main())
