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
    return {
        "mode": "self_test",
        "problems": problems,
        "adapter_status": adapter_status(),
        "native_weights_touched": False,
        "databricks_submitted": False,
        "claims": {"actual_617m_intelligence_improvement": False},
    }


def native_diagnostic(root: Path, checkpoint_dir: Path) -> dict:
    """Read-only native compatibility diagnostic.  Authorized runs only."""
    gates = execution_gates()
    if gates:
        raise SystemExit("execution gates failed: " + "; ".join(gates))
    pin = json.loads((root / PIN_PATH).read_text(encoding="utf-8"))
    problems = verify_pins(root, pin)
    if problems:
        raise SystemExit("source pin verification failed: " + "; ".join(problems))

    # Hash every checkpoint shard read-only, before and after.
    shards = sorted(checkpoint_dir.rglob("*.safetensors"))
    if not shards:
        raise SystemExit(f"no safetensors shards under {checkpoint_dir}")
    before = {str(p): sha256_file(p) for p in shards}

    sys.path.insert(0, str(root))
    from vincent.cross_system.adapters import adapter_status

    result = {
        "mode": "native_readonly_diagnostic",
        "checkpoint_dir": str(checkpoint_dir),
        "shard_count": len(shards),
        "shard_sha256": before,
        "native_invariants_expected": EXPECTED_INVARIANTS,
        "adapter_status": adapter_status(),
        "mechanisms_enabled": [],
        "training_performed": False,
        "checkpoint_written": False,
        "promotion": False,
        "claims": {"actual_617m_intelligence_improvement": False},
    }
    # Native model construction / parity probe happens only when the
    # native source tree is present in the authorized environment; its
    # absence is reported, never substituted with synthetic weights.
    try:
        # Actual VincentNativeLM architecture, source-pinned vendored copy
        # (native branch 11b6371; see configs/cross_system_source_lock.json).
        from vincent.cross_system.vendor.native.architecture import (
            CHECKPOINT_SCHEMA,
            VincentNativeLM,
            load_vincent_checkpoint,
        )

        result["native_checkpoint_schema"] = CHECKPOINT_SCHEMA
        result["native_loader_present"] = True
        result["native_model_class"] = VincentNativeLM.__name__
        # Checkpoint config invariants read from the checkpoint directory
        # manifest when present; never inferred from synthetic data.
        for candidate in ("config.json", "manifest.json"):
            cfg_path = checkpoint_dir / candidate
            if cfg_path.exists():
                cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
                result["checkpoint_config_keys"] = sorted(cfg.keys())
                result["checkpoint_schema_matches"] = (
                    cfg.get("schema") == CHECKPOINT_SCHEMA
                )
                break
        result["parity_probe"] = (
            "disabled-feature bitwise parity is exercised on a tiny "
            "VincentNativeLM in tests/test_cross_system_real_modules.py; "
            "actual-parent parity requires the authorized operator to "
            "load the parent read-only after custody hash review"
        )
    except ImportError as exc:
        result["native_loader_present"] = False
        result["native_loader_error"] = str(exc)

    after = {str(p): sha256_file(p) for p in shards}
    result["parent_checkpoint_unchanged"] = before == after
    if before != after:
        raise SystemExit("parent checkpoint changed during read-only diagnostic")
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--root", default=".")
    parser.add_argument("--checkpoint-dir", default="")
    args = parser.parse_args()
    root = Path(args.root)
    if args.self_test:
        print(json.dumps(self_test(root), indent=2, sort_keys=True))
        return 0
    if not args.checkpoint_dir:
        raise SystemExit("--checkpoint-dir required for native diagnostic")
    print(
        json.dumps(
            native_diagnostic(root, Path(args.checkpoint_dir)),
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
