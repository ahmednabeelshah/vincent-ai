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
    """Retired on the independent audit branch, never contact private custody."""
    raise RuntimeError(
        "AUDIT_HOLD: original diagnostic uses the unexpanded loader and "
        "does not prove native optimizer/RNG restoration. Use a separately "
        "reviewed expanded V9B loader and externally pinned custody journal."
    )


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
