# Databricks notebook source
"""Remove only the exact, already verified public 4 KiB custody fixture."""
import hashlib
import json
import stat
from pathlib import Path

VOLUME = Path("/Volumes/workspace/default/vincent_research_state")
FOLDER = VOLUME / "vincent-custody-fixture-20261220-331094190489110"
TARGET = FOLDER / "public-fixture.bin"
EXPECTED = hashlib.sha256(b"vincent-public-custody-fixture-v1-20261220").digest() * 128
EXPECTED_SHA256 = hashlib.sha256(EXPECTED).hexdigest()
assert len(EXPECTED) == 4096

report = {
    "actual_model": False,
    "training_started": False,
    "optimizer_steps": 0,
    "candidate_writes": 0,
    "registry_writes": 0,
    "promotion_allowed": False,
    "quality_claim_allowed": False,
    "bytes_verified": 0,
    "bytes_removed": 0,
}
stage = "VOLUME"
try:
    if VOLUME.is_symlink() or not VOLUME.is_dir():
        raise ValueError("UNSAFE_VOLUME")
    stage = "NAMESPACE"
    if FOLDER.is_symlink() or not FOLDER.is_dir():
        raise ValueError("UNSAFE_OR_MISSING_NAMESPACE")
    stage = "CONTENTS"
    entries = list(FOLDER.iterdir())
    if len(entries) != 1 or entries[0].name != TARGET.name:
        raise ValueError("UNEXPECTED_NAMESPACE_CONTENTS")
    if TARGET.is_symlink():
        raise ValueError("SYMLINK_TARGET")
    info = TARGET.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_size != 4096:
        raise ValueError("UNEXPECTED_FILE_TYPE_OR_SIZE")
    stage = "CHECKSUM"
    actual = TARGET.read_bytes()
    actual_sha256 = hashlib.sha256(actual).hexdigest()
    if len(actual) != 4096 or actual != EXPECTED or actual_sha256 != EXPECTED_SHA256:
        raise ValueError("FIXTURE_CHECKSUM_MISMATCH")
    report["bytes_verified"] = 4096
    stage = "DELETE_EXACT_FILE"
    TARGET.unlink()
    stage = "REMOVE_EMPTY_NAMESPACE"
    FOLDER.rmdir()
    if TARGET.exists() or FOLDER.exists():
        raise ValueError("CLEANUP_READBACK_FAILED")
    report["bytes_removed"] = 4096
    status = "UC_PUBLIC_FIXTURE_CLEANUP_4096_VERIFIED"
except Exception as exc:
    status = "UC_PUBLIC_FIXTURE_CLEANUP_HOLD_" + stage + "_" + type(exc).__name__

report["status"] = status
dbutils.notebook.exit(json.dumps({
    "status": status,
    "execution_device": "cpu",
    "promotion_allowed": False,
    "quality_claim_allowed": False,
    "quality_gate": {"status": status, "metrics": report},
}, sort_keys=True, allow_nan=False))
