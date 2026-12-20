# Databricks notebook source
"""One-time public 4 KiB fixture only; no registry or model checkpoint access."""
import hashlib
import json
from pathlib import Path
VOLUME=Path("/Volumes/workspace/default/vincent_research_state")
FOLDER=VOLUME/"vincent-custody-fixture-20261220-331094190489110"
TARGET=FOLDER/"public-fixture.bin"
EXPECTED=hashlib.sha256(b"vincent-public-custody-fixture-v1-20261220").digest()*128
assert len(EXPECTED)==4096
report={"actual_model":False,"training_started":False,"optimizer_steps":0,
        "candidate_writes":0,"registry_writes":0,"promotion_allowed":False,
        "quality_claim_allowed":False,"free_capacity_verified":False,
        "provider_fence_verified":False,"fixture_bytes":0}
# Separate job, launched only after writer terminal verification and reconciliation.
# Read the exact known public fixture, never open for writing.
stage="READBACK"
try:
    if FOLDER.is_symlink() or TARGET.is_symlink() or not TARGET.is_file():
        raise ValueError("MISSING_OR_UNSAFE_FIXTURE")
    with TARGET.open("rb") as stream:
        actual=stream.read(4097)
    if actual!=EXPECTED or hashlib.sha256(actual).digest()!=hashlib.sha256(EXPECTED).digest():
        raise ValueError("FIXTURE_MISMATCH")
    report["fixture_bytes"]=4096
    status="UC_PUBLIC_FIXTURE_CROSS_JOB_READ_4096_VERIFIED_HOLD_CUSTODY"
except Exception as exc:
    status="UC_PUBLIC_FIXTURE_RESTORE_HOLD_"+stage+"_"+type(exc).__name__
report["status"]=status
dbutils.notebook.exit(json.dumps({"status":status,"execution_device":"cpu",
    "promotion_allowed":False,"quality_claim_allowed":False,
    "quality_gate":{"status":status,"metrics":report}},sort_keys=True,allow_nan=False))
