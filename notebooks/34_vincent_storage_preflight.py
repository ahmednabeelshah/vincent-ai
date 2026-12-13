# Databricks notebook source
"""Read-only capacity inspection plus a bounded write/read/delete probe.
Register this as a separate reviewed Vincent-only secondary workspace plan.
No weights downloaded, no model training, no changes to existing files.
"""
import hashlib,json,os,shutil,tempfile

PROBE_VOLUME = "/Volumes/workspace/default/vincent_checkpoints"
from pathlib import Path

def probe(root):
    root=Path(root)
    if not root.is_absolute() or not root.is_dir() or root.is_symlink() or not str(root).startswith("/Volumes/"):
        raise ValueError("Existing dedicated Unity Catalog volume directory required")
    # Require an explicitly configured Vincent path; never discover unrelated volumes.
    if not any("vincent" in part.lower() for part in root.parts):raise ValueError("Vincent-only directory required")
    payload=b"Vincent bounded storage preflight v1\n"*4096
    tmp=None
    try:
        with tempfile.NamedTemporaryFile(dir=root,prefix=".vincent-preflight-",delete=False) as f:
            tmp=Path(f.name);f.write(payload);f.flush();os.fsync(f.fileno())
        readback=tmp.read_bytes()
        if readback!=payload:raise ValueError("Write readback mismatch")
        d=shutil.disk_usage(root)
        result={"status":"VINCENT_VOLUME_RW_VERIFIED","bytes_written":len(payload),"sha256":hashlib.sha256(readback).hexdigest(),"mount_reported_total_bytes":d.total,"mount_reported_free_bytes":d.free,"remote_quota_verified":False,"cross_worker_mount_verified":False,"training_performed":False}
    finally:
        if tmp is not None:tmp.unlink(missing_ok=True)
    return result
if __name__=="__main__":
    if "dbutils" in globals():
        result = probe(PROBE_VOLUME)
        if "spark" in globals():
            principal = spark.sql("SELECT current_user() AS runner").first()["runner"]
            result["effective_runner_sha256"] = hashlib.sha256(principal.encode("utf-8")).hexdigest()
        dbutils.notebook.exit(json.dumps(result, allow_nan=False))
    else:
        root = os.environ.get("VINCENT_PREFLIGHT_VOLUME")
        if not root:
            raise RuntimeError("Set VINCENT_PREFLIGHT_VOLUME in the reviewed executor plan")
        print(json.dumps(probe(root),indent=2))
