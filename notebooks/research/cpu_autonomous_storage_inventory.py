# Databricks notebook source
"""Read-only private infrastructure reconnaissance; no training/publication.

This records only non-sensitive evidence, never principal identifiers, tokens,
file names, signed URLs, private records, model bytes, or raw provider errors.
"""
import os
import json
import time
import hashlib
import shutil
from pathlib import Path

start = time.monotonic()
report = dict(optimizer_steps=0, actual_model_read=False, remote_bytes_written=0,
              promotion_allowed=False, independent_verifier_proven=False,
              remote_quota_verified=False, hard_no_paid_transfer_proven=False)

def require(ok, msg):
    if not ok:
        raise ValueError(msg)

def read_only():
    import requests
    root = Path("/Volumes/workspace/default/vincent_checkpoints")
    require(os.environ.get("GITHUB_ACTIONS") != "true" and
            os.environ.get("VINCENT_CPU_PROFILE") != "github-public", "private job")
    report["volume_visible"] = root.is_dir()
    report["scratch_free_bytes"] = shutil.disk_usage("/tmp").free
    parent = root / "native_sampled_recovery_v9b"
    manifest = parent / "provenance_manifest.json"
    # Read only the pinned small manifest, not any weights or corpus.
    if manifest.is_file() and manifest.stat().st_size <= 4*1024**2:
        raw = manifest.read_bytes()
        report["parent_manifest_matches"] = hashlib.sha256(raw).hexdigest() == (
            "bea9feceb327c662184baaba43d5f9a54a148ea5da7951c404e0c08c4479f661")
        if report["parent_manifest_matches"]:
            doc = json.loads(raw)
            files = list(doc["shard_sha256"]) + ["config.json","tokenizer.json",
                "model.safetensors.index.json","provenance_manifest.json"]
            require(1 <= len(files) <= 256 and all(Path(n).name == n for n in files), "names")
            report["parent_all_files_visible"] = all((parent/n).is_file() and
                not (parent/n).is_symlink() for n in files)
            if report["parent_all_files_visible"]:
                report["parent_total_file_bytes"] = sum((parent/n).stat().st_size for n in files)
                report["parent_file_count"] = len(files)
    report["cas_namespace_exists"] = (root/"checkpoint_custody"/"cas-v2").is_dir()
    # Probe existing provider metadata. ACL counts cannot prove role separation,
    # and free scratch is not remote volume quota.
    try:
        from databricks.sdk import WorkspaceClient
        from databricks.sdk.service.catalog import SecurableType
        w = WorkspaceClient()
        volume = w.volumes.read(name="workspace.default.vincent_checkpoints")
        report["volume_metadata_read"] = volume is not None
        grants = w.grants.get(SecurableType.VOLUME,"workspace.default.vincent_checkpoints")
        report["explicit_grants_visible"] = grants is not None
        report["explicit_grantee_count"] = len(grants.privilege_assignments or [])
    except Exception as exc:
        report["volume_metadata_status"] = type(exc).__name__
    # The owner already provisioned this specific restricted backup credential.
    # Fixed allowlisted GETs only, redirects disabled. Never print headers/body.
    try:
        token = dbutils.secrets.get("vincent-backup","github-token")
        require(isinstance(token,str) and len(token)>20,"credential")
        report["backup_secret_acl_read"] = True
        with requests.Session() as s:
            s.trust_env = False
            s.headers.update({"Authorization":"Bearer "+token,
                "Accept":"application/vnd.github+json","X-GitHub-Api-Version":"2022-11-28"})
            api = "https://api.github.com/repos/ahmednabeelshah/vincent-checkpoints"
            def get(suffix):
                with s.get(api+suffix,timeout=(8,15),allow_redirects=False) as resp:
                    if resp.status_code != 200:
                        raise ValueError("metadata access")
                    return resp.json()
            r = get("")
            require(r.get("id")==1498863129 and r.get("private") is True and
                    r.get("archived") is False,"repository identity")
            report["backup_repo_read_verified"] = True
            report["backup_repo_push_metadata"] = r.get("permissions",{}).get("push") is True
            release = get("/releases/484448688")
            report["pinned_release_immutable"] = (
                release.get("id")==484448688 and release.get("immutable") is True and
                release.get("draft") is False)
            report["pinned_release_asset_bytes"] = sum(a["size"] for a in release.get("assets",[]))
            require(report["pinned_release_immutable"] and
                    report["pinned_release_asset_bytes"]==872249716,"release identity")
            s.headers.pop("Authorization",None)
        del token
    except Exception as exc:
        report["backup_git_status"] = type(exc).__name__
    # Keep all unknowns explicit. No credential, ACL, write, billing or lease
    # mutations and no scientific approval from the researcher identity.

try:
    read_only()
    status="AUTONOMOUS_STORAGE_INVENTORY_COMPLETE"
except Exception as exc:
    report["error_type"]=type(exc).__name__
    status="AUTONOMOUS_STORAGE_INVENTORY_HOLD"
report["elapsed_s"]=time.monotonic()-start
dbutils.notebook.exit(json.dumps(dict(status=status,execution_device="cpu",
    quality_claim_allowed=False,promotion_allowed=False,
    quality_gate=dict(status=status,result=report)),sort_keys=True,allow_nan=False))
