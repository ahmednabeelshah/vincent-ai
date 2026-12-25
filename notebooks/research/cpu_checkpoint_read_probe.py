# Databricks notebook source
# Read-only metadata probe for the dedicated Vincent checkpoint Volume.
# No tensor shards, checkpoint payloads, optimizer state or RNG state are loaded.
# No writes, deletes, promotions, synchronization or Spark/SQL jobs are performed.

import hashlib
import json

VOLUME = "dbfs:/Volumes/workspace/default/vincent_checkpoint_sync"
MAX_MANIFEST_BYTES = 4 * 1024 * 1024
MAX_MANIFESTS = 2
ALLOWED_FIELDS = (
    "schema", "version", "checkpoint_id", "manifest_sha256",
    "parent_manifest_sha256", "parent_checkpoint_sha256",
    "base_checkpoint_sha256", "checkpoint_sha256", "created_at",
    "step", "tensor_count", "shard_count", "immutable_base", "state",
)


def finish(payload):
    # Emit only bounded, non-secret metadata; never print paths, identities or payloads.
    dbutils.notebook.exit(json.dumps(payload, sort_keys=True, separators=(",", ":")))


try:
    current_user = dbutils.notebook.entry_point.getDbutils().notebook().getContext().userName().get()
    identity_hash = hashlib.sha256(str(current_user).encode("utf-8")).hexdigest()[:16]
    identity_matches = str(current_user).strip().lower() == "vincent-checkpoint-sync"
except Exception:
    identity_hash = None
    identity_matches = False


if not identity_matches:
    finish({
        "status": "HOLD_RUN_AS_IDENTITY_UNVERIFIED",
        "identity_matches_checkpoint_sync": False,
        "identity_fingerprint": identity_hash,
        "writes_attempted": 0,
        "payload_bytes_read": 0,
    })

try:
    entries = dbutils.fs.ls(VOLUME)
except Exception as exc:
    finish({
        "status": "HOLD_VOLUME_LIST_DENIED",
        "error_type": type(exc).__name__,
        "identity_matches_checkpoint_sync": identity_matches,
        "identity_fingerprint": identity_hash,
        "writes_attempted": 0,
        "payload_bytes_read": 0,
    })

manifest_candidates = [
    entry for entry in entries
    if not entry.isDir()
    and str(entry.name).lower().endswith(".json")
    and "manifest" in str(entry.name).lower()
    and 0 < int(entry.size) <= MAX_MANIFEST_BYTES
]
manifest_receipts = []

for entry in manifest_candidates[:MAX_MANIFESTS]:
    try:
        raw = dbutils.fs.head(entry.path, MAX_MANIFEST_BYTES)
        raw_bytes = raw.encode("utf-8")
        if len(raw_bytes) > MAX_MANIFEST_BYTES:
            raise ValueError("manifest_limit_exceeded")
        manifest = json.loads(raw)
        if not isinstance(manifest, dict):
            raise ValueError("manifest_not_object")
        summary = {}
        for key in ALLOWED_FIELDS:
            value = manifest.get(key)
            if isinstance(value, str) and len(value) <= 512:
                summary[key] = value
            elif isinstance(value, (bool, int, float)):
                summary[key] = value
        manifest_receipts.append({
            "bytes": len(raw_bytes),
            "sha256": hashlib.sha256(raw_bytes).hexdigest(),
            "manifest": summary,
        })
    except Exception as exc:
        manifest_receipts.append({"status": "MANIFEST_READ_FAILED", "error_type": type(exc).__name__})

finish({
    "status": "READ_ACCESS_OK" if manifest_receipts else "HOLD_MANIFEST_NOT_FOUND",
    "volume_list_entries": len(entries),
    "manifest_candidates": len(manifest_candidates),
    "manifest_receipts": manifest_receipts,
    "identity_matches_checkpoint_sync": identity_matches,
    "identity_fingerprint": identity_hash,
    "writes_attempted": 0,
    "payload_bytes_read": 0,
    "max_manifest_bytes": MAX_MANIFEST_BYTES,
})
