"""Opt-in v2 CAS backend for the existing private Databricks Files namespace.

Disabled without a fresh, independently pinned private admission proving
atomic create-if-absent, ACL, one-writer lease, capacity and zero-cost transfer.
Neither this adapter nor provider documentation establishes those facts.
No connection is created and no credentials are handled by this module.
"""
from datetime import datetime, timezone
from io import BytesIO

from . import checkpoint_custody as legacy
from . import checkpoint_cas_v2 as c

ROOT = legacy.VOLUME.rsplit("/", 1)[0] + "/cas-v2"


def admitted_budget(receipt, expected_sha256, *, now=None):
    """Validate a protected executor's capacity receipt, not an approval issuer."""
    c.admit(c.valid_id(expected_sha256) and c.digest(c.canonical(receipt)) == expected_sha256,
            "unreviewed capacity receipt")
    c.admit(receipt.get("host") == legacy.HOST and receipt.get("root") == ROOT,
            "wrong private namespace")
    for k in ("private_acl_verified", "atomic_create_if_absent_verified", "single_writer_verified",
              "zero_incremental_cost_verified", "provider_hard_no_paid_verified"):
        c.admit(receipt.get(k) is True, "private capacity/atomicity prerequisite")
    c.admit(isinstance(receipt.get("lease_id"), str) and len(receipt["lease_id"]) >= 16,
            "exclusive executor lease required")
    now = now or datetime.now(timezone.utc)
    try:
        issued = datetime.fromisoformat(receipt["issued_utc"])
        expires = datetime.fromisoformat(receipt["expires_utc"])
        c.admit(issued.tzinfo is not None and expires.tzinfo is not None
                and issued <= now < expires and (expires-issued).total_seconds() <= 3600,
                "stale capacity receipt")
    except (KeyError, TypeError, ValueError) as e:
        raise c.Capacity("invalid or stale capacity timestamp") from e
    fields = ("remaining_storage_bytes", "storage_reserve_bytes", "remaining_transfer_bytes",
              "remaining_object_count", "manifest_memory_bytes", "remaining_scratch_bytes")
    c.admit(all(type(receipt.get(k)) is int and receipt[k] >= 0 for k in fields),
            "measured capacity fields required")
    c.admit(receipt["remaining_storage_bytes"] >= receipt["storage_reserve_bytes"] > 0,
            "reserve must remain available")
    return c.Budget(receipt["remaining_storage_bytes"]-receipt["storage_reserve_bytes"],
                    receipt["remaining_transfer_bytes"], receipt["remaining_object_count"],
                    receipt["manifest_memory_bytes"], receipt["remaining_scratch_bytes"])


class FilesStore:
    """Existing authenticated WorkspaceClient, no new service or scope.

    The caller must verify provider semantics with a bounded non-sensitive
    private smoke test first. Do not use a FUSE rename/link as proof. Require
    existing protected directories; this constructor performs no writes.
    """
    def __init__(self, client, receipt, expected_sha256):
        legacy.private_scope()
        self.budget = admitted_budget(receipt, expected_sha256)
        c.admit(client.config.host.rstrip("/") == legacy.HOST, "wrong workspace")
        from databricks.sdk.errors import NotFound
        self.files = client.files
        self.not_found = NotFound

    def path(self, kind, key):
        c.check(kind in ("chunks", "commits") and c.valid_id(key), "CAS address")
        return ROOT + "/" + kind + "/" + key

    def size(self, kind, key):
        try:
            n = self.files.get_metadata(self.path(kind,key)).content_length
        except self.not_found as e:
            raise FileNotFoundError("CAS object missing") from e
        c.check(type(n) is int and n > 0, "provider object length")
        return n

    def exists(self, kind, key):
        try:
            self.size(kind,key)
            return True
        except FileNotFoundError:
            return False

    def read(self, kind, key):
        try:
            return self.files.download(self.path(kind,key)).contents
        except self.not_found as e:
            raise FileNotFoundError("CAS object missing") from e

    def put(self, kind, key, data):
        c.check(c.digest(data) == key, "CAS identity")
        # If transfer is interrupted, caller re-admits capacity and retries
        # same identity. A corrupt existing object is never overwritten.
        self.files.upload(self.path(kind,key), BytesIO(data), overwrite=False, use_parallel=False)
