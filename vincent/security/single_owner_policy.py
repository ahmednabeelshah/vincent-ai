"""Fail-closed single-owner authorization primitives (isolated research prototype).

No provider integration, key material, ACL changes, or production activation.
Signature verification is deliberately injected by the caller; this module does
not implement or store private keys.
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from typing import Callable, Mapping

FORBIDDEN = {"paid_compute", "gpu", "main", "production", "mutate_parent", "quantize", "prune", "distill"}
ACTIONS = {"read", "evaluate", "train-candidate", "publish-checkpoint", "recover"}


class AuthorizationError(ValueError):
    pass


def canonical_payload(manifest: Mapping) -> bytes:
    """Canonical JSON bytes; signature is detached and not included."""
    body = {k: v for k, v in manifest.items() if k != "signature"}
    return json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def validate_manifest(
    manifest: Mapping,
    *,
    verify_signature: Callable[[bytes, str, str], bool],
    current_epoch: int,
    allowed_commit: str,
    allowed_namespace: str,
    now: int | None = None,
) -> str:
    required = {
        "policy_version", "nonce", "action", "commit", "source_sha256",
        "checkpoint_sha256", "dataset_revisions", "namespace", "object_prefix",
        "max_read_bytes", "max_write_bytes", "deadline_seconds", "expires_at",
        "policy_epoch", "key_id", "signature", "constraints",
    }
    missing = required - set(manifest)
    if missing:
        raise AuthorizationError(f"missing fields: {sorted(missing)}")
    if manifest["action"] not in ACTIONS:
        raise AuthorizationError("unknown action")
    if not isinstance(manifest["constraints"], Mapping):
        raise AuthorizationError("constraints must be an object")
    if any(manifest["constraints"].get(flag) is not False for flag in FORBIDDEN):
        raise AuthorizationError("forbidden execution constraint enabled or unspecified")
    if not isinstance(manifest["dataset_revisions"], list):
        raise AuthorizationError("dataset_revisions must be a pinned list")
    if manifest["commit"] != allowed_commit or len(allowed_commit) != 40:
        raise AuthorizationError("commit is not allowlisted")
    for field_name in ("source_sha256", "checkpoint_sha256"):
        value = manifest[field_name]
        if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
            raise AuthorizationError(f"invalid {field_name}")
    if manifest["namespace"] != allowed_namespace:
        raise AuthorizationError("namespace is not allowlisted")
    if not str(manifest["object_prefix"]).startswith("staging/"):
        raise AuthorizationError("object prefix must be generation staging")
    if manifest["policy_epoch"] != current_epoch:
        raise AuthorizationError("revoked or stale policy epoch")
    current = int(time.time()) if now is None else int(now)
    if int(manifest["expires_at"]) <= current:
        raise AuthorizationError("authorization expired")
    if not 0 < int(manifest["deadline_seconds"]) <= 43200:
        raise AuthorizationError("deadline outside policy")
    for name in ("max_read_bytes", "max_write_bytes"):
        if not isinstance(manifest[name], int) or manifest[name] < 0:
            raise AuthorizationError(f"invalid {name}")
    if not isinstance(manifest["nonce"], str) or len(manifest["nonce"]) != 32:
        raise AuthorizationError("nonce must be 128-bit hex")
    try:
        bytes.fromhex(manifest["nonce"])
    except ValueError as exc:
        raise AuthorizationError("nonce must be 128-bit hex") from exc
    if not verify_signature(canonical_payload(manifest), str(manifest["key_id"]), str(manifest["signature"])):
        raise AuthorizationError("owner signature invalid")
    return hashlib.sha256(canonical_payload(manifest)).hexdigest()


@dataclass
class NonceRegistry:
    """Reference replay guard. Production must use durable atomic uniqueness."""
    used: set[str] = field(default_factory=set)

    def consume(self, nonce: str) -> None:
        if nonce in self.used:
            raise AuthorizationError("nonce replay")
        self.used.add(nonce)


@dataclass
class FenceRoot:
    """In-memory reference model for tests only; not a production CAS store."""
    revision: int = 0
    fence: int = 0
    active_lease: str | None = None
    writer: str | None = None

    def acquire(self, *, expected_revision: int, lease_id: str, writer: str) -> int:
        if expected_revision != self.revision:
            raise AuthorizationError("root revision conflict")
        if self.active_lease is not None:
            raise AuthorizationError("writer lease already active")
        self.fence += 1
        self.active_lease, self.writer = lease_id, writer
        return self.fence

    def commit(self, *, lease_id: str, writer: str, fence: int) -> int:
        if (lease_id, writer, fence) != (self.active_lease, self.writer, self.fence):
            raise AuthorizationError("stale or mismatched fencing token")
        self.revision += 1
        self.active_lease = None
        self.writer = None
        return self.revision
