"""Independent bounded, read-only parent-manifest preflight.

Use only on a separately authorized immutable custody directory. This checks
bytes and external root identity, not optimizer semantics or model quality.
It never invokes a model, broker, scheduler, or writes to the parent.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
from pathlib import Path
import re
import stat

SCHEMA = "vincent-native-heterogeneous-lm-v1"
HEX = re.compile(r"[0-9a-f]{64}")
NAME = re.compile(r"[a-zA-Z0-9_.-]{1,180}")
MANIFEST_CAP = 2 * 1024**2


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate manifest key")
        result[key] = value
    return result


def _valid_digest(value):
    return isinstance(value, str) and HEX.fullmatch(value) is not None


def _read(directory_fd, name, allowance, *, keep=False):
    if not isinstance(name, str) or not NAME.fullmatch(name) or name in (".", ".."):
        raise ValueError("invalid checkpoint member name")
    # Nonblocking open avoids hanging on attacker-supplied FIFOs; verify
    # regularity on the already-open file descriptor, not on a second path.
    fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK,
                 dir_fd=directory_fd)
    with os.fdopen(fd, "rb") as stream:
        initial = os.fstat(stream.fileno())
        if not stat.S_ISREG(initial.st_mode) or not 0 < initial.st_size <= allowance:
            raise ValueError("checkpoint member type or budget")
        digest = hashlib.sha256()
        chunks = []
        consumed = 0
        while True:
            data = stream.read(min(1024**2, allowance - consumed + 1))
            if not data:
                break
            consumed += len(data)
            if consumed > allowance or consumed > initial.st_size:
                raise ValueError("checkpoint member changed size")
            digest.update(data)
            if keep:
                chunks.append(data)
        final = os.fstat(stream.fileno())
        stamp = lambda st: (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
        if consumed != initial.st_size or stamp(initial) != stamp(final):
            raise ValueError("checkpoint member changed during read")
        return digest.hexdigest(), consumed, b"".join(chunks) if keep else None


def verify_native_parent(root, *, expected_manifest_sha256, max_bytes=1024**3):
    """Check a trusted external root and all declared members under a byte cap.

    A successful result is only a *preflight*; the reviewed expanded loader
    must still verify/load exact tensors using an immutable owner-controlled
    directory and the native Journal must verify optimizer/RNG continuation.
    No path, tensor name, digest, or raw state is returned to public logs.
    """
    if not _valid_digest(expected_manifest_sha256):
        raise ValueError("external manifest SHA-256 required")
    if type(max_bytes) is not int or not 0 < max_bytes <= 1024**3:
        raise ValueError("invalid checkpoint byte budget")
    root = Path(root).absolute()
    if root.resolve(strict=True) != root:
        raise ValueError("checkpoint directory traverses a symlink")
    fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        digest, size, raw = _read(fd, "provenance_manifest.json",
                                  min(MANIFEST_CAP, max_bytes), keep=True)
        if not hmac.compare_digest(digest, expected_manifest_sha256):
            raise ValueError("external parent manifest digest mismatch")
        manifest = json.loads(raw, object_pairs_hook=_unique)
        if manifest.get("schema") != SCHEMA or manifest.get("source_backbone", "missing") is not None:
            raise ValueError("unexpected parent schema")
        shards = manifest.get("shard_sha256")
        if not isinstance(shards, dict) or not 1 <= len(shards) <= 1024:
            raise ValueError("invalid shard declaration")
        if any(not isinstance(name, str) or not name.endswith(".safetensors")
               or not NAME.fullmatch(name) for name in shards):
            raise ValueError("invalid shard name")
        files = dict(shards)
        files.update({"config.json": manifest.get("config_sha256"),
                      "model.safetensors.index.json": manifest.get("index_sha256"),
                      "tokenizer.json": manifest.get("tokenizer_file_sha256")})
        if any(not _valid_digest(value) for value in files.values()):
            raise ValueError("invalid declared member digest")
        for name, expected in sorted(files.items()):
            actual, amount, _ = _read(fd, name, max_bytes - size)
            if not hmac.compare_digest(actual, expected):
                raise ValueError("parent member digest mismatch")
            size += amount
        return {"external_root_verified": True, "declared_members_verified": len(files),
                "verified_bytes": size, "native_execution_receipt": False,
                "optimizer_rng_restored": False}
    finally:
        os.close(fd)
