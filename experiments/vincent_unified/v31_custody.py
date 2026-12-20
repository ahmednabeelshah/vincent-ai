"""Protected POSIX CAS, checkpoint lineage, budgeted GC and fenced leases.

This is a local contract adapter. A private shared mount, authoritative root
registry, independent custody verifier and remote object store are external
requirements; this module does not provision any of them.
"""
import fcntl
import hashlib
import json
import os
import secrets
import stat
import time
from contextlib import contextmanager
from pathlib import Path

DEFAULT_STORAGE_BUDGET_BYTES = 2 * 1024**3
_HEX = frozenset("0123456789abcdef")


def _secure_dir(path):
    p = Path(path)
    if not p.is_absolute() or p != p.resolve() or p.is_symlink():
        raise ValueError("CUSTODY_ROOT_NOT_CANONICAL")
    p.mkdir(parents=True, exist_ok=True, mode=0o700)
    s = p.stat()
    if not stat.S_ISDIR(s.st_mode) or s.st_uid != os.geteuid() or stat.S_IMODE(s.st_mode) & 0o077:
        raise ValueError("CUSTODY_ROOT_PERMISSIONS")
    return p


def _atomic(path, data):
    tmp = path.with_name(path.name + ".tmp-" + secrets.token_hex(8))
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
        dfd = os.open(path.parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        try:
            os.fsync(dfd)
        finally:
            os.close(dfd)
    finally:
        try:
            tmp.unlink()
        except FileNotFoundError:
            pass


def _read_owned_regular(path, *, missing_ok=False):
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    except FileNotFoundError:
        if missing_ok:
            return None
        raise
    try:
        info = os.fstat(fd)
        if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid()
                or stat.S_IMODE(info.st_mode) & 0o077 or info.st_nlink != 1):
            raise ValueError("CUSTODY_FILE_PERMISSIONS")
        with os.fdopen(fd, "rb") as stream:
            fd = -1
            return stream.read()
    finally:
        if fd >= 0:
            os.close(fd)


def _digest_ok(value):
    return isinstance(value, str) and len(value) == 64 and all(c in _HEX for c in value)


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


class CheckpointCAS:
    """SHA-256 immutable objects with atomic publication and a hard byte budget."""

    MANIFEST_SCHEMA = "vincent-checkpoint-manifest-v1"

    def __init__(self, root, storage_budget_bytes=DEFAULT_STORAGE_BUDGET_BYTES):
        if type(storage_budget_bytes) is not int or storage_budget_bytes <= 0:
            raise ValueError("INVALID_CAS_STORAGE_BUDGET")
        self.root = _secure_dir(Path(root))
        self.objects = _secure_dir(self.root / "objects")
        self.lock_path = self.root / ".cas.lock"
        self.storage_budget_bytes = storage_budget_bytes

    @contextmanager
    def _locked(self):
        fd = os.open(self.lock_path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
        locked = False
        try:
            info = os.fstat(fd)
            if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid()
                    or stat.S_IMODE(info.st_mode) & 0o077 or info.st_nlink != 1):
                raise ValueError("CAS_LOCK_PERMISSIONS")
            fcntl.flock(fd, fcntl.LOCK_EX)
            locked = True
            yield
        finally:
            if locked:
                fcntl.flock(fd, fcntl.LOCK_UN)
            os.close(fd)

    def _object_path(self, digest):
        if not _digest_ok(digest):
            raise ValueError("INVALID_CAS_DIGEST")
        folder = self.objects / digest[:2]
        if folder.is_symlink():
            raise ValueError("CAS_OBJECT_DIRECTORY_SYMLINK")
        if not folder.exists():
            raise FileNotFoundError("CAS_OBJECT_MISSING")
        info = folder.stat()
        if (not stat.S_ISDIR(info.st_mode) or info.st_uid != os.geteuid()
                or stat.S_IMODE(info.st_mode) & 0o077):
            raise ValueError("CAS_OBJECT_DIRECTORY_PERMISSIONS")
        return folder / digest[2:]

    def _iter_objects(self):
        found = []
        for folder in self.objects.iterdir():
            if folder.is_symlink():
                raise ValueError("CAS_OBJECT_DIRECTORY_SYMLINK")
            if not folder.is_dir() or len(folder.name) != 2 or any(c not in _HEX for c in folder.name):
                continue
            directory_info = folder.stat()
            if (directory_info.st_uid != os.geteuid()
                    or stat.S_IMODE(directory_info.st_mode) & 0o077):
                raise ValueError("CAS_OBJECT_DIRECTORY_PERMISSIONS")
            for path in folder.iterdir():
                if len(path.name) != 62 or any(c not in _HEX for c in path.name):
                    continue
                if path.is_symlink():
                    raise ValueError("CAS_OBJECT_SYMLINK")
                info = path.stat()
                if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid()
                        or stat.S_IMODE(info.st_mode) & 0o077 or info.st_nlink != 1):
                    raise ValueError("CAS_OBJECT_TYPE_OWNER_OR_LINKS")
                found.append((folder.name + path.name, path, info.st_size, info.st_mtime))
        return found

    def _usage_unlocked(self):
        return sum(size for _, _, size, _ in self._iter_objects())

    def usage_bytes(self):
        with self._locked():
            return self._usage_unlocked()

    def _get_unlocked(self, digest):
        data = _read_owned_regular(self._object_path(digest))
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError("CAS_CORRUPTION")
        return data

    def get(self, digest):
        with self._locked():
            return self._get_unlocked(digest)

    def _put_unlocked(self, data):
        if type(data) is not bytes or not data:
            raise ValueError("INVALID_CHECKPOINT_BYTES")
        digest = hashlib.sha256(data).hexdigest()
        folder = _secure_dir(self.objects / digest[:2])
        path = folder / digest[2:]
        if path.exists() or path.is_symlink():
            if path.is_symlink() or hashlib.sha256(self._get_unlocked(digest)).hexdigest() != digest:
                raise ValueError("CAS_CORRUPTION")
            return digest
        if self._usage_unlocked() + len(data) > self.storage_budget_bytes:
            raise ValueError("CAS_STORAGE_BUDGET_EXCEEDED")
        _atomic(path, data)
        if hashlib.sha256(self._get_unlocked(digest)).hexdigest() != digest:
            raise ValueError("CAS_READBACK_MISMATCH")
        return digest

    def put(self, data):
        with self._locked():
            return self._put_unlocked(data)

    def _verify_manifest_unlocked(self, manifest_sha256, visiting=None):
        if not _digest_ok(manifest_sha256):
            raise ValueError("INVALID_CHECKPOINT_MANIFEST_DIGEST")
        visiting = set() if visiting is None else visiting
        if manifest_sha256 in visiting:
            raise ValueError("CHECKPOINT_LINEAGE_CYCLE")
        visiting.add(manifest_sha256)
        try:
            raw = self._get_unlocked(manifest_sha256)
            try:
                manifest = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                raise ValueError("CHECKPOINT_MANIFEST_INVALID") from None
            required = {"schema", "checkpoint_sha256", "parent_manifest_sha256", "metadata"}
            if not isinstance(manifest, dict) or set(manifest) != required or manifest["schema"] != self.MANIFEST_SCHEMA or not _digest_ok(manifest["checkpoint_sha256"]) or not isinstance(manifest["metadata"], dict):
                raise ValueError("CHECKPOINT_MANIFEST_INVALID")
            self._get_unlocked(manifest["checkpoint_sha256"])
            parent = manifest["parent_manifest_sha256"]
            lineage = []
            if parent is not None:
                if not _digest_ok(parent):
                    raise ValueError("CHECKPOINT_PARENT_INVALID")
                lineage = self._verify_manifest_unlocked(parent, visiting)["lineage"]
            return {
                "manifest_sha256": manifest_sha256,
                "checkpoint_sha256": manifest["checkpoint_sha256"],
                "parent_manifest_sha256": parent,
                "metadata": manifest["metadata"],
                "lineage": lineage + [manifest_sha256],
            }
        finally:
            visiting.remove(manifest_sha256)

    def verify_checkpoint(self, manifest_sha256):
        with self._locked():
            return self._verify_manifest_unlocked(manifest_sha256)

    def put_checkpoint(self, checkpoint_bytes, *, parent_manifest_sha256=None, metadata=None):
        metadata = {} if metadata is None else metadata
        if not isinstance(metadata, dict):
            raise ValueError("CHECKPOINT_METADATA_INVALID")
        try:
            _canonical(metadata)
        except (TypeError, ValueError):
            raise ValueError("CHECKPOINT_METADATA_INVALID") from None
        with self._locked():
            if parent_manifest_sha256 is not None:
                self._verify_manifest_unlocked(parent_manifest_sha256)
            checkpoint_digest = self._put_unlocked(checkpoint_bytes)
            manifest = {
                "schema": self.MANIFEST_SCHEMA,
                "checkpoint_sha256": checkpoint_digest,
                "parent_manifest_sha256": parent_manifest_sha256,
                "metadata": metadata,
            }
            manifest_digest = self._put_unlocked(_canonical(manifest))
            return self._verify_manifest_unlocked(manifest_digest)

    def garbage_collect(self, live_manifest_sha256s, *, grace_seconds=86400, now=None, dry_run=True, verify_roots=None):
        """Collect unreachable objects; destructive mode requires independent root proof."""
        if not isinstance(live_manifest_sha256s, (list, tuple, set, frozenset)) or any(not _digest_ok(x) for x in live_manifest_sha256s) or type(grace_seconds) is not int or grace_seconds < 0 or type(dry_run) is not bool:
            raise ValueError("INVALID_CAS_GC_ARGUMENTS")
        roots = tuple(sorted(set(live_manifest_sha256s)))
        timestamp = int(time.time() if now is None else now)
        if type(timestamp) is not int or timestamp < 0:
            raise ValueError("INVALID_CAS_GC_TIME")
        with self._locked():
            # Authorize destructive GC while holding the same stable lock that
            # serializes checkpoint publication and reachability computation.
            if not dry_run and (
                not roots or verify_roots is None or verify_roots(roots) is not True
            ):
                raise ValueError("CAS_GC_ROOT_AUTHORITY_REQUIRED")
            reachable = set()
            for root in roots:
                verified = self._verify_manifest_unlocked(root)
                reachable.update(verified["lineage"])
                for manifest_sha in verified["lineage"]:
                    reachable.add(self._verify_manifest_unlocked(manifest_sha)["checkpoint_sha256"])
            cutoff = timestamp - grace_seconds
            candidates = [(digest, path, size) for digest, path, size, mtime in self._iter_objects() if digest not in reachable and mtime <= cutoff]
            reclaimed = sum(size for _, _, size in candidates)
            if not dry_run:
                for _, path, _ in candidates:
                    path.unlink()
                for directory in {path.parent for _, path, _ in candidates}:
                    dfd = os.open(directory, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
                    try:
                        os.fsync(dfd)
                    finally:
                        os.close(dfd)
                dfd = os.open(self.objects, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
                try:
                    os.fsync(dfd)
                finally:
                    os.close(dfd)
            return {
                "status": "DRY_RUN" if dry_run else "DELETED",
                "live_roots": list(roots),
                "candidate_object_sha256": sorted(d for d, _, _ in candidates),
                "candidate_count": len(candidates),
                "reclaimed_bytes": reclaimed,
                "remaining_bytes": self._usage_unlocked(),
            }


class RemoteCASAdapter:
    """Protected remote-store adapter; all provider I/O and credentials are injected."""

    def __init__(self, namespace, *, put_if_absent, get_object):
        if not isinstance(namespace, str) or not namespace or namespace.startswith("/") or ".." in namespace.split("/") or not callable(put_if_absent) or not callable(get_object):
            raise ValueError("INVALID_REMOTE_CAS_CONFIGURATION")
        self.namespace = namespace.rstrip("/")
        self._put_if_absent = put_if_absent
        self._get_object = get_object

    def put(self, data):
        if type(data) is not bytes or not data:
            raise ValueError("INVALID_CHECKPOINT_BYTES")
        digest = hashlib.sha256(data).hexdigest()
        self._put_if_absent(self.namespace + "/" + digest, data)
        if self.get(digest) != data:
            raise ValueError("REMOTE_CAS_READBACK_MISMATCH")
        return digest

    def get(self, digest):
        if not _digest_ok(digest):
            raise ValueError("INVALID_CAS_DIGEST")
        data = self._get_object(self.namespace + "/" + digest)
        if type(data) is not bytes or hashlib.sha256(data).hexdigest() != digest:
            raise ValueError("REMOTE_CAS_CORRUPTION")
        return data


class ExecutionLease:
    """Durable expiring single-writer lease with stable locking and fencing epochs.

    The stable lock inode serializes transitions. The replaceable lease state
    carries a monotonic fencing token. Workers must call assert_current before
    every checkpoint/state mutation and after every long-running operation.
    """

    SCHEMA = "vincent-execution-lease-v1"

    def __init__(self, root, name, ttl_seconds=900, clock=None):
        self.root = _secure_dir(Path(root))
        if not name or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_." for c in name):
            raise ValueError("INVALID_LEASE_NAME")
        if type(ttl_seconds) is not int or not 10 <= ttl_seconds <= 86400:
            raise ValueError("INVALID_LEASE_TTL")
        self.name, self.ttl, self.clock = name, ttl_seconds, clock or time.time
        self.path = self.root / (name + ".lease")
        self.lock_path = self.root / (name + ".lock")
        self.fd = self.token = self.fencing_token = None

    @contextmanager
    def _locked(self):
        fd = os.open(self.lock_path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
        locked = False
        try:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid() or stat.S_IMODE(info.st_mode) & 0o077:
                raise ValueError("LEASE_LOCK_PERMISSIONS")
            fcntl.flock(fd, fcntl.LOCK_EX)
            locked = True
            yield
        finally:
            if locked:
                fcntl.flock(fd, fcntl.LOCK_UN)
            os.close(fd)

    def _read(self):
        raw = _read_owned_regular(self.path, missing_ok=True)
        if raw is None:
            return None
        try:
            row = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            raise ValueError("LEASE_STATE_INVALID") from None
        if not isinstance(row, dict) or row.get("schema") != self.SCHEMA:
            raise ValueError("LEASE_STATE_INVALID")
        # Older lease records are treated as active until their original TTL expires.
        row.setdefault("status", "active")
        row.setdefault("fencing_token", 0)
        if row["status"] not in ("active", "released") or not isinstance(row.get("owner"), str) or not row["owner"] or not _digest_ok(row.get("token_sha256")) or type(row.get("issued_at")) is not int or type(row.get("expires_at")) is not int or row["expires_at"] <= row["issued_at"] or type(row["fencing_token"]) is not int or row["fencing_token"] < 0:
            raise ValueError("LEASE_STATE_INVALID")
        return row

    def acquire(self, owner):
        if not isinstance(owner, str) or not owner or self.fd is not None:
            raise ValueError("INVALID_LEASE_OWNER")
        with self._locked():
            now = int(self.clock())
            previous = self._read()
            if previous is not None and previous["status"] == "active" and now < previous["expires_at"]:
                raise RuntimeError("EXECUTION_LEASE_HELD")
            generation = 1 if previous is None else previous["fencing_token"] + 1
            token = secrets.token_hex(24)
            row = {
                "schema": self.SCHEMA, "status": "active", "owner": owner,
                "token_sha256": hashlib.sha256(token.encode("utf-8")).hexdigest(),
                "issued_at": now, "expires_at": now + self.ttl,
                "fencing_token": generation, "pid": os.getpid(),
            }
            _atomic(self.path, json.dumps(row, sort_keys=True, separators=(",", ":")).encode("utf-8"))
            self.fd, self.token, self.fencing_token = True, token, generation
            return {"lease_id": self.name, "token": token, "fencing_token": generation, "issued_at": now, "expires_at": row["expires_at"]}

    def _assert_local_token(self, token):
        # compare_digest raises TypeError for mixed input types; reject malformed
        # caller values consistently before touching shared lease state.
        if (
            self.fd is None
            or type(token) is not str
            or len(token) != 48
            or any(ch not in _HEX for ch in token)
            or not secrets.compare_digest(token, self.token or "")
        ):
            raise ValueError("LEASE_TOKEN_MISMATCH")

    def assert_current(self, token, fencing_token=None):
        self._assert_local_token(token)
        with self._locked():
            row = self._read()
            expected = hashlib.sha256(self.token.encode("utf-8")).hexdigest()
            if row is None or row["status"] != "active" or not secrets.compare_digest(row["token_sha256"], expected) or row["fencing_token"] != self.fencing_token or (fencing_token is not None and fencing_token != self.fencing_token):
                raise RuntimeError("LEASE_CUSTODY_MISMATCH")
            now = int(self.clock())
            if now >= row["expires_at"]:
                raise RuntimeError("LEASE_EXPIRED")
            return {"lease_id": self.name, "owner": row["owner"], "fencing_token": row["fencing_token"], "expires_at": row["expires_at"]}

    def renew(self, token):
        self._assert_local_token(token)
        current = self.assert_current(token)
        with self._locked():
            row = self._read()
            if row is None or row["status"] != "active" or row["fencing_token"] != current["fencing_token"] or row["token_sha256"] != hashlib.sha256(self.token.encode("utf-8")).hexdigest():
                raise RuntimeError("LEASE_CUSTODY_MISMATCH")
            now = int(self.clock())
            if now >= row["expires_at"]:
                raise RuntimeError("LEASE_EXPIRED")
            row["issued_at"], row["expires_at"] = now, now + self.ttl
            _atomic(self.path, json.dumps(row, sort_keys=True, separators=(",", ":")).encode("utf-8"))
            return row["expires_at"]

    def release(self, token):
        self._assert_local_token(token)
        with self._locked():
            row = self._read()
            if row is None or row["status"] != "active" or row["fencing_token"] != self.fencing_token or row["token_sha256"] != hashlib.sha256(self.token.encode("utf-8")).hexdigest():
                raise RuntimeError("LEASE_CUSTODY_MISMATCH")
            row["status"], row["released_at"] = "released", int(self.clock())
            _atomic(self.path, json.dumps(row, sort_keys=True, separators=(",", ":")).encode("utf-8"))
            self.fd = self.token = self.fencing_token = None
