"""POSIX-backed content-addressed checkpoint store and durable execution leases.

The lock inode is stable for the lifetime of the lease namespace. Lease state is
atomically replaced only while holding that stable lock. The lock itself is held
only for state transitions; the durable expiry timestamp owns the execution slot.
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


def _secure_dir(path):
    p = Path(path)
    if not p.is_absolute() or p != p.resolve() or p.is_symlink():
        raise ValueError("CUSTODY_ROOT_NOT_CANONICAL")
    p.mkdir(parents=True, exist_ok=True, mode=0o700)
    s = p.stat()
    if (
        not stat.S_ISDIR(s.st_mode)
        or s.st_uid != os.geteuid()
        or stat.S_IMODE(s.st_mode) & 0o077
    ):
        raise ValueError("CUSTODY_ROOT_PERMISSIONS")
    return p


def _atomic(path, data):
    """Durably publish a replacement file within an already protected directory."""
    tmp = path.with_name(path.name + ".tmp-" + secrets.token_hex(8))
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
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
        if (
            not stat.S_ISREG(info.st_mode)
            or info.st_uid != os.geteuid()
            or stat.S_IMODE(info.st_mode) & 0o077
        ):
            raise ValueError("CUSTODY_FILE_PERMISSIONS")
        with os.fdopen(fd, "rb") as stream:
            fd = -1
            return stream.read()
    finally:
        if fd >= 0:
            os.close(fd)


class CheckpointCAS:
    """SHA-256 content-addressed objects; published objects have no mutation API."""

    def __init__(self, root):
        self.root = _secure_dir(Path(root))
        self.objects = _secure_dir(self.root / "objects")

    def put(self, data):
        if type(data) is not bytes or not data:
            raise ValueError("INVALID_CHECKPOINT_BYTES")
        key = hashlib.sha256(data).hexdigest()
        folder = _secure_dir(self.objects / key[:2])
        path = folder / key[2:]
        if path.exists():
            if path.is_symlink() or hashlib.sha256(self.get(key)).hexdigest() != key:
                raise ValueError("CAS_CORRUPTION")
            return key
        _atomic(path, data)
        if hashlib.sha256(self.get(key)).hexdigest() != key:
            raise ValueError("CAS_READBACK_MISMATCH")
        return key

    def get(self, key):
        if (
            type(key) is not str
            or len(key) != 64
            or any(c not in "0123456789abcdef" for c in key)
        ):
            raise ValueError("INVALID_CAS_DIGEST")
        path = self.objects / key[:2] / key[2:]
        if path.is_symlink() or not path.is_file():
            raise FileNotFoundError("CAS_OBJECT_MISSING")
        data = _read_owned_regular(path)
        if hashlib.sha256(data).hexdigest() != key:
            raise ValueError("CAS_CORRUPTION")
        return data


class ExecutionLease:
    """Durable, expiring single-writer lease with crash recovery and fencing.

    A stable lock inode serializes state transitions. The lease state file may
    be atomically replaced without invalidating mutual exclusion because no
    process uses that replaceable inode as its lock. A crashed holder releases
    the short transaction lock automatically; its durable lease remains active
    until expiry, after which another owner may claim it. Old tokens are fenced.
    """

    SCHEMA = "vincent-execution-lease-v1"

    def __init__(self, root, name, ttl_seconds=900, clock=None):
        self.root = _secure_dir(Path(root))
        if not name or any(
            c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_."
            for c in name
        ):
            raise ValueError("INVALID_LEASE_NAME")
        if type(ttl_seconds) is not int or not 10 <= ttl_seconds <= 86400:
            raise ValueError("INVALID_LEASE_TTL")
        self.name = name
        self.ttl = ttl_seconds
        self.clock = clock or time.time
        self.path = self.root / (name + ".lease")
        self.lock_path = self.root / (name + ".lock")
        # Local ownership sentinel retained for API compatibility.
        self.fd = None
        self.token = None

    @contextmanager
    def _locked(self):
        """Serialize a short state transition using a never-replaced lock inode."""
        fd = os.open(
            self.lock_path,
            os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW,
            0o600,
        )
        locked = False
        try:
            info = os.fstat(fd)
            if (
                not stat.S_ISREG(info.st_mode)
                or info.st_uid != os.geteuid()
                or stat.S_IMODE(info.st_mode) & 0o077
            ):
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
        if (
            not isinstance(row, dict)
            or row.get("schema") != self.SCHEMA
            or row.get("status") not in ("active", "released")
            or not isinstance(row.get("owner"), str)
            or not row["owner"]
            or not isinstance(row.get("token_sha256"), str)
            or len(row["token_sha256"]) != 64
            or any(c not in "0123456789abcdef" for c in row["token_sha256"])
            or type(row.get("issued_at")) is not int
            or type(row.get("expires_at")) is not int
            or row["expires_at"] <= row["issued_at"]
        ):
            raise ValueError("LEASE_STATE_INVALID")
        return row

    def acquire(self, owner):
        if not isinstance(owner, str) or not owner or self.fd is not None:
            raise ValueError("INVALID_LEASE_OWNER")
        with self._locked():
            now = int(self.clock())
            previous = self._read()
            if (
                previous is not None
                and previous["status"] == "active"
                and now < previous["expires_at"]
            ):
                raise RuntimeError("EXECUTION_LEASE_HELD")
            token = secrets.token_hex(24)
            row = {
                "schema": self.SCHEMA,
                "status": "active",
                "owner": owner,
                "token_sha256": hashlib.sha256(token.encode("utf-8")).hexdigest(),
                "issued_at": now,
                "expires_at": now + self.ttl,
                "pid": os.getpid(),
            }
            _atomic(
                self.path,
                json.dumps(row, sort_keys=True, separators=(",", ":")).encode("utf-8"),
            )
            self.fd = True
            self.token = token
            return {
                "lease_id": self.name,
                "token": token,
                "issued_at": now,
                "expires_at": row["expires_at"],
            }

    def _assert_local_token(self, token):
        if self.fd is None or not secrets.compare_digest(token or "", self.token or ""):
            raise ValueError("LEASE_TOKEN_MISMATCH")

    def renew(self, token):
        self._assert_local_token(token)
        with self._locked():
            row = self._read()
            expected = hashlib.sha256(self.token.encode("utf-8")).hexdigest()
            if (
                row is None
                or row["status"] != "active"
                or not secrets.compare_digest(row["token_sha256"], expected)
            ):
                raise RuntimeError("LEASE_CUSTODY_MISMATCH")
            now = int(self.clock())
            if now >= row["expires_at"]:
                raise RuntimeError("LEASE_EXPIRED")
            row["issued_at"] = now
            row["expires_at"] = now + self.ttl
            _atomic(
                self.path,
                json.dumps(row, sort_keys=True, separators=(",", ":")).encode("utf-8"),
            )
            return row["expires_at"]

    def release(self, token):
        self._assert_local_token(token)
        with self._locked():
            row = self._read()
            expected = hashlib.sha256(self.token.encode("utf-8")).hexdigest()
            if (
                row is None
                or row["status"] != "active"
                or not secrets.compare_digest(row["token_sha256"], expected)
            ):
                raise RuntimeError("LEASE_CUSTODY_MISMATCH")
            row["status"] = "released"
            row["released_at"] = int(self.clock())
            _atomic(
                self.path,
                json.dumps(row, sort_keys=True, separators=(",", ":")).encode("utf-8"),
            )
            self.fd = self.token = None
