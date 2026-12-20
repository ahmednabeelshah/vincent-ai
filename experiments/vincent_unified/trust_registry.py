"""Persistent external Ed25519 trust with rotation, revocation and replay protection.

No private keys are generated, stored, provisioned, or exposed here. The pinned
root public key and registry loader are supplied by a protected external runtime.
The registry is root-signed; owner and evaluator keys are independently scoped.
Nonce acceptance is committed to a private SQLite ledger with FULL durability.
"""
from __future__ import annotations
import hashlib
import json
import os
import re
import sqlite3
import stat
import time
from pathlib import Path

REGISTRY_SCHEMA = "vincent-trust-registry-v1"
DOMAIN_REGISTRY = b"vincent-trust-registry-v1\0"
DOMAIN_EVIDENCE = b"vincent-growth-evidence-v3\0"
KEY_ID = re.compile(r"[A-Za-z0-9_-]{8,64}\Z")
FIELDS = {"schema", "version", "issued_at", "expires_at", "keys"}
KEY_FIELDS = {"key_id", "role", "public_key", "not_before", "expires_at", "revoked_at"}


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _int(value, low, high):
    return type(value) is int and low <= value <= high


def _secure_root(path: Path):
    if not path.is_absolute() or path != path.resolve() or path.is_symlink() or not path.is_dir():
        raise ValueError("UNTRUSTED_REPLAY_DIRECTORY")
    row = path.stat()
    if row.st_uid != os.geteuid() or stat.S_IMODE(row.st_mode) & 0o077:
        raise ValueError("UNTRUSTED_REPLAY_DIRECTORY_PERMISSIONS")


def _open_ledger(path: Path):
    _secure_root(path.parent)
    if path.is_symlink():
        raise ValueError("REPLAY_LEDGER_SYMLINK")
    if not path.exists():
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW, 0o600)
        os.close(fd)
    row = path.stat()
    if (
        not stat.S_ISREG(row.st_mode)
        or row.st_uid != os.geteuid()
        or stat.S_IMODE(row.st_mode) & 0o077
        or row.st_nlink != 1
    ):
        raise ValueError("REPLAY_LEDGER_PERMISSIONS_OR_LINKS")
    conn = sqlite3.connect(path, timeout=10, isolation_level=None)
    conn.execute("PRAGMA synchronous=FULL")
    conn.execute("PRAGMA journal_mode=DELETE")
    conn.execute("CREATE TABLE IF NOT EXISTS trust_state (slot INTEGER PRIMARY KEY CHECK(slot=1), version INTEGER NOT NULL, registry_sha TEXT NOT NULL)")
    conn.execute("INSERT OR IGNORE INTO trust_state(slot,version,registry_sha) VALUES(1,0,'')")
    conn.execute("CREATE TABLE IF NOT EXISTS replay (nonce_sha TEXT PRIMARY KEY, used_at INTEGER NOT NULL, registry_version INTEGER NOT NULL)")
    os.chmod(path, 0o600)
    return conn


def _load_registry(root_public_key: bytes, loader, now: int):
    from cryptography.exceptions import InvalidSignature
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
    if not callable(loader):
        raise ValueError("TRUST_REGISTRY_UNAVAILABLE")
    value = loader()
    if type(value) is not dict or set(value) != {"body", "signature"}:
        raise ValueError("INVALID_TRUST_REGISTRY_ENVELOPE")
    body, signature = value["body"], value["signature"]
    if type(body) is not dict or set(body) != FIELDS or body["schema"] != REGISTRY_SCHEMA:
        raise ValueError("INVALID_TRUST_REGISTRY_SCHEMA")
    if (not _int(body["version"], 1, 2**53) or
            not _int(body["issued_at"], 1, now) or
            not _int(body["expires_at"], now + 1, now + 90*86400) or
            body["expires_at"] - body["issued_at"] > 90*86400):
        raise ValueError("STALE_TRUST_REGISTRY")
    if type(root_public_key) is not bytes or len(root_public_key) != 32:
        raise ValueError("INVALID_EXTERNAL_ROOT_KEY")
    if type(signature) is not str or not re.fullmatch(r"[0-9a-f]{128}", signature):
        raise ValueError("INVALID_TRUST_REGISTRY_SIGNATURE")
    try:
        Ed25519PublicKey.from_public_bytes(root_public_key).verify(
            bytes.fromhex(signature), DOMAIN_REGISTRY + canonical(body))
    except (ValueError, InvalidSignature):
        raise ValueError("TRUST_REGISTRY_SIGNATURE_FAILED") from None
    rows = body["keys"]
    if type(rows) is not list or not 2 <= len(rows) <= 32:
        raise ValueError("INVALID_TRUST_KEY_INVENTORY")
    keys, identities, roles = {}, set(), set()
    for row in rows:
        if type(row) is not dict or set(row) != KEY_FIELDS:
            raise ValueError("INVALID_TRUST_KEY_SCHEMA")
        kid, role, public = row["key_id"], row["role"], row["public_key"]
        if (type(kid) is not str or not KEY_ID.fullmatch(kid) or kid in keys or
                role not in ("owner", "evaluator") or type(public) is not str or
                not re.fullmatch(r"[0-9a-f]{64}", public) or
                not _int(row["not_before"], 1, 2**53) or
                not _int(row["expires_at"], row["not_before"]+1, 2**53) or
                (row["revoked_at"] is not None and not _int(row["revoked_at"], 1, 2**53))):
            raise ValueError("INVALID_TRUST_KEY_RECORD")
        raw = bytes.fromhex(public)
        if raw in identities:
            raise ValueError("DUPLICATE_TRUST_KEY_MATERIAL")
        identities.add(raw)
        keys[kid] = row
        roles.add(role)
    if roles != {"owner", "evaluator"}:
        raise ValueError("INCOMPLETE_TRUST_KEY_ROLES")
    return body, keys, hashlib.sha256(canonical(body)).hexdigest()


def make_persistent_verifier(root_public_key: bytes, registry_loader, replay_ledger,
                             verify_receipts, *, clock=None):
    """Build a verifier around externally supplied public trust roots.

    registry_loader returns a root-signed registry. verify_receipts must
    independently validate run identities, authorization, dataset custody,
    free CPU receipts, admission and the authoritative campaign record.
    """
    from cryptography.exceptions import InvalidSignature
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
    if type(root_public_key) is not bytes or len(root_public_key) != 32 or not callable(verify_receipts):
        raise ValueError("EXTERNAL_ROOT_AND_RECEIPT_VERIFIER_REQUIRED")
    path = Path(replay_ledger)
    if not path.is_absolute() or path != path.resolve():
        raise ValueError("ABSOLUTE_REPLAY_LEDGER_REQUIRED")
    clock = time.time if clock is None else clock
    if not callable(clock):
        raise ValueError("INVALID_TRUST_CLOCK")

    def verify(payload: bytes, signature: str) -> bool:
        if type(payload) is not bytes or len(payload) > 512_000 or type(signature) is not str:
            return False
        try:
            now = int(clock())
            if not _int(now, 1, 2**53):
                return False
            doc = json.loads(payload)
            if canonical(doc) != payload or type(doc) is not dict:
                return False
            issued, expires = doc.get("issued_at"), doc.get("expires_at")
            if (not _int(issued, 1, now) or not _int(expires, now+1, now+86400) or
                    expires-issued > 86400):
                return False
            body, keys, registry_sha = _load_registry(root_public_key, registry_loader, now)
            match = re.fullmatch(
                r"v3\.([A-Za-z0-9_-]{8,64})\.([0-9a-f]{128})\.([A-Za-z0-9_-]{8,64})\.([0-9a-f]{128})\.([0-9a-f]{64})",
                signature)
            if not match:
                return False
            owner_id, owner_sig, eval_id, eval_sig, nonce_hex = match.groups()
            if owner_id == eval_id:
                return False
            signed = DOMAIN_EVIDENCE + bytes.fromhex(nonce_hex) + payload
            roles_seen = set()
            for kid, sig_hex, role in ((owner_id, owner_sig, "owner"), (eval_id, eval_sig, "evaluator")):
                row = keys.get(kid)
                if row is None or row["role"] != role:
                    return False
                if (row["not_before"] > issued or row["expires_at"] <= now or
                        (row["revoked_at"] is not None and row["revoked_at"] <= now)):
                    return False
                Ed25519PublicKey.from_public_bytes(bytes.fromhex(row["public_key"])).verify(
                    bytes.fromhex(sig_hex), signed)
                roles_seen.add(role)
            if roles_seen != {"owner", "evaluator"} or verify_receipts(payload) is not True:
                return False
            conn = _open_ledger(path)
            try:
                conn.execute("BEGIN IMMEDIATE")
                old_version, old_sha = conn.execute(
                    "SELECT version,registry_sha FROM trust_state WHERE slot=1").fetchone()
                if body["version"] < old_version or (
                        body["version"] == old_version and old_sha not in ("", registry_sha)):
                    conn.execute("ROLLBACK")
                    return False
                nonce_sha = hashlib.sha256(bytes.fromhex(nonce_hex)).hexdigest()
                if conn.execute("SELECT 1 FROM replay WHERE nonce_sha=?", (nonce_sha,)).fetchone():
                    conn.execute("ROLLBACK")
                    return False
                conn.execute("UPDATE trust_state SET version=?,registry_sha=? WHERE slot=1",
                             (body["version"], registry_sha))
                conn.execute("INSERT INTO replay(nonce_sha,used_at,registry_version) VALUES(?,?,?)",
                             (nonce_sha, now, body["version"]))
                conn.execute("COMMIT")
                return True
            finally:
                conn.close()
        except (ValueError, TypeError, KeyError, OSError, sqlite3.Error, InvalidSignature, json.JSONDecodeError):
            return False
        except Exception:
            return False
    return verify


def make_custody_bound_receipt_verifier(cas_store, campaign_ledger):
    """Bind evidence to a private CAS object and a terminal authorized ledger row.

    This verifier rejects shared, symlinked, hard-linked or non-owner-controlled
    local paths. External trust-root/signature verification is handled separately
    by make_persistent_verifier.
    """
    import hashlib
    import json
    import os
    import stat
    from pathlib import Path

    root, ledger = Path(cas_store), Path(campaign_ledger)

    def private_directory(path):
        try:
            if not path.is_absolute() or path != path.resolve() or path.is_symlink():
                return False
            row = path.stat()
            return (
                stat.S_ISDIR(row.st_mode)
                and row.st_uid == os.geteuid()
                and (stat.S_IMODE(row.st_mode) & 0o077) == 0
            )
        except OSError:
            return False

    def private_read(path, *, max_bytes):
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
        try:
            row = os.fstat(fd)
            if (
                not stat.S_ISREG(row.st_mode)
                or row.st_uid != os.geteuid()
                or (stat.S_IMODE(row.st_mode) & 0o077) != 0
                or row.st_nlink != 1
                or row.st_size > max_bytes
            ):
                raise ValueError("UNTRUSTED_CUSTODY_FILE")
            with os.fdopen(fd, "rb") as stream:
                fd = -1
                return stream.read(max_bytes + 1)
        finally:
            if fd >= 0:
                os.close(fd)

    def private_sha256(path, *, max_bytes):
        digest = hashlib.sha256()
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
        try:
            row = os.fstat(fd)
            if (
                not stat.S_ISREG(row.st_mode)
                or row.st_uid != os.geteuid()
                or (stat.S_IMODE(row.st_mode) & 0o077) != 0
                or row.st_nlink != 1
                or row.st_size > max_bytes
            ):
                raise ValueError("UNTRUSTED_CUSTODY_FILE")
            total = 0
            with os.fdopen(fd, "rb") as stream:
                fd = -1
                while True:
                    block = stream.read(1024 * 1024)
                    if not block:
                        break
                    total += len(block)
                    if total > max_bytes:
                        raise ValueError("CUSTODY_OBJECT_TOO_LARGE")
                    digest.update(block)
            return digest.hexdigest()
        finally:
            if fd >= 0:
                os.close(fd)

    def verify(payload: bytes) -> bool:
        try:
            if type(payload) is not bytes or len(payload) > 512_000:
                return False
            doc = json.loads(payload)
            if type(doc) is not dict or canonical(doc) != payload:
                return False
            artifact = doc.get("checkpoint_cas_sha256")
            lease_id = doc.get("execution_lease_id")
            run_id = doc.get("run_id")
            fencing_token = doc.get("fencing_token")
            if (
                type(artifact) is not str
                or re.fullmatch(r"[0-9a-f]{64}", artifact) is None
                or not isinstance(lease_id, str) or not lease_id
                or len(lease_id) > 256
                or not isinstance(run_id, str) or not run_id
                or len(run_id) > 256
                or type(fencing_token) is not int
                or fencing_token < 1
            ):
                return False
            objects = root / "objects"
            bucket = objects / artifact[:2]
            if not all(private_directory(path) for path in (root, objects, bucket)):
                return False
            obj = bucket / artifact[2:]
            if private_sha256(obj, max_bytes=8 * 1024**3) != artifact:
                return False
            if not private_directory(ledger.parent):
                return False
            ledger_bytes = private_read(ledger, max_bytes=8 * 1024**2)
            if len(ledger_bytes) > 8 * 1024**2:
                return False
            try:
                lines = ledger_bytes.decode("utf-8").splitlines()
            except UnicodeDecodeError:
                return False
            matches = 0
            for line in lines:
                if not line:
                    continue
                row = json.loads(line)
                if (
                    type(row) is dict
                    and row.get("run_id") == run_id
                    and row.get("lease_id") == lease_id
                    and row.get("fencing_token") == fencing_token
                    and row.get("checkpoint_sha256") == artifact
                    and row.get("terminal") is True
                    and row.get("owner_authorized") is True
                ):
                    matches += 1
            return matches == 1
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            return False

    return verify
