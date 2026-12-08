"""Ed25519 signatures with one key pair PER PURPOSE (evidence, approval, lineage).

* Signing needs the private key (a 0600 file written by ``generate_keypair``); verification needs only the
  32-byte public key, so verifiers (registry, rollout controller, agent) never hold anything that can sign.
* Every signature string carries its purpose and key id: ``ed25519:<purpose>:<kid>:<hex signature>``, where
  ``kid = sha256("vincent.key/v1/<purpose>/" + public key)[:16]``. The signed bytes are domain separated by purpose
  (``"vincent.sig/v1/<purpose>\\0" + message``), so a signature made for one purpose never verifies for another even if
  an operator mistakenly reused one key pair, and ``verify`` additionally refuses a key whose kid is for a different
  purpose.
* Private key files are refused unless they are regular files with mode 0600 (no group/other bits).

Implemented with ``cryptography`` (OpenSSL); there is deliberately no pure-Python fallback: if ``cryptography`` is
missing, signing and verification raise ``SigningError`` (fail closed).
"""
from __future__ import annotations

import hashlib
import os
import stat
from dataclasses import dataclass
from pathlib import Path

PURPOSES = ("evidence", "approval", "lineage")
PREFIX = "ed25519"


class SigningError(PermissionError):
    pass


def _backend():
    try:
        from cryptography.exceptions import InvalidSignature
        from cryptography.hazmat.primitives import serialization
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey
    except ImportError as exc:  # pragma: no cover - environment without cryptography
        raise SigningError("Ed25519 unavailable: install 'cryptography' (no insecure fallback)") from exc
    return Ed25519PrivateKey, Ed25519PublicKey, serialization, InvalidSignature


def _purpose(purpose: str) -> str:
    if purpose not in PURPOSES:
        raise SigningError(f"unknown key purpose {purpose!r}")
    return purpose


def key_id(purpose: str, public: bytes) -> str:
    return hashlib.sha256(f"vincent.key/v1/{_purpose(purpose)}/".encode() + bytes(public)).hexdigest()[:16]


def _domain(purpose: str, message: bytes) -> bytes:
    return f"vincent.sig/v1/{_purpose(purpose)}\0".encode() + message


def _raw_public(public) -> bytes:
    if isinstance(public, PublicKey):
        return public.raw
    if isinstance(public, str):
        public = bytes.fromhex(public.strip())
    if not isinstance(public, (bytes, bytearray)) or len(public) != 32:
        raise SigningError("Ed25519 public key must be 32 bytes (or 64 hex characters)")
    return bytes(public)


@dataclass(frozen=True)
class PublicKey:
    purpose: str
    raw: bytes

    @property
    def kid(self) -> str:
        return key_id(self.purpose, self.raw)

    def hex(self) -> str:
        return self.raw.hex()


class SigningKey:
    """A private Ed25519 key bound to exactly one purpose."""

    def __init__(self, purpose: str, private_raw: bytes):
        Ed25519PrivateKey, _, serialization, _ = _backend()
        self.purpose = _purpose(purpose)
        if len(private_raw) != 32:
            raise SigningError("Ed25519 private key must be 32 bytes")
        self._key = Ed25519PrivateKey.from_private_bytes(bytes(private_raw))
        pub = self._key.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
        self.public = PublicKey(self.purpose, pub)

    @classmethod
    def generate(cls, purpose: str) -> "SigningKey":
        return cls(purpose, os.urandom(32))

    @property
    def kid(self) -> str:
        return self.public.kid

    def sign(self, message: bytes) -> str:
        sig = self._key.sign(_domain(self.purpose, message))
        return f"{PREFIX}:{self.purpose}:{self.kid}:{sig.hex()}"

    def __repr__(self) -> str:  # never print key material
        return f"SigningKey(purpose={self.purpose!r}, kid={self.kid!r})"


def verify(purpose: str, public, message: bytes, signature: str) -> bool:
    """True iff ``signature`` is a valid ``purpose`` signature of ``message`` by ``public``. Never raises on bad input."""
    _, Ed25519PublicKey, _, InvalidSignature = _backend()
    try:
        _purpose(purpose)
        if isinstance(public, PublicKey) and public.purpose != purpose:
            return False                                  # key confusion: a key minted for another purpose
        raw = _raw_public(public)
        prefix, sig_purpose, kid, sig_hex = str(signature).split(":")
        if prefix != PREFIX or sig_purpose != purpose or kid != key_id(purpose, raw):
            return False
        sig = bytes.fromhex(sig_hex)
        if len(sig) != 64:
            return False
        Ed25519PublicKey.from_public_bytes(raw).verify(sig, _domain(purpose, message))
        return True
    except (InvalidSignature, ValueError, TypeError, SigningError):
        return False


def signature_kid(signature: str) -> str | None:
    parts = str(signature).split(":")
    return parts[2] if len(parts) == 4 and parts[0] == PREFIX else None


# ----------------------------------------------------------------------------- key files
def generate_keypair(purpose: str, directory: str | Path) -> tuple[Path, Path]:
    """Write ``<purpose>.key`` (raw private key hex, mode 0600, created exclusively) and ``<purpose>.pub``."""
    key = SigningKey.generate(purpose)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    private, public = directory / f"{purpose}.key", directory / f"{purpose}.pub"
    fd = os.open(private, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o600)
    try:
        os.fchmod(fd, 0o600)
        Ed25519PrivateKey, _, serialization, _ = _backend()
        raw = key._key.private_bytes(serialization.Encoding.Raw, serialization.PrivateFormat.Raw,
                                     serialization.NoEncryption())
        os.write(fd, f"{purpose}:{raw.hex()}\n".encode())
    finally:
        os.close(fd)
    public.write_text(f"{purpose}:{key.public.hex()}\n", encoding="utf-8")
    return private, public


def load_signing_key(path: str | Path, purpose: str) -> SigningKey:
    """Load a private key file; refuses group/other-accessible files, symlinks and keys for another purpose."""
    path = Path(path)
    info = os.lstat(path)
    if not stat.S_ISREG(info.st_mode):
        raise SigningError(f"signing key {path.name} must be a regular file")
    if info.st_mode & 0o077:
        raise SigningError(f"signing key {path.name} must have mode 0600 (found {oct(info.st_mode & 0o777)})")
    file_purpose, _, raw = path.read_text(encoding="utf-8").strip().partition(":")
    if file_purpose != _purpose(purpose):
        raise SigningError(f"key file is for purpose {file_purpose!r}, not {purpose!r}")
    return SigningKey(purpose, bytes.fromhex(raw))


def load_public_key(value: str | Path | bytes, purpose: str) -> PublicKey:
    """Public key from raw bytes, 64 hex chars, ``purpose:hex`` text or a ``.pub`` file path."""
    if isinstance(value, (bytes, bytearray)):
        return PublicKey(_purpose(purpose), _raw_public(value))
    text = str(value).strip()
    if len(text) != 64 and ":" not in text and Path(text).is_file():
        text = Path(text).read_text(encoding="utf-8").strip()
    if ":" in text:
        file_purpose, _, text = text.partition(":")
        if file_purpose != _purpose(purpose):
            raise SigningError(f"public key is for purpose {file_purpose!r}, not {purpose!r}")
    return PublicKey(_purpose(purpose), _raw_public(text))
