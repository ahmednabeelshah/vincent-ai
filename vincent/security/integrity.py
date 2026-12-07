"""Model integrity: signed SHA-256 manifests for weight directories and verify-before-load.

Manifest = canonical JSON {"version":1, "files": {relpath: {"sha256": hex, "size": n}}, "meta": {...}} signed with
Ed25519 (asymmetric: the signing key stays with the release pipeline; servers hold only the 32-byte public key) or, when
only a shared secret is available, HMAC-SHA256. Verification fails closed on: bad/missing signature, any hash/size
mismatch, a listed file missing, or an *extra* unlisted weight/code file (e.g. a dropped-in `*.py` for trust_remote_code
or a pickle). Security rests on SHA-256 second-preimage resistance (~2^256 work) and EUF-CMA of Ed25519/HMAC.
`safe_torch_load` verifies the file then loads with `weights_only=True` (no pickle code execution even if verified).
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
from pathlib import Path
from typing import Any, Dict, Optional, Union

MANIFEST = "vincent_manifest.json"
SIG = "vincent_manifest.sig"
CHUNK = 1 << 20


class IntegrityError(Exception):
    pass


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(CHUNK), b""):
            h.update(b)
    return h.hexdigest()


def _canon(obj: Dict[str, Any]) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()


def build_manifest(model_dir: Union[str, Path], meta: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    d = Path(model_dir)
    files = {}
    for p in sorted(d.rglob("*")):
        if p.is_file() and p.name not in (MANIFEST, SIG):
            files[p.relative_to(d).as_posix()] = {"sha256": sha256_file(p), "size": p.stat().st_size}
    return {"version": 1, "files": files, "meta": meta or {}}


# ----------------------------------------------------------------------------------------------- signing
def generate_ed25519_keypair() -> tuple:
    """-> (private_key_bytes(32), public_key_bytes(32))."""
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from cryptography.hazmat.primitives import serialization as s
    k = Ed25519PrivateKey.generate()
    return (k.private_bytes(s.Encoding.Raw, s.PrivateFormat.Raw, s.NoEncryption()),
            k.public_key().public_bytes(s.Encoding.Raw, s.PublicFormat.Raw))


def sign(data: bytes, *, ed25519_private: Optional[bytes] = None, hmac_key: Optional[bytes] = None) -> Dict[str, str]:
    if ed25519_private is not None:
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
        sig = Ed25519PrivateKey.from_private_bytes(ed25519_private).sign(data)
        return {"alg": "ed25519", "sig": base64.b64encode(sig).decode()}
    if hmac_key:
        return {"alg": "hmac-sha256", "sig": hmac.new(hmac_key, data, hashlib.sha256).hexdigest()}
    raise ValueError("need ed25519_private or hmac_key")


def check_signature(data: bytes, sig: Dict[str, str], *, ed25519_public: Optional[bytes] = None,
                    hmac_key: Optional[bytes] = None) -> None:
    alg = sig.get("alg")
    if alg == "ed25519" and ed25519_public is not None:
        from cryptography.exceptions import InvalidSignature
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
        try:
            Ed25519PublicKey.from_public_bytes(ed25519_public).verify(base64.b64decode(sig["sig"]), data)
            return
        except (InvalidSignature, ValueError) as e:
            raise IntegrityError("bad ed25519 signature") from e
    if alg == "hmac-sha256" and hmac_key:
        if hmac.compare_digest(hmac.new(hmac_key, data, hashlib.sha256).hexdigest(), str(sig.get("sig", ""))):
            return
        raise IntegrityError("bad hmac signature")
    raise IntegrityError(f"no trusted key for signature algorithm {alg!r}")   # never downgrade to 'unsigned'


def write_signed_manifest(model_dir: Union[str, Path], meta: Optional[Dict[str, Any]] = None, **keys) -> Dict[str, Any]:
    d = Path(model_dir)
    m = build_manifest(d, meta)
    data = _canon(m)
    (d / MANIFEST).write_bytes(data)
    (d / SIG).write_text(json.dumps(sign(data, **keys)))
    return m


def verify_model_dir(model_dir: Union[str, Path], allow_extra: bool = False, **keys) -> Dict[str, Any]:
    """Raise IntegrityError unless the directory matches its signed manifest exactly. Returns the manifest."""
    d = Path(model_dir)
    try:
        data, sig = (d / MANIFEST).read_bytes(), json.loads((d / SIG).read_text())
    except (OSError, ValueError) as e:
        raise IntegrityError(f"missing or unreadable manifest/signature: {e}") from e
    check_signature(data, sig, **keys)
    m = json.loads(data)
    listed = m["files"]
    for rel, info in listed.items():
        p = d / rel
        if not p.is_file():
            raise IntegrityError(f"missing file {rel}")
        if p.stat().st_size != info["size"] or not hmac.compare_digest(sha256_file(p), info["sha256"]):
            raise IntegrityError(f"hash mismatch for {rel}")
    if not allow_extra:
        extra = [p.relative_to(d).as_posix() for p in d.rglob("*") if p.is_file() and p.name not in (MANIFEST, SIG)
                 and p.relative_to(d).as_posix() not in listed]
        if extra:
            raise IntegrityError(f"unlisted files present: {extra[:5]}")
    return m


def safe_torch_load(path: Union[str, Path], expected_sha256: Optional[str] = None):
    """Hash-check (if given) then `torch.load(weights_only=True)`: tensors/containers only, no arbitrary unpickling."""
    import torch
    p = Path(path)
    if expected_sha256 is not None and not hmac.compare_digest(sha256_file(p), expected_sha256):
        raise IntegrityError(f"hash mismatch for {p.name}")
    return torch.load(p, map_location="cpu", weights_only=True)


def verified_factory(factory, path_key: str = "path", **keys):
    """Wrap a ModelRegistry backend factory so the weights directory is verified before the backend is built:
    `ModelRegistry(spec, factories={"transformers": verified_factory(reg.factories["transformers"], ed25519_public=pk)})`."""
    def build(**kw):
        verify_model_dir(kw[path_key], **keys)
        return factory(**kw)
    return build
