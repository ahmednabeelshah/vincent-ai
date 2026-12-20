"""Concrete verifier adapter; trust roots are provisioned outside this repository.

Two independent Ed25519 signatures cover exactly the canonical evidence bytes.
The protected driver's receipt checker must verify actual runs, authority,
replay/custody/data admission and preregistration against authoritative records.
No embedded keys or production trust root; no key generation in this module.
"""
import re


def make_verifier(owner_public_key, evaluator_public_key, verify_receipts):
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
    if (type(owner_public_key) is not bytes or type(evaluator_public_key) is not bytes
            or len(owner_public_key)!=32 or len(evaluator_public_key)!=32
            or owner_public_key==evaluator_public_key or not callable(verify_receipts)):
        raise ValueError("independent externally provisioned trust roots required")
    owner=Ed25519PublicKey.from_public_bytes(owner_public_key)
    evaluator=Ed25519PublicKey.from_public_bytes(evaluator_public_key)

    def verify(payload,signature):
        if (type(payload) is not bytes or len(payload)>512_000 or
                type(signature) is not str or not re.fullmatch("[0-9a-f]{128}\\.[0-9a-f]{128}",signature)):
            return False
        try:
            a,b=signature.split(".")
            owner.verify(bytes.fromhex(a),payload)
            evaluator.verify(bytes.fromhex(b),payload)
            return verify_receipts(payload) is True
        except Exception:
            return False
    return verify
