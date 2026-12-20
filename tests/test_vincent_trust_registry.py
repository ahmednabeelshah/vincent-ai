import hashlib
import tempfile
import unittest
from pathlib import Path

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from experiments.vincent_unified.trust_registry import (
    DOMAIN_EVIDENCE, DOMAIN_REGISTRY, make_persistent_verifier, canonical,
)


class PersistentTrustRegistry(unittest.TestCase):
    def test_dual_keys_registry_rotation_replay_and_revocation(self):
        root, owner, evaluator = (Ed25519PrivateKey.generate() for _ in range(3))
        owner_pub, eval_pub = owner.public_key().public_bytes_raw(), evaluator.public_key().public_bytes_raw()
        now = 1_800_000_000
        body = {"schema":"vincent-trust-registry-v1","version":1,
            "issued_at":now-10,"expires_at":now+3600,"keys":[
                {"key_id":"owner-key-0001","role":"owner","public_key":owner_pub.hex(),
                 "not_before":now-100,"expires_at":now+3000,"revoked_at":None},
                {"key_id":"eval-key-00001","role":"evaluator","public_key":eval_pub.hex(),
                 "not_before":now-100,"expires_at":now+3000,"revoked_at":None}]}
        envelope={"body":body,"signature":root.sign(DOMAIN_REGISTRY+canonical(body)).hex()}
        checked=[]
        def receipts(payload):
            checked.append(hashlib.sha256(payload).hexdigest())
            return True
        with tempfile.TemporaryDirectory() as tmp:
            root_dir=Path(tmp);root_dir.chmod(0o700);ledger=root_dir/"trust.sqlite3"
            v=make_persistent_verifier(root.public_key().public_bytes_raw(),
                lambda:envelope,ledger,receipts,clock=lambda:now)
            payload=canonical({"issued_at":now-1,"expires_at":now+100,"campaign":"a"*64})
            nonce="ab"*32;signed=DOMAIN_EVIDENCE+bytes.fromhex(nonce)+payload
            sig=(f"v3.owner-key-0001.{owner.sign(signed).hex()}."
                 f"eval-key-00001.{evaluator.sign(signed).hex()}.{nonce}")
            self.assertTrue(v(payload,sig))
            self.assertFalse(v(payload,sig))
            self.assertEqual(len(checked),2)
            self.assertEqual(ledger.stat().st_mode & 0o777,0o600)
            new_owner=Ed25519PrivateKey.generate()
            body2=dict(body,version=2,issued_at=now-5,expires_at=now+3600,keys=[
                dict(body["keys"][0],revoked_at=now-1),body["keys"][1],
                {"key_id":"owner-key-0002","role":"owner",
                 "public_key":new_owner.public_key().public_bytes_raw().hex(),
                 "not_before":now-5,"expires_at":now+3000,"revoked_at":None}])
            envelope2={"body":body2,"signature":root.sign(DOMAIN_REGISTRY+canonical(body2)).hex()}
            v2=make_persistent_verifier(root.public_key().public_bytes_raw(),
                lambda:envelope2,ledger,receipts,clock=lambda:now)
            nonce2="cd"*32;signed2=DOMAIN_EVIDENCE+bytes.fromhex(nonce2)+payload
            sig2=(f"v3.owner-key-0002.{new_owner.sign(signed2).hex()}."
                  f"eval-key-00001.{evaluator.sign(signed2).hex()}.{nonce2}")
            self.assertTrue(v2(payload,sig2))
            self.assertFalse(v(payload,sig))

    def test_invalid_role_and_bad_root_signature_fail_closed(self):
        root, owner = Ed25519PrivateKey.generate(), Ed25519PrivateKey.generate()
        now=150
        body={"schema":"vincent-trust-registry-v1","version":1,"issued_at":100,
            "expires_at":200,"keys":[
                {"key_id":"owner-key-0001","role":"owner",
                 "public_key":owner.public_key().public_bytes_raw().hex(),
                 "not_before":1,"expires_at":190,"revoked_at":None},
                {"key_id":"owner-key-0002","role":"owner",
                 "public_key":Ed25519PrivateKey.generate().public_key().public_bytes_raw().hex(),
                 "not_before":1,"expires_at":190,"revoked_at":None}]}
        envelope={"body":body,"signature":root.sign(DOMAIN_REGISTRY+canonical(body)).hex()}
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp).chmod(0o700)
            v=make_persistent_verifier(root.public_key().public_bytes_raw(),
                lambda:envelope,Path(tmp)/"x.db",lambda _:True,clock=lambda:now)
            self.assertFalse(v(canonical({"issued_at":110,"expires_at":160}),"invalid"))

            bad=dict(envelope,signature="0"*128)
            v2=make_persistent_verifier(root.public_key().public_bytes_raw(),
                lambda:bad,Path(tmp)/"y.db",lambda _:True,clock=lambda:now)
            self.assertFalse(v2(canonical({"issued_at":110,"expires_at":160}),"invalid"))


if __name__=="__main__":
    unittest.main()
