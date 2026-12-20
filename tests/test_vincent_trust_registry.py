import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from experiments.vincent_unified.trust_registry import (
    DOMAIN_EVIDENCE, DOMAIN_REGISTRY, make_persistent_verifier, canonical,
    make_custody_bound_receipt_verifier,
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



    def test_replay_ledger_hardlink_fails_closed(self):
        root, owner, evaluator = (Ed25519PrivateKey.generate() for _ in range(3))
        owner_pub = owner.public_key().public_bytes_raw()
        eval_pub = evaluator.public_key().public_bytes_raw()
        now = 1_800_000_000
        body = {
            "schema": "vincent-trust-registry-v1",
            "version": 1,
            "issued_at": now - 10,
            "expires_at": now + 3600,
            "keys": [
                {
                    "key_id": "owner-key-0001",
                    "role": "owner",
                    "public_key": owner_pub.hex(),
                    "not_before": now - 100,
                    "expires_at": now + 3000,
                    "revoked_at": None,
                },
                {
                    "key_id": "eval-key-00001",
                    "role": "evaluator",
                    "public_key": eval_pub.hex(),
                    "not_before": now - 100,
                    "expires_at": now + 3000,
                    "revoked_at": None,
                },
            ],
        }
        envelope = {
            "body": body,
            "signature": root.sign(DOMAIN_REGISTRY + canonical(body)).hex(),
        }
        with tempfile.TemporaryDirectory() as tmp:
            private_dir = Path(tmp)
            private_dir.chmod(0o700)
            ledger = private_dir / "trust.sqlite3"
            verifier = make_persistent_verifier(
                root.public_key().public_bytes_raw(),
                lambda: envelope,
                ledger,
                lambda _: True,
                clock=lambda: now,
            )
            payload = canonical({
                "issued_at": now - 1,
                "expires_at": now + 100,
                "campaign": "d" * 64,
            })
            nonce1 = "11" * 32
            signed1 = DOMAIN_EVIDENCE + bytes.fromhex(nonce1) + payload
            signature1 = (
                f"v3.owner-key-0001.{owner.sign(signed1).hex()}."
                f"eval-key-00001.{evaluator.sign(signed1).hex()}.{nonce1}"
            )
            self.assertTrue(verifier(payload, signature1))

            os.link(ledger, private_dir / "trust-ledger-alias.sqlite3")
            nonce2 = "22" * 32
            signed2 = DOMAIN_EVIDENCE + bytes.fromhex(nonce2) + payload
            signature2 = (
                f"v3.owner-key-0001.{owner.sign(signed2).hex()}."
                f"eval-key-00001.{evaluator.sign(signed2).hex()}.{nonce2}"
            )
            self.assertFalse(verifier(payload, signature2))

    def _custody_fixture(self, root_dir):
        cas = root_dir / "cas"
        cas.mkdir(mode=0o700)
        objects = cas / "objects"
        objects.mkdir(mode=0o700)
        payload_bytes = b"private-checkpoint-fixture"
        artifact = hashlib.sha256(payload_bytes).hexdigest()
        bucket = objects / artifact[:2]
        bucket.mkdir(mode=0o700)
        obj = bucket / artifact[2:]
        obj.write_bytes(payload_bytes)
        obj.chmod(0o600)
        ledger_dir = root_dir / "ledger"
        ledger_dir.mkdir(mode=0o700)
        ledger = ledger_dir / "campaign.jsonl"
        row = {
            "run_id": "run-001",
            "lease_id": "native-training",
            "fencing_token": 7,
            "checkpoint_sha256": artifact,
            "terminal": True,
            "owner_authorized": True,
        }
        ledger.write_text(json.dumps(row) + "\n", encoding="utf-8")
        ledger.chmod(0o600)
        evidence = canonical({
            "run_id": "run-001",
            "execution_lease_id": "native-training",
            "fencing_token": 7,
            "checkpoint_cas_sha256": artifact,
        })
        return cas, obj, ledger, evidence

    def test_custody_bound_receipt_requires_private_hash_verified_artifact(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            root.chmod(0o700)
            cas, obj, ledger, evidence = self._custody_fixture(root)
            verifier = make_custody_bound_receipt_verifier(cas, ledger)
            self.assertTrue(verifier(evidence))
            obj.write_bytes(b"tampered-checkpoint")
            self.assertFalse(verifier(evidence))

    def test_custody_bound_receipt_rejects_hardlinks_and_permissive_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            root.chmod(0o700)
            cas, obj, ledger, evidence = self._custody_fixture(root)
            verifier = make_custody_bound_receipt_verifier(cas, ledger)
            os.link(obj, cas / "second-name")
            self.assertFalse(verifier(evidence))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            root.chmod(0o700)
            cas, obj, ledger, evidence = self._custody_fixture(root)
            obj.chmod(0o644)
            verifier = make_custody_bound_receipt_verifier(cas, ledger)
            self.assertFalse(verifier(evidence))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            root.chmod(0o700)
            cas, obj, ledger, evidence = self._custody_fixture(root)
            ledger.chmod(0o644)
            verifier = make_custody_bound_receipt_verifier(cas, ledger)
            self.assertFalse(verifier(evidence))

    def test_custody_bound_receipt_rejects_stale_fence_and_duplicate_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            root.chmod(0o700)
            cas, obj, ledger, evidence = self._custody_fixture(root)
            row = json.loads(ledger.read_text(encoding="utf-8"))
            row["fencing_token"] = 6
            ledger.write_text(json.dumps(row) + "\n", encoding="utf-8")
            ledger.chmod(0o600)
            verifier = make_custody_bound_receipt_verifier(cas, ledger)
            self.assertFalse(verifier(evidence))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            root.chmod(0o700)
            cas, obj, ledger, evidence = self._custody_fixture(root)
            row = ledger.read_text(encoding="utf-8")
            ledger.write_text(row + row, encoding="utf-8")
            ledger.chmod(0o600)
            verifier = make_custody_bound_receipt_verifier(cas, ledger)
            self.assertFalse(verifier(evidence))


if __name__=="__main__":
    unittest.main()
