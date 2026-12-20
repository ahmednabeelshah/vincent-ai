"""Disposable fixture signatures and synthetic Spark; never provider evidence."""
import copy
import hashlib
import unittest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives import serialization
from cryptography.exceptions import InvalidSignature
from experiments.isolated_custody.capacity_evidence import (
    verify_detailed_evidence, required_bytes, DOMAIN, COMPONENTS, ACL)
from experiments.isolated_custody.verify_live import canonical
from experiments.isolated_custody.protected_writer import EvidenceBoundRegistry
from experiments.vincent_unified.uc_signed_admission import canonical_claim, ATTESTATIONS
from experiments.vincent_unified.uc_candidate_storage import TABLE,VOLUME
from test_uc_candidate_storage import SparkFixture, Result

def sha(payload): return hashlib.sha256(payload).hexdigest()

class WriterFixture(SparkFixture):
    def __init__(self,campaign):
        super().__init__(campaign)
        self.principal="fixture-custody-writer"
        self.writes=0
    def sql(self,sql,args=None):
        if sql=="SELECT current_user() AS principal":
            return Result([{"principal":self.principal}])
        if sql.startswith("UPDATE"): self.writes+=1
        return super().sql(sql,args)

class EvidenceTest(unittest.TestCase):
    def setUp(self):
        self.keys={k:Ed25519PrivateKey.generate() for k in ("root","provider","evaluator","owner","receipt")}
        pubs={k:v.public_key().public_bytes(serialization.Encoding.Raw,serialization.PublicFormat.Raw).hex()
              for k,v in self.keys.items()}
        self.root=pubs.pop("root")
        cert=dict(schema="vincent-custody-authority-v1",namespace="native-v9b",
                  epoch=1,issued_at=50,expires_at=180,keys=pubs)
        payload=b"vincent-custody-authority-v1\0"+canonical(cert)
        self.authority=sha(payload)
        self.certificate=dict(cert,signature=self.keys["root"].sign(payload).hex())
        self.expected=dict(purpose="native",campaign="a"*64,parent="b"*64,commit="c"*40,
                            review_digest="d"*64,job_id=7,run_id="42",fence=7,capacity_bytes=1000)
        self.claim=dict(self.expected,schema="vincent-provider-custody-v1",table=TABLE,
                        volume=str(VOLUME),issued_at=90,expires_at=150,**{k:True for k in ATTESTATIONS})
        self.body=dict(schema="vincent-native-custody-evidence-v1",authority_id=self.authority,
                       claim_sha256=sha(canonical(self.claim)),volume=str(VOLUME),table=TABLE,
                       writer="fixture-custody-writer",runner="fixture-training-runner",
                       provider_resource_sha256="1"*64,capacity_report_sha256="2"*64,
                       acl_report_sha256="3"*64,denial_receipt_sha256="4"*64,
                       envelope_manifest_sha256="5"*64,observed_at=90,expires_at=140,
                       limit_bytes=2000,used_bytes=200,other_reserved_bytes=300,
                       safety_headroom_bytes=100,allocation_bytes=1000,
                       components={k:100 for k in COMPONENTS},acl={k:True for k in ACL},
                       source="provider_authoritative_reservation")
        self.now=100
        self.saved=None
        self.spark=WriterFixture(self.expected["campaign"])
        self.spark.row.update(owner_run="42",remaining_bytes=1000)

    def envelope(self, body=None):
        body=copy.deepcopy(self.body if body is None else body)
        payload=DOMAIN+canonical(body)
        return {"body":body,"signatures":{k:self.keys[k].sign(payload).hex()
                 for k in ("provider","evaluator")}},sha(payload)

    def detail(self, body=None, **kw):
        env,pin=self.envelope(body)
        args=dict(expected_writer=self.body["writer"],expected_runner=self.body["runner"],
                  actual_principal=self.spark.principal,expected_evidence_sha256=pin,now=self.now)
        return verify_detailed_evidence(env,self.certificate,self.root,self.claim,**dict(args,**kw))

    def test_capacity_envelope_and_valid(self):
        self.assertEqual(self.detail()["required_bytes"],800)
        self.assertEqual(self.detail()["free_after_other_reservations_and_headroom"],1400)

    def test_capacity_denials(self):
        for changes in ({"source":"statvfs"}, {"limit_bytes":1200}, {"allocation_bytes":799},
                        {"safety_headroom_bytes":0}, {"other_reserved_bytes":1001},
                        {"capacity_report_sha256":""}, {"expires_at":100},
                        {"components":dict(self.body["components"],optimizer=0)},
                        {"components":dict(self.body["components"],rng=True)}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.detail(dict(self.body,**changes))
        with self.assertRaises(ValueError):
            required_bytes({k:100 for k in COMPONENTS if k!="rollback"})

    def test_acl_and_principal_denials(self):
        for gate in ACL:
            with self.subTest(gate=gate), self.assertRaises(ValueError):
                self.detail(dict(self.body,acl=dict(self.body["acl"],**{gate:False})))
        with self.assertRaises(ValueError):
            self.detail(actual_principal=self.body["runner"])
        with self.assertRaises(ValueError):
            self.detail(expected_runner=self.body["writer"])

    def test_signature_and_pin_denials(self):
        envelope,pin=self.envelope()
        envelope["signatures"]["evaluator"]=self.keys["owner"].sign(DOMAIN+canonical(self.body)).hex()
        with self.assertRaises(InvalidSignature):
            verify_detailed_evidence(envelope,self.certificate,self.root,self.claim,
                expected_writer=self.body["writer"],expected_runner=self.body["runner"],
                actual_principal=self.spark.principal,expected_evidence_sha256=pin,now=self.now)
        with self.assertRaises(ValueError):
            self.detail(expected_evidence_sha256="f"*64)

    def fetch_claim(self):
        return {"claim":copy.deepcopy(self.claim),
                "signature":self.keys["provider"].sign(canonical_claim(self.claim))}

    def inspect(self, challenge):
        state=dict(authority_id=self.authority,capacity_bytes=1000,capacity_evidence=sha(canonical(self.claim)),
                   expires_at=150,run="42",fence=7,root=None,revision=0,used_bytes=0)
        receipt=dict(schema="vincent-fence-receipt-v1",request=copy.deepcopy(challenge),
                     state=state,observed_at=self.now)
        return {"receipt":receipt,"signature":self.keys["receipt"].sign(
                    b"vincent-fence-receipt-v1\0"+canonical(receipt)).hex()}

    def registry(self, inspect=None):
        envelope,pin=self.envelope()
        return EvidenceBoundRegistry(self.spark,certificate=self.certificate,root_pin=self.root,
                    expected=self.expected,expected_writer=self.body["writer"],expected_runner=self.body["runner"],
                    evidence_pin=pin,fetch_provider=self.fetch_claim,fetch_evidence=lambda:envelope,
                    fetch_inspect=inspect or self.inspect,clock=lambda:self.now)

    def test_writer_ticket_reserve_and_root_commit(self):
        registry=self.registry()
        registry.begin_ticket(None)
        registry.reserve(100)
        self.assertTrue(registry.compare_and_swap(None,"f"*64))
        self.assertEqual(self.spark.row["remaining_bytes"],900)
        self.assertEqual(self.spark.row["root_sha"],"f"*64)

    def test_wrong_principal_before_any_update(self):
        registry=self.registry()
        self.spark.principal=self.body["runner"]
        with self.assertRaisesRegex(ValueError,"PROTECTED_WRITER_REQUIRED"):
            registry.begin_ticket(None)
        self.assertEqual(self.spark.writes,0)

    def test_replayed_challenge_rejected_before_update(self):
        def replay(challenge):
            if self.saved is None: self.saved=self.inspect(challenge)
            return self.saved
        registry=self.registry(replay)
        with self.assertRaisesRegex(ValueError,"INVALID_CHALLENGE"):
            registry.begin_ticket(None)
        self.assertEqual(self.spark.writes,0)

    def test_signed_capacity_ceiling(self):
        registry=self.registry()
        self.spark.row["remaining_bytes"]=1001
        with self.assertRaisesRegex(ValueError,"REGISTRY_EXCEEDS_SIGNED_CAPACITY"):
            registry.begin_ticket(None)
        self.assertEqual(self.spark.writes,0)

    def test_delta_fence_race_no_root_update(self):
        registry=self.registry()
        registry.begin_ticket(None)
        self.spark.race=True
        self.assertFalse(registry.compare_and_swap(None,"f"*64))
        self.assertIsNone(self.spark.row["root_sha"])
