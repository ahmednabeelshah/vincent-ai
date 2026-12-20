"""Offline signature and signed capacity contracts; never a provider grant."""
import hashlib
import unittest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from experiments.vincent_unified.uc_signed_admission import (
    ProviderAdmission, SignedDeltaRootRegistry, canonical_claim, TABLE, VOLUME, ATTESTATIONS)
from test_uc_candidate_storage import SparkFixture

class SignedAdmissionContract(unittest.TestCase):
    def setUp(self):
        self.key=Ed25519PrivateKey.generate()
        self.pub=self.key.public_key().public_bytes(serialization.Encoding.Raw,serialization.PublicFormat.Raw)
        self.expected=dict(purpose="fixture",campaign="a"*64,parent="b"*64,commit="c"*40,
                           review_digest="d"*64,job_id=7,run_id="42",fence=7,capacity_bytes=4096)
        self.claim=dict(self.expected,schema="vincent-provider-custody-v1",table=TABLE,
                        volume=str(VOLUME),issued_at=90,expires_at=120,**{k:True for k in ATTESTATIONS})
        self.now=100
        self.envelope=self.sign(self.claim)
    def sign(self,claim,key=None):
        return {"claim":dict(claim),"signature":(key or self.key).sign(canonical_claim(claim))}
    def admission(self, **kwargs):
        return ProviderAdmission(**dict(dict(fetch_signed=lambda:self.envelope,public_key=self.pub,
            trusted_fingerprint=hashlib.sha256(self.pub).hexdigest(),expected=self.expected,
            clock=lambda:self.now),**kwargs))
    def test_valid_then_expired(self):
        a=self.admission()
        self.assertTrue(a.check())
        self.now=120
        self.assertFalse(a.check())
    def test_missing_capacity_or_scope_or_mismatched_identity(self):
        for change in ({"free_capacity_verified":False},{"capacity_reserved":False},
                       {"private_acl_verified":False},{"exclusive_writer":False},
                       {"volume":"/Volumes/other"},{"run_id":"43"},{"fence":8},
                       {"capacity_bytes":8192},{"issued_at":101},{"job_id":True}):
            with self.subTest(change=change):
                self.envelope=self.sign(dict(self.claim,**change))
                self.assertFalse(self.admission().check())
    def test_tamper_wrong_signer_or_wrong_pin(self):
        self.envelope["claim"]["capacity_bytes"]=9000
        self.assertFalse(self.admission().check())
        self.envelope=self.sign(self.claim,Ed25519PrivateKey.generate())
        self.assertFalse(self.admission().check())
        with self.assertRaises(ValueError):
            self.admission(trusted_fingerprint="0"*64)
    def test_registry_ceiling_and_stale_fence_and_live_revocation(self):
        spark=SparkFixture(self.expected["campaign"])
        spark.row.update(owner_run="42",remaining_bytes=4096)
        registry=SignedDeltaRootRegistry(spark,admission=self.admission(),campaign="a"*64,
                                         run_id="42",fence=7,capacity_bytes=4096)
        self.assertIsNone(registry.get_root())
        spark.row["remaining_bytes"]=4097
        with self.assertRaisesRegex(ValueError,"SIGNED_CAPACITY"):
            registry.get_root()
        spark.row["remaining_bytes"]=4096
        spark.row["fence"]=8
        with self.assertRaisesRegex(ValueError,"STALE_PROVIDER_FENCE"):
            registry.get_root()
        spark.row["fence"]=7
        self.envelope=self.sign(dict(self.claim,exclusive_writer=False))
        with self.assertRaisesRegex(ValueError,"EXTERNAL_PRIVATE"):
            registry.get_root()
