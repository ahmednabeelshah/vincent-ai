"""Receipt validation only. No SDK client, network, private payload or simulated authorization."""
from datetime import datetime, timezone, timedelta
import unittest
from . import checkpoint_cas_v2 as c
from . import checkpoint_cas_databricks as p
from . import checkpoint_custody as legacy

class Admission(unittest.TestCase):
    def setUp(self):
        self.now=datetime(2026,12,18,3,0,tzinfo=timezone.utc)
        self.receipt=dict(host=legacy.HOST,root=p.ROOT,private_acl_verified=True,
             atomic_create_if_absent_verified=True,single_writer_verified=True,
             zero_incremental_cost_verified=True,provider_hard_no_paid_verified=True,
             lease_id="synthetic-test-lease",issued_utc=self.now.isoformat(),
             expires_utc=(self.now+timedelta(minutes=20)).isoformat(),
             remaining_storage_bytes=12<<30,storage_reserve_bytes=2<<30,
             remaining_transfer_bytes=30<<30,remaining_object_count=10000,
             manifest_memory_bytes=4<<20,remaining_scratch_bytes=12<<30)
    def run_gate(self, receipt):
        return p.admitted_budget(receipt,c.digest(c.canonical(receipt)),now=self.now)
    def test_above_v1_cap_only_with_receipt(self):
        b=self.run_gate(self.receipt)
        self.assertEqual(b.storage,10<<30)
        self.assertGreater(b.storage,legacy.MAX_TOTAL)
    def test_missing_evidence_and_expiry(self):
        for k in ("atomic_create_if_absent_verified","provider_hard_no_paid_verified",
                  "private_acl_verified","single_writer_verified","zero_incremental_cost_verified"):
            with self.assertRaises(c.Capacity):
                self.run_gate(self.receipt|{k:False})
        with self.assertRaises(c.Capacity):
            self.run_gate(self.receipt|{"expires_utc":self.now.isoformat()})
        with self.assertRaises(c.Capacity):
            p.admitted_budget(self.receipt,"a"*64,now=self.now)
        with self.assertRaises(c.Capacity):
            self.run_gate(self.receipt|{"remaining_storage_bytes":1})
