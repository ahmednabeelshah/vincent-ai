import tempfile,unittest
from pathlib import Path
from experiments.vincent_unified.v31_custody import CheckpointCAS,ExecutionLease
class Custody(unittest.TestCase):
 def test_cas_readback(self):
  with tempfile.TemporaryDirectory() as d:
   c=CheckpointCAS(Path(d)/"cas"); b=b"checkpoint"; k=c.put(b); self.assertEqual(c.get(k),b); self.assertEqual(c.put(b),k)
 def test_lease_exclusion_and_release(self):
  with tempfile.TemporaryDirectory() as d:
   a=ExecutionLease(Path(d)/"leases","native",30); b=ExecutionLease(Path(d)/"leases","native",30); t=a.acquire("owner")["token"]
   with self.assertRaisesRegex(RuntimeError,"EXECUTION_LEASE_HELD"): b.acquire("other")
   a.renew(t); a.release(t); t=b.acquire("other")["token"]; b.release(t)
 def test_bad_token(self):
  with tempfile.TemporaryDirectory() as d:
   a=ExecutionLease(Path(d)/"leases","native"); t=a.acquire("owner")["token"]
   with self.assertRaisesRegex(ValueError,"LEASE_TOKEN_MISMATCH"): a.release("wrong")
   a.release(t)
if __name__=="__main__": unittest.main()

# Re-trigger V3.1 CPU contracts after pinned checkout action repair.
