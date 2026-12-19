import hashlib
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from scripts import vincent_native_bridge as m
from scripts.vincent_private_custody import DirectoryStore

class Broker:
    def __init__(self):self.submits=0;self.result={"state":"UNKNOWN"}
    def admission(self):return {**dict.fromkeys(("databricks_oauth_verified","standing_policy_valid","inventory_scope_attested","free_compute_verified","private_acl_verified","single_writer_verified","durable_checkpoint_verified"),True),"accelerator":"CPU","paid_compute":False,"active_run_count":0}
    def prepare(self,r):return {**r,"state":"READY","accelerator":"CPU","paid_compute":False,"approved_source":True,"ci_passed":True,"resume_verified":True,"source":"a"*40,"review_digest":"b"*64}
    def submit(self,p,idempotency_key):self.submits+=1;return {"state":"SUBMITTED","run_id":12}
    def lookup(self,k,i):return self.result

def public(w=3):
    return {"schema":3,"scope":"PUBLIC_SYNTHETIC_ONLY","total":6,"stats":{"curriculum":{"n":6,"mechanism_wins":w,"mechanism_dev_sum":.24,"mechanism_test_sum":.24}}}

class Custody(unittest.TestCase):
    def test_exact_private_copy_and_restore_fixture(self):
        with tempfile.TemporaryDirectory(dir="/tmp") as t:
            p=Path(t);s=DirectoryStore(p,grant={},fixture=True)
            src=p/"local";src.write_bytes(b"synthetic weights moments rng")
            h=hashlib.sha256(src.read_bytes()).hexdigest()
            cid=s.snapshot(src,plan="a"*64,parent="b"*64,step=8,expected=h)
            self.assertEqual(s.snapshot(src,plan="a"*64,parent="b"*64,step=8,expected=h),cid)
            dst=p/"restored";doc=s.restore(cid,dst,plan="a"*64,parent="b"*64)
            self.assertEqual(doc["step"],8);self.assertEqual(dst.read_bytes(),src.read_bytes())
            (p/(cid+".snapshot")).write_bytes(b"tampered")
            with self.assertRaises(ValueError):s.manifest(cid)
    def test_stale_writer(self):
        with tempfile.TemporaryDirectory(dir="/tmp") as t:
            a=DirectoryStore(t,grant={},fixture=True);b=DirectoryStore(t,grant={},fixture=True)
            x=a.load();y=b.load();a.save(x)
            with self.assertRaises(ValueError):b.save(y)
            self.assertEqual(b.load(),x)
    def test_proposal_gate_and_no_duplicates(self):
        with tempfile.TemporaryDirectory(dir="/tmp") as t,patch.dict(os.environ,{"GITHUB_ACTIONS":"false","VINCENT_CPU_PROFILE":"fixture"}):
            s=DirectoryStore(t,grant={},fixture=True);b=Broker()
            self.assertEqual(m.tick(s,b,public(1),100000)["state"],"NO_QUALIFIED_HYPOTHESIS")
            self.assertEqual(m.tick(s,b,public(),100001)["state"],"SUBMITTED")
            self.assertEqual(m.tick(s,b,public(),100002)["state"],"RUNNING")
            key=s.load()["active"]["request_id"]
            b.result=dict(state="SUCCESS",run_id=12,request_id=key,source="a"*40,review_digest="b"*64,
                         actual_model=True,full_parameters=617426443,optimizer_steps=20,
                         checkpoint_committed=False,parent_unchanged=True,promotion_eligible=True)
            self.assertEqual(m.tick(s,b,public(),100003)["state"],"REJECTED")
            self.assertEqual(m.tick(s,b,public(),100004)["state"],"NO_QUALIFIED_HYPOTHESIS")
            self.assertEqual(b.submits,1)
    def test_public_runtime_denial(self):
        with patch.dict(os.environ,{"GITHUB_ACTIONS":"true"}):
            with self.assertRaises(ValueError):m.private_runtime()
    def test_three_attempt_cap(self):
        with tempfile.TemporaryDirectory(dir="/tmp") as t,patch.dict(os.environ,{"GITHUB_ACTIONS":"false","VINCENT_CPU_PROFILE":"fixture"}):
            s=DirectoryStore(t,grant={},fixture=True);x=s.load();x["attempts"]=[99990,99991,99992];s.save(x)
            b=Broker();self.assertEqual(m.tick(s,b,public(),100000)["state"],"QUOTA_HOLD");self.assertEqual(b.submits,0)
if __name__=="__main__":unittest.main()
