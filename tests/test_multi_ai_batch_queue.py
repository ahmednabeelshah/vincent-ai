import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from vincent.frontier_autonomy import batch_queue as Q
from vincent.frontier_autonomy.batch_kernels import execute,KERNELS
from vincent.frontier_autonomy.batch_store import LocalStore,digest

def plan(author="chatgpt",start=0,count=10,kernel="affine_fold",width=4):
    return {"author":author,"kernel":kernel,"width":width,"seed_start":start,"seed_count":count}

class BatchQueueTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.store=LocalStore(self.temp.name)
        self.assertTrue(self.store.cas("ledger.json",None,Q.new_ledger()))
        self.assertTrue(self.store.cas("inbox.json",None,{"schema":1,"plans":[plan(),plan("claude",5,10)]}))
    def run_cycle(self,now=1800000000,limit=6,**kwargs):
        return Q.cycle(self.store,run_id="run"+str(now),commit="abc",now=now,limit=limit,seconds=2,**kwargs)
    def test_cross_author_overlap_cadence_and_restart(self):
        r=self.run_cycle()
        self.assertEqual((r["executed"],r["newly_admitted"],r["duplicate_attempts"],r["queued"]),(6,15,5,9))
        self.assertEqual(r["verdicts"],{"PASS_SCREEN":6})
        self.assertEqual(self.run_cycle(now=1800000001)["status"],"CADENCE_HOLD")
        self.store=LocalStore(self.temp.name)
        r=self.run_cycle(now=1800000900,limit=10)
        self.assertEqual((r["executed"],r["queued"],r["completed"]),(9,0,15))
        self.assertEqual(r["duplicate_attempts"],0)
        ids=[]
        for p in Path(self.temp.name).glob("receipts/*.json"):
            rec=json.loads(p.read_text())
            self.assertEqual(rec["sha256"],digest([rec["lease"],rec["results"]]))
            ids.extend(x["trial_id"] for x in rec["results"])
        self.assertEqual(len(ids),len(set(ids)))
    def test_receipt_reconciliation_no_repeat(self):
        orig=self.store.cas
        def crash_after_receipt(name,expected,value):
            if name=="ledger.json" and value["lease"] is None: return False
            return orig(name,expected,value)
        with patch.object(self.store,"cas",side_effect=crash_after_receipt):
            self.assertEqual(self.run_cycle()["status"],"FINALIZE_HOLD")
        with patch.object(Q,"execute",side_effect=AssertionError("no repeat")):
            r=self.run_cycle(now=1800000002)
        self.assertEqual((r["status"],r["completed"]),("RECONCILED",6))
    def test_expired_no_receipt_charges_budget_then_requeues(self):
        orig=self.store.cas
        with patch.object(self.store,"cas",side_effect=lambda name,expected,value: False if name.startswith("receipts/") else orig(name,expected,value)):
            r=self.run_cycle()
        self.assertEqual(r["status"],"RECEIPT_CAS_HOLD")
        self.assertEqual(self.run_cycle(now=1800000001)["status"],"LEASE_ACTIVE")
        r=self.run_cycle(now=1800000200)
        self.assertEqual((r["status"],r["reserved_seconds_today"],r["reserved_trials_today"],r["completed"]),("INTERRUPTED_REQUEUED",2,6,0))
        r=self.run_cycle(now=1800000900)
        self.assertEqual(r["reserved_trials_today"],12)
        self.assertEqual(r["completed"],6)
    def test_daily_quota_bound_clock_and_cas(self):
        s,v=self.store.read("ledger.json")
        s.update(day="2027-01-15",reserved_seconds=Q.MAX_DAILY_SECONDS)
        # 1800000000 UTC is 2027-01-15.
        self.assertTrue(self.store.cas("ledger.json",v,s))
        self.assertFalse(self.store.cas("ledger.json",v,s))
        self.assertEqual(self.run_cycle()["status"],"DAILY_TIME_HOLD")
        with self.assertRaises(ValueError): Q.cycle(self.store,run_id="r",commit="x",limit=Q.MAX_CYCLE+1)
    def test_storage_quota_and_midnight_reset(self):
        state,sha=self.store.read("ledger.json")
        state.update(reserved_receipt_bytes=Q.MAX_LIFETIME_RECEIPT_BYTES)
        self.store.cas("ledger.json",sha,state)
        self.assertEqual(self.run_cycle()["status"],"STORAGE_QUOTA_HOLD")
        state,sha=self.store.read("ledger.json")
        state.update(reserved_receipt_bytes=0,day="2027-01-14",reserved_seconds=Q.MAX_DAILY_SECONDS)
        self.store.cas("ledger.json",sha,state)
        r=self.run_cycle()
        self.assertEqual(r["reserved_seconds_today"],2)
        self.assertEqual(r["reserved_receipt_bytes"],1000000)

    def test_bad_input_has_no_lease_and_no_execution(self):
        for malicious in (dict(plan(),command="echo bad"),dict(plan(),width=True),dict(plan(),kernel="python"),dict(plan(),seed_count=999999)):
            _,v=self.store.read("inbox.json")
            self.store.cas("inbox.json",v,{"schema":1,"plans":[malicious]})
            with self.assertRaises(ValueError): self.run_cycle()
            self.assertIsNone(self.store.read("ledger.json")[0]["lease"])
    def test_all_real_kernels_and_control_metrics(self):
        for k,ws in KERNELS.items():
            for w in ws:
                for seed in range(3):
                    r=execute(k,w,seed)
                    if k=="continual_replay":
                        self.assertIn(r["verdict"],("PASS_SCREEN","REJECT_SCREEN"))
                        self.assertEqual(r["metrics"]["matched_updates"],32)
                    else: self.assertEqual(r["verdict"],"PASS_SCREEN")
                    self.assertFalse(r["actual_model"])
                    self.assertFalse(r["promotion_allowed"])
                    self.assertGreater(r["wall_ns"],0)
                    self.assertTrue(r["metrics"])
    def test_deadline_preserves_pending(self):
        ticks=iter([0.,0.,5.])
        r=self.run_cycle(clock=lambda:next(ticks))
        self.assertEqual((r["executed"],r["queued"]),(1,14))
    def test_gate_closed_by_default(self):
        with patch.dict("os.environ",{},clear=True),patch.object(Q,"GitStore",side_effect=AssertionError("no calls")):
            self.assertEqual(Q.main(["cycle"]),0)
    def test_invalid_receipt_guard(self):
        orig=self.store.cas
        with patch.object(self.store,"cas",side_effect=lambda n,e,v: False if n=="ledger.json" and v["lease"] is None else orig(n,e,v)):
            self.run_cycle()
        lease=self.store.read("ledger.json")[0]["lease"]
        name=Q._receipt_name(lease)
        rec,sha=self.store.read(name)
        rec["results"][0]["seed"]=9999
        rec["sha256"]=digest([rec["lease"],rec["results"]])
        self.store.cas(name,sha,rec)
        with self.assertRaises(ValueError): self.run_cycle(now=1800000001)

if __name__=="__main__": unittest.main()
