"""Public fixture integration. Fake Spark/worker/scorecard, real custody contracts."""
import hashlib
import json
import os
import sys
import tempfile
import time
import types
import unittest
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Lock
from pathlib import Path
from unittest.mock import patch

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
from experiments.vincent_unified import uc_candidate_storage as uc
from experiments.vincent_unified import uc_signed_admission as signed
from experiments.vincent_unified.native_parallel_integration import (
    NativeCampaign, DeltaPromotionRegistry, _private_write,
)
from experiments.vincent_unified.remote_candidate_journal import canonical, sha
from test_uc_candidate_storage import SparkFixture, Result

PARENT = sha(b"parent")
TOKENIZER = sha(b"tokenizer")
AUTH = sha(b"fixture approval")
SNAP = b"synthetic adapter cursor"
NAME = "a"*32+".snapshot"


class SharedSpark:
    """Thread-safe SQL fixture routed by actual campaign parameter."""
    def __init__(self):
        self.rows = {}
        self.lock = Lock()

    def sql(self, query, args=None):
        if query.startswith("DESCRIBE"):
            return Result([{"format":"delta","properties":{"delta.isolationLevel":"Serializable"}}])
        with self.lock:
            return self.rows[args["campaign"]].sql(query,args)


class CandidateFixture(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        p=patch.object(uc,"VOLUME",Path(self.tmp.name))
        p.start(); self.addCleanup(p.stop)
        self.spark=SharedSpark()
        self.key=Ed25519PrivateKey.generate()
        self.pub=self.key.public_key().public_bytes(Encoding.Raw,PublicFormat.Raw)

    def campaign(self, seed, parent=PARENT):
        cfg=dict(plan=dict(parent=parent,tokenizer=TOKENIZER,seed=seed,steps=2,
                           arms=[dict(adapter_weights='static',lr=.001),dict(adapter_weights='contextual',lr=.001)],
                           adapter_parameter_budget=100,max_bytes=1000000),rows={},
                 tokenizer_sha256=TOKENIZER)
        plan=sha(canonical(cfg["plan"]))
        run=str(seed+10)
        expected=dict(purpose="native",campaign=plan,parent=parent,commit="c"*40,
                      review_digest="d"*64,job_id=7,run_id=run,fence=7,capacity_bytes=1000000)
        receipt=dict(expected,schema="vincent-provider-custody-v1",table=signed.TABLE,
                     volume=str(signed.VOLUME),issued_at=90,expires_at=120,
                     **{k:True for k in signed.ATTESTATIONS})
        state={"claim":receipt}
        def fetch():
            return {"claim":state["claim"],"signature":self.key.sign(signed.canonical_claim(state["claim"]))}
        admission=signed.ProviderAdmission(fetch_signed=fetch,public_key=self.pub,
             trusted_fingerprint=hashlib.sha256(self.pub).hexdigest(),expected=expected,clock=lambda:100)
        row=SparkFixture(plan)
        row.row.update(owner_run=run)
        self.spark.rows[plan]=row
        return NativeCampaign(self.spark,admission,config=cfg),state

    @staticmethod
    def worker(c,m,tickets,deadline):
        assert tickets==1
        cfg=json.loads((c/"config.json").read_bytes())
        path=c/"journal.json"
        old=json.loads(path.read_bytes()) if path.exists() else None
        step=1 if old is None else 2
        name=NAME if step==1 else "b"*32+".snapshot"
        data=SNAP+str(step).encode()
        _private_write(c/name,data)
        checkpoint=dict(file=name,sha256=sha(data),bytes=len(data),cursor=step,steps=step)
        arm=dict(arm=1,step=step,checkpoint=checkpoint)
        doc=dict(plan=sha(canonical(cfg["plan"])),ticks=step,
                 status="RUNNING" if step==1 else "COMPLETE",
                 current=arm if step==1 else None,completed=[] if step==1 else [arm])
        if path.exists(): path.unlink()
        _private_write(path,canonical(doc))
        return dict(actual_model=True,parent_inventory_unchanged=True,status=doc["status"])

    def test_two_signed_campaigns_run_and_recover_independently(self):
        a,_=self.campaign(1); b,_=self.campaign(2)
        barrier=Barrier(2)
        scratch=[]
        def work(c,m,tickets,deadline):
            scratch.append(str(c))
            barrier.wait(timeout=10)
            return self.worker(c,m,tickets,deadline)
        with patch("experiments.vincent_unified.native_autonomous_worker.run_worker",work):
            with ThreadPoolExecutor(2) as pool:
                results=list(pool.map(lambda x:x.run_one(deadline=time.monotonic()+20),(a,b)))
        self.assertNotEqual(results[0]["root"],results[1]["root"])
        self.assertEqual(len(set(scratch)),2)
        self.assertTrue(all(not Path(p).exists() for p in scratch))
        with patch("experiments.vincent_unified.native_autonomous_worker.run_worker",self.worker):
            done=a.run_one(deadline=time.monotonic()+20)
        self.assertEqual(done["status"],"COMPLETE")
        self.assertEqual(b.registry.get_root(),results[1]["root"])
        self.assertEqual(a.bundle.restore(done["root"])[0]["previous"],results[0]["root"])

    def test_revocation_and_unresolved_ticket_stop_before_worker(self):
        a,state=self.campaign(1)
        state["claim"]["expires_at"]=99
        with patch("experiments.vincent_unified.native_autonomous_worker.run_worker") as worker:
            with self.assertRaises(ValueError):
                a.run_one(deadline=time.monotonic()+20)
            worker.assert_not_called()
        b,_=self.campaign(2); b.registry.begin_ticket(None)
        with patch("experiments.vincent_unified.native_autonomous_worker.run_worker") as worker:
            with self.assertRaisesRegex(ValueError,"UNRESOLVED"):
                b.run_one(deadline=time.monotonic()+20)
            worker.assert_not_called()

    def test_review_committed_snapshot_binding(self):
        a,_=self.campaign(1)
        with patch("experiments.vincent_unified.native_autonomous_worker.run_worker",self.worker):
            a.run_one(deadline=time.monotonic()+20)
            done=a.run_one(deadline=time.monotonic()+20)
        score=dict(status="REVIEW_REQUIRED",reason="MATCHED_SIGNED_ADAPTER_EVIDENCE",
                   candidate_sha256=sha(SNAP+b"2"))
        class Reviewer:
            def __init__(self,c,plan,rows,factory,guard,**kw):
                assert json.loads((c/"journal.json").read_bytes())["status"]=="COMPLETE"
                self.factory=factory
            def review_adapter_candidate(self,comparisons,**kw):
                assert callable(kw["verify_receipt"]) and callable(kw["verify_admission"])
                return score
        mod=types.ModuleType("experiments.vincent_unified.autonomous_native")
        mod.NativeResearch=Reviewer
        with patch.dict(sys.modules,{mod.__name__:mod}):
            result=a.review({},verify_receipt=lambda *x:True,verify_admission=lambda *x:True)
            self.assertEqual(result["bundle_root"],done["root"])
            self.assertEqual(result["snapshot_sha256"],sha(SNAP+b"2"))
            score["candidate_sha256"]=sha(b"unrelated")
            with self.assertRaisesRegex(ValueError,"SNAPSHOT_DRIFT"):
                a.review({},verify_receipt=lambda *x:True,verify_admission=lambda *x:True)
            score["status"]="HOLD"
            with self.assertRaisesRegex(ValueError,"NOT_QUALIFIED"):
                a.review({},verify_receipt=lambda *x:True,verify_admission=lambda *x:True)


    def test_selected_overlay_restores_exact_arm_and_disposes_engine(self):
        a,_=self.campaign(1)
        with patch("experiments.vincent_unified.native_autonomous_worker.run_worker",self.worker):
            a.run_one(deadline=time.monotonic()+20)
            done=a.run_one(deadline=time.monotonic()+20)
        overlay=dict(schema="vincent-qualified-overlay-v1",parent=PARENT,campaign=a.plan,
                     bundle_root=done["root"],snapshot_sha256=sha(SNAP+b"2"),
                     tokenizer=TOKENIZER,evaluation_sha256=sha(b"review"))
        class Engine:
            steps=0
            closed=False
            def configure_adapter_weights(self,mode,**kw):
                assert mode=="contextual"
                return ["adapter"]
            def switch(self,mode,active):
                assert mode=="adaptive" and active==["adapter"]
            def close(self): self.closed=True
        engine=Engine()
        def restore(e,ref,parent,arm,path,expected,**kw):
            assert parent==PARENT and arm==sha(canonical([a.plan,1]))
            assert sha(path.read_bytes())==expected
            e.steps=2
            return 2
        mod=types.ModuleType("experiments.vincent_unified.scoped_snapshot")
        mod.baseline=lambda e,p: {"parent":p}
        mod.restore=restore
        with patch.dict(sys.modules,{mod.__name__:mod}):
            with self.assertRaisesRegex(ValueError,"ADMISSION"):
                with a.restored_overlay(overlay,verify_selected=lambda x:False,
                     engine_factory=lambda *x:engine,verify_parent_engine=lambda *x:True):
                    self.fail("unauthorized restore")
            with a.restored_overlay(overlay,verify_selected=lambda x:True,
                     engine_factory=lambda *x:engine,verify_parent_engine=lambda *x:True) as (e,cursor):
                self.assertIs(e,engine)
                self.assertEqual(cursor,2)
                self.assertFalse(e.closed)
            self.assertTrue(engine.closed)


class PromotionSpark:
    def __init__(self):
        self.row=dict(parent=PARENT,generation=0,root=PARENT,history_json="[]")
        self.lock=Lock()
        self.barrier=None
        self.lost=False
        self.isolation="Serializable"

    def sql(self,query,args=None):
        if query.startswith("DESCRIBE"):
            return Result([{"format":"delta","properties":{"delta.isolationLevel":self.isolation}}])
        if query.startswith("SELECT"):
            with self.lock: return Result([dict(self.row)])
        assert "AND generation=:old_generation AND root=:old_root AND history_json=:old_history" in query
        if self.barrier: self.barrier.wait(timeout=10)
        with self.lock:
            if (self.row["generation"],self.row["root"],self.row["history_json"]) != (
                    args["old_generation"],args["old_root"],args["old_history"]):
                return Result([{"num_affected_rows":0}])
            self.row.update(generation=args["generation"],root=args["root"],
                            history_json=args["new_history"])
            if self.lost: raise OSError("lost response")
            return Result([{"num_affected_rows":1}])


class PromotionFixture(unittest.TestCase):
    def setUp(self):
        self.spark=PromotionSpark()
        self.approved=True; self.verified=True; self.recoverable=True
        self.reg=DeltaPromotionRegistry(self.spark,parent=PARENT,
            verify_registry_admission=lambda parent: parent==PARENT,
            verify_owner_event=lambda event,auth:self.approved and auth==AUTH,
            verify_overlay=lambda overlay,head:self.verified,
            verify_recovery=lambda overlay:self.recoverable)

    def overlay(self, name):
        return dict(schema="vincent-qualified-overlay-v1",parent=PARENT,
                    campaign=sha(name),bundle_root=sha(name+b"root"),
                    snapshot_sha256=sha(name+b"snapshot"),tokenizer=TOKENIZER,
                    evaluation_sha256=sha(name+b"score"))

    def test_parallel_promotion_only_one_winner(self):
        self.spark.barrier=Barrier(2)
        def run(name):
            try: return self.reg.promote(self.overlay(name),(0,PARENT),authorization=AUTH)
            except ValueError as exc: return str(exc)
        with ThreadPoolExecutor(2) as pool:
            results=list(pool.map(run,(b"A",b"B")))
        self.assertEqual(sum(isinstance(r,dict) for r in results),1)
        self.assertIn("STALE_PROMOTION_HEAD",results)
        self.assertEqual(self.reg.head()[0],1)

    def test_owner_and_independent_evidence_required(self):
        self.verified=False
        with self.assertRaisesRegex(ValueError,"INDEPENDENT"):
            self.reg.promote(self.overlay(b"A"),(0,PARENT),authorization=AUTH)
        self.verified=True;self.approved=False
        with self.assertRaisesRegex(ValueError,"OWNER"):
            self.reg.promote(self.overlay(b"A"),(0,PARENT),authorization=AUTH)
        self.assertEqual(self.reg.head(),(0,PARENT))

    def test_rollback_and_generation_prevent_aba(self):
        a=self.reg.promote(self.overlay(b"A"),(0,PARENT),authorization=AUTH)
        b=self.reg.promote(self.overlay(b"B"),(1,a["root"]),authorization=AUTH)
        self.recoverable=False
        with self.assertRaisesRegex(ValueError,"NOT_RECOVERABLE"):
            self.reg.rollback((2,b["root"]),1,authorization=AUTH)
        self.recoverable=True
        r=self.reg.rollback((2,b["root"]),1,authorization=AUTH)
        self.assertEqual((r["generation"],r["root"]),(3,a["root"]))
        self.reg.rollback((3,a["root"]),0,authorization=AUTH)
        self.assertEqual(self.reg.head(),(4,PARENT))
        with self.assertRaisesRegex(ValueError,"STALE"):
            self.reg.promote(self.overlay(b"C"),(0,PARENT),authorization=AUTH)

    def test_lost_promotion_response_reconciles_from_committed_history(self):
        self.spark.lost=True
        with self.assertRaises(OSError):
            self.reg.promote(self.overlay(b"A"),(0,PARENT),authorization=AUTH)
        self.assertEqual(self.reg.head(),(1,sha(canonical(self.overlay(b"A")))))
        with self.assertRaisesRegex(ValueError,"STALE"):
            self.reg.promote(self.overlay(b"A"),(0,PARENT),authorization=AUTH)

    def test_nonserializable_and_corrupted_history_fail_closed(self):
        self.spark.isolation="WriteSerializable"
        with self.assertRaisesRegex(ValueError,"SERIALIZABLE"):
            self.reg.head()
        self.spark.isolation="Serializable"
        self.spark.row["generation"]=1
        with self.assertRaisesRegex(ValueError,"HISTORY"):
            self.reg.head()


if __name__=="__main__":
    unittest.main()
