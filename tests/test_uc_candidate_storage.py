import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from experiments.vincent_unified import uc_candidate_storage as u

class Row(dict):
    def asDict(self): return dict(self)
class Result:
    def __init__(self,rows): self.rows=rows
    def collect(self): return [Row(r) for r in self.rows]
class SparkFixture:
    def __init__(self,campaign):
        self.row=dict(campaign=campaign,root_sha=None,fence=7,owner_run="run1",
                      revision=0,remaining_bytes=1000000,active=True,pending_ticket=None)
        self.isolation="Serializable"
        self.race=False
    def sql(self,sql,args=None):
        if sql.startswith("SHOW"): return Result([{"value":self.isolation}])
        if sql.startswith("DESCRIBE DETAIL"): return Result([{"format":"delta","properties":{"delta.isolationLevel":self.isolation}}])
        if sql.startswith("SELECT"): return Result([dict(self.row)])
        assert "revision = :revision" in sql and "fence = :fence" in sql and "expires_at > current_timestamp()" in sql
        if self.race:
            self.row["fence"]+=1
            self.race=False
        if not all((self.row["revision"]==args["revision"],self.row["fence"]==args["fence"],
                    self.row["owner_run"]==args["owner"],self.row["root_sha"]==args["old"],self.row["active"], self.row["pending_ticket"]==args["pending"])):
            return Result([{"num_affected_rows":0}])
        if "size" in args: self.row["remaining_bytes"]-=args["size"]
        if "token" in args: self.row["pending_ticket"]=args["token"]
        if "new" in args: self.row["root_sha"]=args["new"]; self.row["pending_ticket"]=None
        self.row["revision"]+=1
        return Result([{"num_affected_rows":1}])

class TestUCContract(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.patch=patch.object(u,"VOLUME",Path(self.tmp.name))
        self.patch.start()
        self.addCleanup(self.patch.stop)
        self.parent="a"*64
        self.plan={"parent":self.parent}
        self.campaign=u.sha(u.canonical(self.plan))
        self.spark=SparkFixture(self.campaign)
        self.approved=True
        self.reg=u.DeltaRootRegistry(self.spark,campaign=self.campaign,run_id="run1",fence=7,
                                     verify_admission=lambda:self.approved)
        self.reg.begin_ticket(None)
        self.cas=u.ManagedVolumeCAS(self.reg,self.campaign)
        self.bundle=u.CampaignBundle(self.cas,self.reg,parent=self.parent,plan=self.campaign)
    def files(self,ticks=1):
        snap=b"fake checkpoint bytes"
        n="b"*32+".snapshot"
        return {"config.json":u.canonical({"plan":self.plan}),
            "journal.json":u.canonical({"plan":self.campaign,"ticks":ticks,"status":"RUNNING","completed":[],
            "current":{"step":1,"checkpoint":{"file":n,"sha256":u.sha(snap),"bytes":len(snap),"cursor":1,"steps":1}}}),
            "research-memory.json":u.canonical({"schema":"native-research-memory-v1","records":{}}),n:snap}
    def test_cas_readback_dedup_capacity(self):
        key=self.cas.put(b"fixture")
        remaining=self.spark.row["remaining_bytes"]
        self.assertEqual(self.cas.put(b"fixture"),key)
        self.assertEqual(self.spark.row["remaining_bytes"],remaining)
        self.assertEqual(self.cas.get(key),b"fixture")
    def test_orphan_partial_not_a_valid_object(self):
        key=u.sha(b"fixture")
        folder=self.cas.base/key/("c"*32)
        folder.mkdir(parents=True)
        (folder/"object.bin").write_bytes(b"partial")
        with self.assertRaisesRegex(ValueError,"MISSING_OR_CORRUPT"): self.cas.get(key)
        self.assertEqual(self.cas.put(b"fixture"),key)
        self.assertEqual((folder/"object.bin").read_bytes(),b"partial")
    def test_missing_external_admission(self):
        self.approved=False
        with self.assertRaisesRegex(ValueError,"EXTERNAL_PRIVATE"): self.cas.put(b"fixture")
    def test_default_isolation_rejected(self):
        self.spark.isolation="WriteSerializable"
        with self.assertRaisesRegex(ValueError,"SERIALIZABLE"): self.reg.get_root()
    def test_non_delta_or_missing_properties_rejected(self):
        original=self.spark.sql
        for detail,reason in [
            ({"format":"parquet","properties":{"delta.isolationLevel":"Serializable"}},"REQUIRES_DELTA"),
            ({"format":"delta","properties":None},"REQUIRES_SERIALIZABLE"),
            ({"format":"delta","properties":{}},"REQUIRES_SERIALIZABLE"),
        ]:
            with self.subTest(detail=detail), patch.object(self.spark,"sql",side_effect=lambda sql,args=None: Result([detail]) if sql.startswith("DESCRIBE DETAIL") else original(sql,args)):
                with self.assertRaisesRegex(ValueError,reason):
                    self.reg.get_root()
    def test_fence_race(self):
        self.spark.race=True
        self.assertFalse(self.reg.compare_and_swap(None,"f"*64))
        self.assertIsNone(self.spark.row["root_sha"])
    def test_capacity_hold(self):
        self.spark.row["remaining_bytes"]=2
        with self.assertRaisesRegex(ValueError,"CAPACITY_EXHAUSTED"): self.cas.put(b"fixture")
    def test_bundle_restore_and_progress(self):
        first=self.bundle.publish(self.files(),None)
        self.reg.begin_ticket(first)
        second=self.bundle.publish(self.files(2),first)
        doc,files=self.bundle.restore(second)
        self.assertEqual(doc["previous"],first)
        self.assertEqual(files,self.files(2))
        with self.assertRaisesRegex(ValueError,"STALE_ROOT"): self.bundle.publish(self.files(3),first)
        self.reg.begin_ticket(second)
        with self.assertRaisesRegex(ValueError,"NON_ADVANCING"): self.bundle.publish(self.files(2),second)
    def test_bad_snapshot_refused_before_write(self):
        files=self.files()
        files["b"*32+".snapshot"]=b"corruption"
        with self.assertRaisesRegex(ValueError,"SNAPSHOT_MISMATCH"): self.bundle.publish(files,None)
        self.assertEqual(self.spark.row["remaining_bytes"],1000000)
    def test_root_recovery_to_private_scratch(self):
        root=self.bundle.publish(self.files(),None)
        c=Path(self.tmp.name)/"scratch-c"
        m=Path(self.tmp.name)/"scratch-m"
        c.mkdir(mode=0o700);m.mkdir(mode=0o700)
        self.assertTrue(self.bundle.restore_scratch(root,c,m))
        self.assertEqual((c/("b"*32+".snapshot")).read_bytes(),b"fake checkpoint bytes")
        self.assertEqual((m/"research-memory.json").read_bytes(),self.files()["research-memory.json"])
        with self.assertRaisesRegex(ValueError,"PRIVATE_EMPTY_SCRATCH"): self.bundle.restore_scratch(root,c,m)

    def test_unresolved_ticket_blocks_other_process(self):
        reg2=u.DeltaRootRegistry(self.spark,campaign=self.campaign,run_id="run1",fence=7,
                                  verify_admission=lambda:True)
        with self.assertRaisesRegex(ValueError,"UNRESOLVED_TICKET"): reg2.begin_ticket(None)
    def test_ticket_cleared_only_on_root_commit(self):
        root=self.bundle.publish(self.files(),None)
        self.assertIsNone(self.spark.row["pending_ticket"])
        self.reg.begin_ticket(root)
        self.assertIsNotNone(self.spark.row["pending_ticket"])


from experiments.vincent_unified.native_cpu_dispatch import NativeCPUDispatch, CPUAdmissionError

class TestNativeCPUDispatch(unittest.TestCase):
    def setUp(self):
        self.commit="a"*40
        self.digest="b"*64
        self.calls=[]
        self.reply=dict(status="READY",commit=self.commit,digest=self.digest,
                        accelerator="CPU",paid_compute=False,job_timeout_seconds=0,
                        task_timeout_seconds=0,existing_job_id=None,compute_submitted=False)
    def transport(self, **kw):
        self.calls.append(kw)
        if kw["parameters"]["action"]=="prepare":
            return dict(self.reply)
        return dict(self.reply,status="SUBMITTED",registered=True,settings_verified=True,
                    job_id=1,run_id=2,task_run_id=3)
    def client(self, transport=None, **overrides):
        return NativeCPUDispatch(transport or self.transport, **dict(dict(
            commit=self.commit,path="notebooks/research/cpu_diagnostic.py",
            ci_run=12,digest=self.digest),**overrides))
    def test_native_route_is_fixed_and_exact(self):
        c=self.client()
        c.prepare()
        self.assertEqual(c.submit(owner_authorized=True,custody_admitted=True)["run_id"],2)
        self.assertEqual([x["workload_id"] for x in self.calls],["research-cpu-v1"]*2)
        self.assertEqual([x["request_id"] for x in self.calls],[self.digest[:32]]*2)
        self.assertEqual([x["parameters"]["action"] for x in self.calls],["prepare","submit"])
        with self.assertRaises(CPUAdmissionError):
            c.submit(owner_authorized=True,custody_admitted=True)
        self.assertEqual(len(self.calls),2)
    def test_gpu_paid_unknown_and_mismatch_fail_before_submit(self):
        baseline=dict(self.reply)
        for change in (dict(accelerator="GPU_1xA10"),dict(accelerator="GPU"),
                       dict(accelerator=None),dict(accelerator="cpu"),dict(paid_compute=True),
                       dict(paid_compute=None),dict(commit="c"*40),dict(digest="c"*64),
                       dict(existing_job_id=10),dict(compute_submitted=True),
                       dict(job_timeout_seconds=120),dict(status="HOLD_READINESS")):
            with self.subTest(change=change):
                self.reply=dict(baseline,**change)
                c=self.client()
                with self.assertRaises(CPUAdmissionError): c.prepare()
                with self.assertRaises(CPUAdmissionError):
                    c.submit(owner_authorized=True,custody_admitted=True)
        self.assertTrue(all(x["parameters"]["action"]=="prepare" for x in self.calls))
    def test_requires_cpu_source_and_owner_custody(self):
        with self.assertRaises(CPUAdmissionError): self.client(path="notebooks/research/gpu_probe.py")
        c=self.client()
        c.prepare()
        for owner,custody in [(False,True),(True,False),(None,True)]:
            with self.assertRaises(CPUAdmissionError):
                c.submit(owner_authorized=owner,custody_admitted=custody)
        self.assertEqual(len(self.calls),1)
    def test_lost_response_never_retries(self):
        def lost(**kw):
            if kw["parameters"]["action"]=="prepare": return self.transport(**kw)
            self.calls.append(kw)
            raise TimeoutError("unknown provider outcome")
        c=self.client(lost)
        c.prepare()
        with self.assertRaises(TimeoutError): c.submit(owner_authorized=True,custody_admitted=True)
        with self.assertRaises(CPUAdmissionError): c.prepare()
        with self.assertRaises(CPUAdmissionError): c.submit(owner_authorized=True,custody_admitted=True)
        self.assertEqual(len(self.calls),2)
    def test_post_submit_mismatch_requires_reconcile_not_retry(self):
        def bad(**kw):
            r=self.transport(**kw)
            if kw["parameters"]["action"]=="submit": r["registered"]=False
            return r
        c=self.client(bad)
        c.prepare()
        with self.assertRaises(CPUAdmissionError): c.submit(owner_authorized=True,custody_admitted=True)
        with self.assertRaises(CPUAdmissionError): c.submit(owner_authorized=True,custody_admitted=True)
        self.assertEqual(len(self.calls),2)
