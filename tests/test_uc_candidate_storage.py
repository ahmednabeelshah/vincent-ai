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
