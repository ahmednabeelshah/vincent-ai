"""Public native fixture. No actual parent, corpus, or acceptance data."""
import tempfile
from pathlib import Path
import unittest

from experiments.vincent_unified.engine import Unified
from experiments.vincent_unified.test_engine import graph
from experiments.vincent_unified.autonomous_native import NativeResearch, bind_plan


def cohort():
    out={}
    for part,n in (("train",20),("dev",30),("retention",40)):
        x=[1,n,n+1,n+2,n+3,2]
        out[part]=[dict(id=part,semantic=part,ids=x,labels=[-100,-100,-100,*x[3:]])]
    return out


class NativeSupervisor(unittest.TestCase):
    def setUp(self):
        d=tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root=Path(d.name)
        self.plan,self.rows=self.bind(cohort())

    def bind(self,data,**kwargs):
        opts=dict(parent="a"*64,source="b"*64,tokenizer="c"*64,seed=123,
                  arms=[dict(rank=2,lr=.001),dict(rank=4,lr=.001)],steps=2,
                  max_ticks=8,max_bytes=2**20,context=12,vocab=256,eos=2,generation_limit=4)
        opts.update(kwargs)
        return bind_plan(data,**opts)

    def supervisor(self,plan=None,rows=None):
        return NativeResearch(self.root,plan or self.plan,rows or self.rows,
                       lambda lr:Unified(graph(),self.root,lr=lr,chunk=4096),lambda:None)

    def test_actual_native_updates_and_resume(self):
        j=self.supervisor().tick()
        self.assertEqual(j["current"]["step"],1)
        self.assertTrue((self.root/j["current"]["checkpoint"]["file"]).is_file())
        j=self.supervisor().tick()
        self.assertEqual(j["current"]["step"],2)
        j=self.supervisor().run(4)
        self.assertEqual(j["status"],"COMPLETE")
        self.assertEqual(j["ticks"],6)
        self.assertEqual(len(j["completed"]),2)
        self.assertFalse(j["promotion_allowed"])
        for c in j["completed"]:
            self.assertEqual(c["step"],2)
            self.assertEqual(c["checkpoint"]["stored_tensors"],2)
            self.assertIn("retention_delta",c)
            self.assertIn("dev_after",c)
            self.assertIn("generated_exact",c["dev_after"])
        self.assertEqual(self.supervisor().tick(),j)
        print("NATIVE_RESEARCH_EVIDENCE",[(c["arm"],c["step"],c["dev_delta"],
                   c["retention_delta"],c["checkpoint"]["bytes"]) for c in j["completed"]])

    def test_disjoint_and_causal_admission(self):
        data=cohort()
        data["dev"][0]["semantic"]="train"
        with self.assertRaisesRegex(ValueError,"duplicate"):
            self.bind(data)
        data=cohort()
        data["train"][0]["labels"][-1]=9
        with self.assertRaisesRegex(ValueError,"causal"):self.bind(data)
        data=cohort();data["acceptance"]=data["dev"]
        with self.assertRaisesRegex(ValueError,"development splits"):self.bind(data)

    def test_corrupted_restore_and_plan_drift_stop(self):
        j=self.supervisor().tick()
        path=self.root/j["current"]["checkpoint"]["file"]
        with path.open("r+b") as f:
            f.seek(-1,2);v=f.read(1);f.seek(-1,2);f.write(bytes([v[0]^1]))
        with self.assertRaisesRegex(ValueError,"integrity"):self.supervisor().tick()
        stop=self.supervisor().tick()
        self.assertEqual(stop["status"],"INTEGRITY_STOP")
        self.assertEqual(stop["current"]["step"],1)
        self.assertEqual(stop["ticks"],2)
        p,r=self.bind(cohort(),seed=124)
        with self.assertRaisesRegex(ValueError,"campaign plan"):
            self.supervisor(p,r).tick()

    def test_storage_budget_fails_closed(self):
        p,r=self.bind(cohort(),max_bytes=100)
        with self.assertRaisesRegex(ValueError,"budget"):
            self.supervisor(p,r).tick()
        j=self.supervisor(p,r).tick()
        self.assertEqual(j["status"],"INTEGRITY_STOP")
        self.assertEqual(j["current"]["step"],0)
        self.assertEqual(j["ticks"],1)
        self.assertFalse(list(self.root.glob("*.snapshot")))
