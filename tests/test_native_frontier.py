import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from vincent.optimization_engine import native_frontier as n

class QueueTests(unittest.TestCase):
    def setUp(self):
        self.t=tempfile.TemporaryDirectory()
        self.addCleanup(self.t.cleanup)
        self.p=Path(self.t.name)
        self.q=n.NativeQueue(self.p/"state.db","identity")
        self.c=dict(lr=.0001,steps=8,scope="head",seed=1)
    def test_duplicate_and_persistence(self):
        k=self.q.submit(self.c,"external")
        self.assertEqual(k,self.q.submit(self.c,"other AI"))
        self.assertEqual(self.q.claim()[0],k)
        self.assertIsNone(self.q.claim())
        self.q.finish(k,{"status":"REJECTED"})
        self.assertEqual(n.NativeQueue(self.p/"state.db","identity").summary(),{"REJECTED":1})
    def test_replenishment(self):
        self.assertEqual(self.q.replenish(7),7)
        self.assertEqual(self.q.replenish(5),5)
        self.assertEqual(self.q.summary(),{"PENDING":12})
    def test_no_double_claim(self):
        self.q.submit(self.c,"external")
        q2=n.NativeQueue(self.p/"state.db","identity")
        self.assertIsNotNone(self.q.claim())
        self.assertIsNone(q2.claim())
    def test_missing_model_holds(self):
        self.q.submit(self.c,"external")
        with patch.object(n,"native_trial",side_effect=FileNotFoundError):
            out=n.cycle(self.q,self.p,"missing",{},seconds=1)
        self.assertEqual(out["completed"],0)
        self.assertEqual(out["summary"],{"HOLD":1})
    def test_bad_config(self):
        for c in (dict(self.c,steps=0),dict(self.c,scope="arbitrary"),dict(self.c,lr=float("nan")),dict(self.c,seed=True)):
            with self.assertRaises(ValueError): self.q.submit(c,"external")
    def test_panel_pin_and_overlap(self):
        path=self.p/"panels.json"
        path.write_text(json.dumps(dict(train=[[1,2]],development=[[2,3]],retention=[[3,4]],independent=[[4,5]])))
        self.assertEqual(len(n.load_panels(path,n.file_digest(path))),4)
        with self.assertRaises(ValueError): n.load_panels(path,"wrong")
        path.write_text(json.dumps(dict(train=[[1,2]],development=[[1,2]],retention=[[3,4]],independent=[[4,5]])))
        with self.assertRaises(ValueError): n.load_panels(path,n.file_digest(path))
    def test_readiness_requires_replicated_native_evidence(self):
        for seed in range(5):
            cfg=dict(self.c,seed=seed)
            k=self.q.submit(cfg,"external")
            self.assertEqual(self.q.claim()[0],k)
            self.q.finish(k,{"status":"PASS","actual_model":True,"completed_updates":8,"forgetting_count":0})
        self.assertEqual(self.q.readiness(self.c)["status"],"READY_FOR_INDEPENDENT_VALIDATION")
        self.assertFalse(self.q.readiness(self.c)["promotion_allowed"])
        k=self.q.submit(dict(self.c,seed=99),"external")
        self.q.claim()
        self.q.finish(k,{"status":"REJECTED","actual_model":True,"completed_updates":8,"forgetting_count":1})
        self.assertEqual(self.q.readiness(self.c)["status"],"HOLD")
