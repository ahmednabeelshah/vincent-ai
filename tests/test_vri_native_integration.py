"""New VRI native graph training/recovery fixture, never actual private weights."""
import tempfile
from pathlib import Path
import unittest
import torch
from experiments.v9b_engine.workload import fixture, stress, tensors
from experiments.v9b_engine.checkpoint import Journal
from vincent.factory.contracts import model_state_digest
from vincent.vri.arch_invention import ArchNodeSpec, ArchGraphSpec
from vincent.vri.native_integration import NativeBudget, NativeInventionTrial

def snapshot(trial):
    e=trial.engine
    return tensors(e.opt.params.items()), tensors(e.opt.items()), dict(e.opt.count)

class NativeIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.model,_=fixture(.03,seed=20261218)
        self.parent=model_state_digest(self.model)
        self.graph=ArchGraphSpec("native-fixture","native residual invention",self.model.d_model,
                (ArchNodeSpec("cell","linear_bottleneck",8,("INPUT",)),),"cell")
        self.budget=NativeBudget("public_fixture",4,2048,120.,2<<30,1<<30,"d"*64)
    def build(self,model=None,budget=None):
        if model is None:model,_=fixture(.03,seed=20261218)
        t=NativeInventionTrial(model=model,graph=self.graph,parent_state=self.parent,parent_manifest="c"*64,
            source="a"*40,curriculum="b"*64,seed=88,scratch=self.root,budget=budget or self.budget,
            schedule=("graph","graph+head"))
        self.addCleanup(t.close)
        return t
    def step(self,t,seed):
        x,y=stress(1,12,seed)
        return t.update(input_ids=x,labels=y,split="train",manifest="b"*64)
    def test_real_native_fixture_update_and_segment_resume(self):
        t=self.build()
        self.assertTrue(t.attach_report["function_preserved"])
        initial={n:tensors([(n,p)]) for n,p in t.engine.opt.params.items()}
        r1=self.step(t,91)
        self.assertTrue(r1["update"]["changed"]["integrated_vri_graph.out_proj.weight"])
        self.assertEqual(set(r1["raw"]),set(t.names))
        # Only the opted-in invented graph receives the first update.
        for n in set(initial)-set(t.names):
            self.assertEqual(initial[n],tensors([(n,t.engine.opt.params[n])]))
        with Journal(self.root/"journal",t.binding) as j:
            t.save(j)
        r2=self.step(t,92)
        self.assertTrue(r2["update"]["changed"]["lm_head.weight"])
        ref=snapshot(t)
        u=self.build()
        self.assertEqual(u.binding,t.binding)
        with Journal(self.root/"journal",u.binding) as j:
            self.assertIsNotNone(u.restore(j))
        resume=self.step(u,92)
        for k in ("loss","raw","update"):
            self.assertEqual(resume[k],r2[k])
        self.assertEqual(ref,snapshot(u))
        self.assertEqual(u.tokens_used,t.tokens_used)
        self.assertEqual(model_state_digest(self.model),self.parent)
        print("NATIVE_GRAPH_FIXTURE", {"parameters":t.total,"added":t.attach_report["added_parameters"],
            "exact_resume":True,"scope":"public_fixture","step1":r1["loss"],"step2":r2["loss"]})
    def test_heldout_and_oversized_budget_rejected(self):
        t=self.build()
        x,y=stress(1,12,93)
        with self.assertRaises(ValueError):t.update(input_ids=x,labels=y,split="heldout",manifest="b"*64)
        with self.assertRaises(ValueError):t.update(input_ids=x,labels=y,split="train",manifest="f"*64)
        self.assertEqual(t.trainer.completed,0)
    def test_private_admission_fails_on_public(self):
        b=NativeBudget("private_actual",4,2048,120.,2<<30,1<<30,"d"*64)
        with self.assertRaises(ValueError):self.build(budget=b)

if __name__=="__main__":
    unittest.main()
