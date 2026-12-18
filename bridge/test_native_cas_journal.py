"""New CASJournal integrated restart and pin transaction; PUBLIC fixture only."""
from pathlib import Path
import tempfile
import unittest
import torch

from bridge import checkpoint_cas_v2 as c
from bridge.native_cas_journal import CASJournal,RootRegistry
from bridge.test_checkpoint_cas_v2 import budget
from experiments.v9b_engine.workload import fixture,stress,tensors
from experiments.vincent_unified.content_history import attach_content
from experiments.vincent_unified.engine import Unified
from experiments.vincent_unified.native_journal import JournalTrainer
from experiments.vincent_unified.segmented_journal import SegmentedTrainer


class NativeDurablePin(unittest.TestCase):
    def test_pin_reload_next_update_and_interruption(self):
        tmp=tempfile.TemporaryDirectory();self.addCleanup(tmp.cleanup)
        root=Path(tmp.name)
        def make():
            m,_=fixture(.03,9321)
            torch.manual_seed(9321);attach_content(m,rank=8)
            e=Unified(m,root,chunk=4096);self.addCleanup(e.close)
            names=tuple(n for n in e.opt.params if n.startswith("unified_memory."))
            t=JournalTrainer(e,[("adaptive",names),("fast",()),("full",())])
            ident=t.binding(parent="a"*64,curriculum="b"*64,source="c"*40,seed=9321)
            seg=SegmentedTrainer(t,segment_elements=8192)
            return t,seg,seg.binding(ident),tensors(m.named_buffers())
        def objective(m):
            x,y=stress(1,12,int(torch.randint(100,9999,(1,)).item()))
            return m(x,labels=y,memory_enabled=True)["loss"]
        def state(t):
            return tensors(t.engine.opt.params.items()),tensors(t.engine.opt.items()),dict(t.engine.opt.count)
        t,a,binding,buffers=make()
        registry_root=root/"registry";registry_root.mkdir(mode=0o700)
        lineage=dict(binding=binding,parent="a"*64,source="c"*40)
        registry=RootRegistry(registry_root,**lineage);self.addCleanup(registry.close)
        store=c.PosixStore(root/"store")
        def log(path,registry_ref,admission=None):
            return CASJournal(path,binding,parent="a"*64,source="c"*40,store=store,
                budget=admission or budget(objects=50000,manifest=16<<20),registry=registry_ref,
                lease_check=lambda:True,expected_buffers=buffers)
        with log(root/"first",registry) as j:
            self.assertIsNone(a.restore(j))
            t.update(objective,gradient_ram_bytes=32<<20)
            a.save(j,{"cut":1})
            pinned=registry.pins()
            self.assertEqual(len(pinned),1)
            self.assertTrue(j.publications[0]["byte_exact_verified"])
            self.assertFalse(j.publications[0]["native_continuation_verified"])
            cut=state(t);rng=torch.get_rng_state().clone()
            expected=t.update(objective,gradient_ram_bytes=32<<20)
            end=state(t)
            def fault(stage):
                if stage=="after_publish":raise RuntimeError("fixture interruption")
            with self.assertRaises(RuntimeError):a.save(j,{"cut":2},fault=fault)
            self.assertTrue(j.poisoned)
            self.assertTrue(t.bad)
            self.assertEqual(registry.pins(),pinned)
            with self.assertRaises(c.Capacity):a.save(j,{"cut":2})
        # A fresh process-equivalent native trainer and independently
        # reopened root registry recover the exact registered generation.
        t2,b,binding2,buffers2=make()
        self.assertEqual((binding2,buffers2),(binding,buffers))
        registry2=RootRegistry(registry_root,**lineage);self.addCleanup(registry2.close)
        with log(root/"fresh",registry2) as j:
            self.assertEqual(b.restore(j),{"cut":1})
            self.assertEqual(cut,state(t2))
            self.assertTrue(torch.equal(rng,torch.get_rng_state()))
            actual=t2.update(objective,gradient_ram_bytes=32<<20)
            for k in ("loss","raw","update"):self.assertEqual(expected[k],actual[k])
            self.assertEqual(end,state(t2))
            b.save(j,{"cut":2})
            self.assertEqual([s for s,_ in registry2.pins()],[2,1])
            with self.assertRaises(c.Integrity):registry2.append(3,"a"*64,None)


if __name__=="__main__":
    unittest.main()
