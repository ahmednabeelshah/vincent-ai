"""Distinct two-generation CAS transport with native segmented restore and exact next update."""
import json
from pathlib import Path
import tempfile
from time import perf_counter
import unittest

import torch
from bridge import checkpoint_cas_v2 as c
from bridge.test_checkpoint_cas_v2 import budget
from experiments.v9b_engine.checkpoint import Journal
from experiments.v9b_engine.workload import fixture,stress,tensors
from .content_history import attach_content
from .engine import Unified
from .native_journal import JournalTrainer
from .segmented_journal import SegmentedTrainer

def state(e):
    return tensors(e.opt.params.items()),tensors(e.opt.items()),dict(e.opt.count)

def objective(m):
    x,y=stress(1,12,int(torch.randint(100,9999,(1,)).item()))
    return m(x,labels=y,memory_enabled=True)["loss"]

class NativeCAS(unittest.TestCase):
    def test_transport_and_resumed_training(self):
        d=tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        root=Path(d.name)
        def make():
            m,_=fixture(.03,9321)
            torch.manual_seed(9321)
            attach_content(m,rank=8)
            e=Unified(m,root,chunk=4096)
            self.addCleanup(e.close)
            names=tuple(n for n in e.opt.params if n.startswith("unified_memory."))
            t=JournalTrainer(e,[("adaptive",names),("fast",()),("full",())])
            ident=t.binding(parent="a"*64,curriculum="b"*64,source="c"*40,seed=9321)
            seg=SegmentedTrainer(t,segment_elements=2048)
            return t,seg,seg.binding(ident)
        t,a,binding=make()
        args=dict(binding=binding,parent="a"*64,source="c"*40)
        store=c.PosixStore(root/"store")
        path=root/"original"
        with Journal(path,binding) as log:
            self.assertIsNone(a.restore(log))
            t.update(objective,gradient_ram_bytes=32<<20)
            p=a.save(log,{"cut":1})
            log.verify(a,p)
            first,rec1=c.publish(store,p,previous=None,budget=budget(objects=20000),layout="tensor",**args)
            t.update(objective,gradient_ram_bytes=32<<20)
            p=a.save(log,{"cut":2})
            log.verify(a,p)
            start=perf_counter()
            second,rec2=c.publish(store,p,previous=first,budget=budget(objects=20000),layout="tensor",**args)
            save=perf_counter()-start
            self.assertGreater(rec2["reused_chunks"],0)
            self.assertLess(rec2["new_payload_bytes"],rec2["unique_bytes"])
            cut=state(t.engine); rng=torch.get_rng_state().clone()
            expected=t.update(objective,gradient_ram_bytes=32<<20)
            end=state(t.engine)
        t2,b,ident2=make()
        self.assertEqual(binding,ident2)
        # Fresh Journal initializes pin before transport restoration.
        destination=root/"restored"
        with Journal(destination,binding) as log:
            start=perf_counter()
            c.restore(store,second,destination,budget=budget(),**args)
            self.assertEqual(b.restore(log),{"cut":2})
            restore=perf_counter()-start
            self.assertEqual(cut,state(t2.engine))
            self.assertTrue(torch.equal(torch.get_rng_state(),rng))
            actual=t2.update(objective,gradient_ram_bytes=32<<20)
            for k in ("loss","raw","update"): self.assertEqual(expected[k],actual[k])
            self.assertEqual(end,state(t2.engine))
        print("NATIVE_TENSOR_CAS",json.dumps(dict(actual_weights=False,first=rec1,second=rec2,
             weights_moments_clocks_rng_exact=True,next_update_exact=True,logical_tensors=len(t.engine.opt.params),
             segments=len(a.parts),save_s=save,restore_s=restore),sort_keys=True))
