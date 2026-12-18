"""Native Journal segmented moment parity and corruption fallback on fixtures."""
import tempfile
from pathlib import Path
import json
from time import perf_counter
import unittest
import torch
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

class Segmented(unittest.TestCase):
    def setUp(self):
        d=tempfile.TemporaryDirectory(); self.addCleanup(d.cleanup)
        self.path=Path(d.name)

    def trainer(self):
        m,_=fixture(.03,8239)
        torch.manual_seed(8239)
        attach_content(m,rank=8)
        e=Unified(m,self.path,chunk=4096); self.addCleanup(e.close)
        names=tuple(n for n in e.opt.params if n.startswith("unified_memory."))
        t=JournalTrainer(e,[("adaptive",names),("fast",()),("full",())])
        identity=t.binding(parent="a"*64,curriculum="b"*64,source="c"*40,seed=8239)
        seg=SegmentedTrainer(t,segment_elements=2048)
        return t,seg,seg.binding(identity)

    def test_segmented_logical_clocks_and_fallback(self):
        t,a,identity=self.trainer()
        e=t.engine
        self.assertGreater(len(a.parts),len(e.opt.params))
        path=self.path/"seg"
        with Journal(path,identity) as log:
            self.assertIsNone(a.restore(log))
            r1=t.update(objective,gradient_ram_bytes=32<<20)
            a.save(log,{"cut":1})
            cut=state(e)
            rng=torch.get_rng_state().clone()
            r2=t.update(objective,gradient_ram_bytes=32<<20)
            start=perf_counter()
            bad=a.save(log,{"cut":2}); save_s=perf_counter()-start
            final2=state(e)
            rng2=torch.get_rng_state().clone()
            r3=t.update(objective,gradient_ram_bytes=32<<20)
            final3=state(e)
        # First verify valid newest generation on fresh logical graph.
        t2,b,ident2=self.trainer()
        self.assertEqual(identity,ident2)
        with Journal(path,identity) as log:
            start=perf_counter()
            self.assertEqual(b.restore(log),{"cut":2}); restore_s=perf_counter()-start
            self.assertEqual(final2,state(t2.engine))
            self.assertTrue(torch.equal(torch.get_rng_state(),rng2))
            got=t2.update(objective,gradient_ram_bytes=32<<20)
            for k in ("loss","raw","update"):self.assertEqual(r3[k],got[k])
            self.assertEqual(final3,state(t2.engine))
        # Damage newest payload; native verifier must fall back to step1, not silently restart.
        piece=next(bad.glob("part-*.safetensors"))
        with piece.open("ab") as f:f.write(b"x")
        t3,c,_=self.trainer()
        with Journal(path,identity) as log:
            self.assertEqual(c.restore(log),{"cut":1})
            self.assertEqual(log.fallbacks,1)
            self.assertEqual(cut,state(t3.engine))
            self.assertTrue(torch.equal(torch.get_rng_state(),rng))
            got=t3.update(objective,gradient_ram_bytes=32<<20)
            for k in ("loss","raw","update"):self.assertEqual(r2[k],got[k])
            self.assertEqual(final2,state(t3.engine))
        print("N_SEGMENTED",json.dumps(dict(actual_weights=False,logical_tensors=len(e.opt.params),
              segments=len(a.parts),segment_elements=a.segment_elements,cut=2,fallback_cut=1,
              weights_moments_clocks_rng_exact=True,raw_clipped_exact=True,corruption_fallback=True,
              save_s=save_s,restore_s=restore_s,
              total_local_bytes=sum(p.stat().st_size for p in path.rglob("*") if p.is_file()))))
