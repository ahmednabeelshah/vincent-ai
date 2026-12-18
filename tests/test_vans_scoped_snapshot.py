"""Synthetic native graph; no private bytes."""
from pathlib import Path
import random
import tempfile
import unittest

import numpy as np
import torch

from experiments.vincent_unified.engine import Unified
from experiments.vincent_unified.test_engine import graph, objective, state
from experiments.vincent_unified.scoped_snapshot import baseline,save,restore,sha

P="a"*64
PLAN="b"*64


class ScopeSnapshot(unittest.TestCase):
    def setUp(self):
        d=tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root=Path(d.name)

    def engine(self):
        e=Unified(graph(),self.root,chunk=4096)
        self.addCleanup(e.close)
        return e,baseline(e,P)

    def grow(self,e):
        e.expand(4)
        selected=[n for n in e.opt.params if n.startswith("unified_residual_0.")]
        e.switch("adaptive",selected)
        return selected

    @staticmethod
    def streams():
        return dict(a=random.Random(43),b=torch.Generator().manual_seed(43),
                    c=np.random.default_rng(43))

    @staticmethod
    def random_draw(streams):
        return [random.random(),np.random.rand(),torch.rand(1).item(),
                streams["a"].random(),torch.rand(1,generator=streams["b"]).item(),
                streams["c"].random()]

    def test_exact_growth_clock_moment_rng_cursor_next_step(self):
        e,reference=self.engine()
        names=self.grow(e)
        e.update(objective(0))
        e.update(objective(1))
        a=self.streams()
        path=self.root/"snapshot"
        receipt=save(e,reference,P,PLAN,16,path,max_bytes=2**20,streams=a)
        self.assertEqual(receipt["stored_tensors"],2)
        self.assertGreater(receipt["referenced_tensors"],0)
        self.assertEqual(path.stat().st_size,receipt["bytes"])
        self.assertLess(receipt["bytes"],sum(p.nbytes for p in e.opt.params.values()))
        want=self.random_draw(a)
        b,second=self.engine()
        self.assertEqual(sha(second),sha(reference))
        self.grow(b)
        bstreams=self.streams()
        cursor=restore(b,second,P,PLAN,path,receipt["sha256"],max_bytes=2**20,streams=bstreams)
        self.assertEqual(cursor,16)
        self.assertEqual(self.random_draw(bstreams),want)
        self.assertEqual(state(e.opt),state(b.opt))
        self.assertEqual(list(b.active),names)
        for q in (e,b):
            q.update(objective(2))
        self.assertEqual(state(e.opt),state(b.opt))
        print("SCOPED_EVIDENCE",receipt, "full_weight_bytes",sum(p.nbytes for p in e.opt.params.values()))

    def test_reject_untracked_parent_mutation(self):
        e,ref=self.engine()
        self.grow(e)
        name=next(n for n in ref["tensors"] if n not in e.active)
        with torch.no_grad(): e.opt.params[name].view(-1)[0]+=1
        with self.assertRaisesRegex(ValueError,"unclocked"):
            save(e,ref,P,PLAN,0,self.root/"bad",max_bytes=2**20)
        self.assertFalse((self.root/"bad").exists())

    def test_budget_corruption_no_overwrite_and_poison(self):
        e,ref=self.engine()
        self.grow(e)
        e.update(objective(0))
        path=self.root/"snap"
        with self.assertRaisesRegex(ValueError,"budget"):
            save(e,ref,P,PLAN,1,path,max_bytes=100)
        self.assertFalse(path.exists())
        r=save(e,ref,P,PLAN,1,path,max_bytes=2**20)
        with self.assertRaises(FileExistsError):
            save(e,ref,P,PLAN,1,path,max_bytes=2**20)
        other,ref2=self.engine()
        self.grow(other)
        with self.assertRaisesRegex(ValueError,"lineage"):
            restore(other,ref2,P,"c"*64,path,r["sha256"],max_bytes=2**20)
        self.assertTrue(other.busy)
        with open(path,"r+b") as f:
            f.seek(-1,2)
            n=f.read(1);f.seek(-1,2);f.write(bytes([n[0]^1]))
        other,ref2=self.engine()
        self.grow(other)
        with self.assertRaisesRegex(ValueError,"integrity"):
            restore(other,ref2,P,PLAN,path,r["sha256"],max_bytes=2**20)
        self.assertTrue(other.busy)

    def test_switch_to_original_then_restore_mixed_clocks(self):
        e,ref=self.engine()
        names=self.grow(e)
        e.update(objective(0))
        original=next(n for n in ref["tensors"] if n=="lm_head.weight")
        e.switch("adaptive",[original])
        e.update(objective(1))
        r=save(e,ref,P,PLAN,2,self.root/"mixed",max_bytes=32*2**20)
        self.assertEqual(r["stored_tensors"],3)
        b,ref2=self.engine()
        self.grow(b)
        restore(b,ref2,P,PLAN,self.root/"mixed",r["sha256"],max_bytes=32*2**20)
        self.assertEqual(state(e.opt),state(b.opt))
        self.assertEqual(list(b.active),[original])
        for q in (e,b):
            q.switch("adaptive",names+[original])
            q.update(objective(2))
        self.assertEqual(state(e.opt),state(b.opt))

