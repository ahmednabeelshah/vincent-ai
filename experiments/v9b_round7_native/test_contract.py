import unittest
import torch
from experiments.v9b_round5.fixture import synthetic
from .exchange import NativeExchange
from .screen import corpus,batch

class Contract(unittest.TestCase):
    def test_native_identity_and_hooks(self):
        parent,tok,_=synthetic(13)
        m=NativeExchange(parent)
        old,*_=corpus(tok,13)
        x,y=batch(tok,old[:2])
        m.eval()
        with torch.no_grad():
            off=m(x,mode="off")["logits"]
            self.assertTrue(torch.equal(off,m(x,mode="cross")["logits"]))
            self.assertTrue(torch.equal(off,m(x,mode="self")["logits"]))
        m.train()
        m(x,y,mode="cross")["loss"].backward()
        self.assertTrue(all(a.up.weight.grad is not None and torch.isfinite(a.up.weight.grad).all() for a in m.adapters))
        self.assertTrue(all(not l._forward_hooks and not l.router._forward_hooks and all(not p._forward_hooks for p in l.peers) for l in parent.layers))

    def test_curriculum_disjoint(self):
        _,tok,_=synthetic(29)
        old,new,ret,transfer,composition=corpus(tok,29)
        tr={r[0] for r in old+new}
        self.assertFalse(tr&{r[0] for r in ret+transfer+composition})
        self.assertTrue(all("LXN?" not in r[0] for r in new))
