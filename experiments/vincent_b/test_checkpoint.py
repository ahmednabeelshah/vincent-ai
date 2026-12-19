"""Synthetic full-network checkpoint and exact resumed-step contract."""
import os,tempfile,unittest
from pathlib import Path
if os.getenv("GITHUB_ACTIONS")=="true":
    from experiments.v9b_engine.resources import enter
    enter(threads=2,limit=4*1024**3)
import torch
from torch.nn import functional as F
from experiments.v9b_engine.workload import fixture,stress,tensors
from experiments.v9b_engine.optimizer import Adam
from experiments.v9b_round5.learning import layers
from .convert import promote_disposable
from .stream import GradientSpool
from .checkpoint import save,restore_disposable

def step(m,opt,s,i):
    x,y=stress(1,12,261217+i)
    with s.capture():
        h,a=layers(m,x,(0,1,2),True);z=m.lm_head(h)[:,:-1]
        loss=F.cross_entropy(z.reshape(-1,m.vocab_size),y[:,1:].reshape(-1))+.01*a/len(m.layers)
        loss.backward()
    s.step(opt)
    return float(loss.detach()),tensors(m.state_dict().items()),tensors(opt.items()),dict(opt.count)
class CheckpointTests(unittest.TestCase):
    def test_roundtrip(self):
        torch.set_num_threads(2)
        with tempfile.TemporaryDirectory() as d:
            m,_=fixture(.03,261217);promote_disposable(m);m.train()
            o=Adam(m,3e-4,storage="paged",scratch=d);s=GradientSpool(m,d)
            try:
                step(m,o,s,0);dest=Path(d)/"checkpoint";parent="a"*64
                h=save(m,o,parent,dest)
                expected=step(m,o,s,1)
                m2,_=fixture(.03,261217);promote_disposable(m2);m2.train()
                o2=Adam(m2,3e-4,storage="paged",scratch=d);s2=GradientSpool(m2,d)
                try:
                    with self.assertRaises(ValueError):restore_disposable(m2,o2,"b"*64,dest,h)
                    self.assertEqual(restore_disposable(m2,o2,parent,dest,h),1)
                    self.assertEqual(step(m2,o2,s2,1),expected)
                finally:s2.close();o2.close()
            finally:s.close();o.close()
if __name__=="__main__":unittest.main()
