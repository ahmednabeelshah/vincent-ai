"""Exact two-step block AdamW vs existing whole-tensor spool, synthetic only."""
import os,unittest,tempfile,time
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
from .block_adam import BlockAdam

def run(block):
    m,_=fixture(.03,261217);promote_disposable(m);m.train();records=[];seconds=[]
    with tempfile.TemporaryDirectory() as d:
        opt=BlockAdam(m,3e-4,scratch=d,chunk_elements=4096) if block else Adam(m,3e-4,storage="paged",scratch=d)
        s=GradientSpool(m,d)
        try:
            for i in range(2):
                x,y=stress(1,12,261217+i)
                with s.capture():
                    h,a=layers(m,x,(0,1,2),True);z=m.lm_head(h)[:,:-1]
                    loss=F.cross_entropy(z.reshape(-1,m.vocab_size),y[:,1:].reshape(-1))+.01*a/len(m.layers)
                    loss.backward()
                t=time.monotonic()
                r=opt.step_spooled(s) if block else s.step(opt)
                seconds.append(time.monotonic()-t)
                records.append(dict(loss=float(loss.detach()),r=r,raw=dict(s.hashes),weights=tensors(m.state_dict().items()),moments=tensors(opt.items()),clocks=dict(opt.count)))
        finally:s.close();opt.close()
    return records,seconds
class BlockTests(unittest.TestCase):
    def test_exact(self):
        torch.set_num_threads(2)
        a,ta=run(False);b,tb=run(True)
        self.assertEqual(a,b)
        print("B_BLOCK_ADAM_PARITY",dict(exact=True,steps=2,reference_seconds=ta,block_seconds=tb,chunk_elements=4096),flush=True)
if __name__=="__main__":unittest.main()
