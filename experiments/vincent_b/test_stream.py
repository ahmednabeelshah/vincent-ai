"""Public synthetic two-step FP32 raw/clipped/Adam moment parity."""
import os,unittest,tempfile
if os.getenv("GITHUB_ACTIONS")=="true":
    from experiments.v9b_engine.resources import enter
    print("B_STREAM_RESOURCE",enter(threads=2,limit=4*1024**3),flush=True)
import torch
from torch.nn import functional as F
from experiments.v9b_engine.workload import fixture,stress,tensors
from experiments.v9b_engine.optimizer import Adam
from experiments.v9b_round5.learning import layers
from experiments.vincent_b.convert import promote_disposable
from experiments.vincent_b.stream import GradientSpool,digest

def run(spilled):
    m,_=fixture(.03,261217);promote_disposable(m);m.train()
    params=dict(m.named_parameters());records=[]
    with tempfile.TemporaryDirectory() as d:
        opt=Adam(m,3e-4,storage="paged" if spilled else "ram",scratch=d)
        spool=GradientSpool(m,d) if spilled else None
        try:
            for i in range(2):
                x,y=stress(1,12,261217+i)
                def backward():
                    h,aux=layers(m,x,(0,1,2),True)
                    z=m.lm_head(h)[:,:-1]
                    loss=F.cross_entropy(z.reshape(-1,m.vocab_size),y[:,1:].reshape(-1))+.01*aux/len(m.layers)
                    loss.backward();return float(loss.detach())
                if spilled:
                    with spool.capture():loss=backward()
                    raw=dict(spool.hashes);r=spool.step(opt);norm=r["norm"];clipped=r["clipped"]
                else:
                    loss=backward();raw={n:digest(p.grad) for n,p in params.items()}
                    norm=float(torch.nn.utils.clip_grad_norm_(list(params.values()),1.,foreach=False,error_if_nonfinite=True))
                    clipped={n:digest(p.grad) for n,p in params.items()};opt.step(list(params))
                records.append(dict(loss=loss,raw=raw,clipped=clipped,norm=norm,weights=tensors(m.state_dict().items()),moments=tensors(opt.items()),clocks=dict(opt.count)))
        finally:
            if spool:spool.close()
            opt.close()
    return records
class StreamTests(unittest.TestCase):
    def test_two_step_bit_exact(self):
        torch.set_num_threads(2)
        a=run(False);b=run(True)
        self.assertEqual(a,b)
        print("B_STREAM_PARITY",dict(steps=len(b),tensors=len(b[0]["raw"]),exact=True),flush=True)
    def test_incomplete_gradient_rejected(self):
        m=torch.nn.Linear(3,2)
        with tempfile.TemporaryDirectory() as d:
            s=GradientSpool(m,d)
            try:
                with self.assertRaises(ValueError):
                    with s.capture():m.weight.square().sum().backward()
                with self.assertRaises(ValueError):s.clip()
            finally:s.close()
if __name__=="__main__":unittest.main()
