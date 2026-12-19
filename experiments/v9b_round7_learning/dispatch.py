"""Synthetic stateless bank dispatch. Unknown/stateful banks keep full sequence.
Only compare against SAME sparse gates, not dense nine-bank V9B.
"""
import statistics,time
import torch
from torch import nn

class Pointwise(nn.Module):
    def __init__(self,d,h):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(d,h,bias=False),nn.SiLU(),nn.Linear(h,d,bias=False))
    def forward(self,x): return self.net(x)

class Stateful(nn.Module):
    def forward(self,x): return x.cumsum(dim=1)

def mix(x,g,banks,sparse):
    if x.ndim!=3 or g.shape!=(*x.shape[:2],len(banks)): raise ValueError("layout")
    out=torch.zeros_like(x); work=0
    for j,bank in enumerate(banks):
        w=g[...,j:j+1]
        # Explicit fixture type only, not inferred from a module name.
        if sparse and type(bank) is Pointwise:
            mask=w[...,0].ne(0)
            n=int(mask.sum())
            contribution=torch.zeros_like(x)
            if n:
                contribution[mask]=bank(x[mask])*w[mask]
            work+=n
        else:
            contribution=w*bank(x)
            work+=x.shape[0]*x.shape[1]
        out=out+contribution
    return out,work

def gates(x,router,k):
    z=router(x);v,i=z.topk(k,dim=-1)
    return torch.zeros_like(z).scatter(-1,i,v.softmax(-1))

@torch.no_grad()
def run():
    torch.manual_seed(420)
    banks=nn.ModuleList([Pointwise(128,512) for _ in range(8)]+[Stateful()])
    router=nn.Linear(128,9)
    results=[]
    for shape in ((1,32,128),(4,128,128),(4,256,128)):
        x=torch.randn(shape)
        for k in (1,3,9):
            g=gates(x,router,k)
            a,full=mix(x,g,banks,False);b,used=mix(x,g,banks,True)
            err=float((a-b).abs().max())
            if not torch.allclose(a,b,atol=2e-6,rtol=2e-5): raise ValueError("masked parity")
            timings={False:[],True:[]}
            for i in range(9):
                for mode in ((False,True) if i%2==0 else (True,False)):
                    t=time.perf_counter();mix(x,g,banks,mode);timings[mode].append(time.perf_counter()-t)
            results.append(dict(shape=shape,k=k,full_bank_tokens=full,executed_bank_tokens=used,
                max_error=err,bitwise=torch.equal(a,b),dense_s=statistics.median(timings[False][2:]),
                sparse_s=statistics.median(timings[True][2:])))
    return dict(scope="synthetic_masked_dispatch",results=results,promotion=False)
