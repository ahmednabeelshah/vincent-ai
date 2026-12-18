"""Fresh factorized latent retrieval falsification. Public hidden vectors only.

Separate key and value projections, encode first/last separately, and restrict
the answer head to retrieved content (no direct query-to-value shortcut).
All arms see the same mixed vectors and prefix/query boundary.
"""
import json
import random
import sys
from time import perf_counter
from experiments.v9b_engine.resources import enter
if __name__=="__main__":
    ADMISSION=enter(threads=2)
import torch
from torch import nn
from torch.nn import functional as F
from .latent_screen import encode, MemoryReadout, HistoryReadout, accuracy, WIDTH, KEYS, VALUES
from experiments.v9b_engine.workload import digest


class Factorized(nn.Module):
    def __init__(self, uniform=False):
        super().__init__()
        self.uniform=uniform
        self.key=nn.Linear(WIDTH,16,bias=False)
        self.value=nn.Linear(WIDTH,16,bias=False)
        self.query=nn.Linear(WIDTH,16,bias=False)
        self.address=nn.Parameter(torch.randn(4,16)*.1)
        self.role=nn.Linear(WIDTH,1)
        self.head=nn.Linear(16,VALUES)

    def forward(self,x):
        k=F.normalize(self.key(x[:,:-1]),dim=-1)
        a=F.normalize(self.address,dim=-1)
        w=(16*k@a.T).softmax(-1)
        if self.uniform: w=w*0+.25
        values=self.value(x[:,:-1])
        fast=values.new_zeros(len(x),4,16)
        slow=torch.zeros_like(fast)
        occ=values.new_zeros(len(x),4,1)
        for weight,v in zip(w.unbind(1),values.unbind(1)):
            weight=weight.unsqueeze(-1)
            first=weight*(1-occ)
            slow=slow+first*(v.unsqueeze(1)-slow)
            occ=occ+first
            fast=fast+weight*(v.unsqueeze(1)-fast)
        q=F.normalize(self.query(x[:,-1]),dim=-1)
        read=(16*(q@a.T)+occ.squeeze(-1).clamp_min(1e-6).log()).softmax(-1)
        role=self.role(x[:,-1]).sigmoid().unsqueeze(-1)
        context=role*slow+(1-role)*fast
        return self.head(torch.einsum("bs,bsd->bd",read,context))

class ContentHistory(nn.Module):
    """Uncompressed learned key/value comparator with query-selected position."""
    def __init__(self):
        super().__init__()
        self.key=nn.Linear(WIDTH,16,bias=False)
        self.query=nn.Linear(WIDTH,16,bias=False)
        self.value=nn.Linear(WIDTH,16,bias=False)
        self.role=nn.Linear(WIDTH,1)
        self.head=nn.Linear(16,VALUES)
    def forward(self,x):
        k=F.normalize(self.key(x[:,:-1]),dim=-1)
        q=F.normalize(self.query(x[:,-1]),dim=-1)
        positions=torch.linspace(-1,1,k.shape[1],device=x.device)
        role=6*self.role(x[:,-1]).tanh()
        w=(16*torch.einsum("br,btr->bt",q,k)+role*positions).softmax(-1)
        return self.head(torch.einsum("bt,btr->br",w,self.value(x[:,:-1])))


def permitted(k,v):
    return (k+2*v)%5!=0

def row(rng,length,novel=False):
    k=rng.randrange(KEYS)
    positions=sorted(rng.sample(range(length),3))
    first=bool(rng.randrange(2))
    target=positions[0] if first else positions[-1]
    records=[]
    for i in range(length):
        a=k if i in positions else rng.choice([j for j in range(KEYS) if j!=k])
        values=[v for v in range(VALUES) if permitted(a,v)!=(novel and i==target)]
        records.append((a,rng.choice(values)))
    return tuple(records),k,first,records[target][1],target

def signature(r):
    return r[0],r[1],r[2]

def panels():
    rng=random.Random(73397)
    train=[[row(rng,8) for _ in range(24)] for _ in range(360)]
    seen={signature(r) for batch in train for r in batch}
    result={}
    for k,seed,length,novel in [("iid",3991,8,False),("long",4117,18,False),("novel",5107,18,True)]:
        rng=random.Random(seed); rows=[]
        while len(rows)<256:
            r=row(rng,length,novel); sig=signature(r)
            if sig not in seen:seen.add(sig); rows.append(r)
        result[k]=rows
    cf=[]
    for records,k,first,label,target in result["long"]:
        other=next(v for v in range(VALUES) if v!=label and permitted(k,v))
        rec=list(records);rec[target]=(k,other)
        cf.append((tuple(rec),k,first,other,target))
    return train,result,cf

def main():
    seed=int(sys.argv[1])
    mixing,_=torch.linalg.qr(torch.randn(WIDTH,WIDTH,generator=torch.Generator().manual_seed(32477)))
    train,pan,cf=panels()
    batches=[encode(rows,mixing) for rows in train]
    tests={k:encode(rows,mixing) for k,rows in pan.items()}
    cx,cy=encode(cf,mixing)
    print("N_FACT_ADMISSION",json.dumps(ADMISSION),flush=True)
    for arm in ("factorized","uniform","content_history","original"):
        torch.manual_seed(seed)
        m=(Factorized(arm=="uniform") if arm in ("factorized","uniform") else
           ContentHistory() if arm=="content_history" else MemoryReadout(False))
        opt=torch.optim.AdamW(m.parameters(),lr=.003)
        start=perf_counter()
        for x,y in batches:
            opt.zero_grad(set_to_none=True)
            loss=F.cross_entropy(m(x),y)
            loss.backward();opt.step()
        train_s=perf_counter()-start
        start=perf_counter()
        with torch.no_grad():
            p={};scores={}
            for k,(x,y) in tests.items():p[k],scores[k]=accuracy(m,x,y)
            cp,_=accuracy(m,cx,cy)
            pair=int(((p["long"]==tests["long"][1])&(cp==cy)).sum())
        print("N_FACT",json.dumps(dict(seed=seed,arm=arm,parameters=sum(p.numel() for p in m.parameters()),
            updates=len(batches),train_rows=len(batches)*24,train_events=len(batches)*24*9,
            panel_digest=digest(pan),n=256,exact=scores,counterfactual_both=pair,
            train_s=train_s,eval_s=perf_counter()-start,loss=float(loss.detach()),actual_weights=False)),flush=True)

if __name__=="__main__":main()
