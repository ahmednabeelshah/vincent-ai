"""Public latent-address screen on mixed hidden vectors (no key-index input).

Same train batches/seeds, learning rate, selected outputs and evaluation panels.
Uniform routing is an architectural ablation with equal parameter inventory,
not an equal effective capacity control. Learned full history uses the same
hidden vectors and update count, with its actual parameter/time costs reported.
"""
import json
import random
from time import perf_counter
import sys
from experiments.v9b_engine.resources import enter
if __name__ == "__main__":
    ADMISSION = enter(threads=2)
import torch
from torch import nn
from torch.nn import functional as F
from .latent_memory import LatentMemory
from experiments.v9b_engine.workload import digest


KEYS, VALUES, WIDTH = 4, 6, 24

def make_panel(rng, n, length, novel=False):
    panel = []
    while len(panel) < n:
        key = rng.randrange(KEYS)
        earlier = rng.randrange(length//2)
        later = rng.randrange(length//2, length)
        query_first = bool(rng.randrange(2))
        target = earlier if query_first else later
        available = lambda k: [v for v in range(VALUES) if (k+v)%4 != 0]
        records = [(rng.choice([k for k in range(KEYS) if k!=key]),0) for i in range(length)]
        records[earlier] = (key,0); records[later] = (key,0)
        records = [(k,rng.choice(available(k))) for k,_ in records]
        if novel:
            records[target] = (key,rng.choice([v for v in range(VALUES) if (key+v)%4==0]))
        panel.append((tuple(records),key,query_first,records[target][1],target))
    return panel

def counterfactuals(rows):
    out = []
    for records,key,first,label,target in rows:
        alt = next(v for v in range(VALUES) if v != label and (key+v)%4 != 0)
        changed = list(records); changed[target]=(key,alt)
        out.append((tuple(changed),key,first,alt,target))
    return out

def encode(rows, mixing):
    raw = torch.zeros(len(rows),len(rows[0][0])+1,WIDTH)
    ys = []
    for i,(records,key,first,label,target) in enumerate(rows):
        for j,(k,v) in enumerate(records):
            raw[i,j,k]=1; raw[i,j,KEYS+v]=1
            raw[i,j,10]=1; raw[i,j,13]=(j+1)/32
        raw[i,-1,key]=1
        raw[i,-1,11 if first else 12]=1
        ys.append(label)
    return (raw @ mixing).contiguous(),torch.tensor(ys)

class UniformMemory(LatentMemory):
    def address_weights(self,event):
        w=super().address_weights(event)
        return w*0+1/self.slots

class MemoryReadout(nn.Module):
    def __init__(self,uniform):
        super().__init__()
        self.memory=(UniformMemory if uniform else LatentMemory)(WIDTH,rank=16,slots=4)
        self.head=nn.Linear(WIDTH,VALUES)
    def forward(self,x):
        return self.head(self.memory(x)[:,-1])

class HistoryReadout(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=nn.Linear(WIDTH,32)
        self.gru=nn.GRU(32,32,batch_first=True)
        self.query=nn.Linear(WIDTH,32)
        self.key=nn.Linear(32,32)
        self.out=nn.Sequential(nn.Linear(32+WIDTH,32),nn.GELU(),nn.Linear(32,VALUES))
    def forward(self,x):
        mem,_=self.gru(F.gelu(self.encoder(x[:,:-1])))
        q=self.query(x[:,-1])
        w=(torch.einsum("bd,btd->bt",q,self.key(mem))/32**.5).softmax(-1)
        return self.out(torch.cat(((w.unsqueeze(-1)*mem).sum(1),x[:,-1]),-1))

def accuracy(m,x,y):
    pred=m(x).argmax(-1)
    return pred, int((pred==y).sum())

def main():
    seed=int(sys.argv[1])
    mixing,_=torch.linalg.qr(torch.randn(WIDTH,WIDTH,generator=torch.Generator().manual_seed(90211)))
    train_rng=random.Random(13111)
    train=[make_panel(train_rng,24,6) for _ in range(240)]
    batches=[encode(rows,mixing) for rows in train]
    signature=lambda r:(r[0],r[1],r[2])
    seen={signature(r) for rows in train for r in rows}
    panels={}
    for k,s,l,n in [("same_depth",541,6,False),("longer",542,12,False),("novel_pair",543,12,True)]:
        rng=random.Random(s); rows=[]
        while len(rows)<192:
            r=make_panel(rng,1,l,n)[0]; sig=signature(r)
            if sig not in seen:
                seen.add(sig); rows.append(r)
        panels[k]=rows
    cf=counterfactuals(panels["longer"])
    inputs={k:encode(v,mixing) for k,v in panels.items()}
    cx,cy=encode(cf,mixing)
    print("N_LATENT_ADMISSION",json.dumps(ADMISSION),flush=True)
    for arm in ("learned","uniform","history"):
        torch.manual_seed(seed)
        m=HistoryReadout() if arm=="history" else MemoryReadout(arm=="uniform")
        opt=torch.optim.AdamW(m.parameters(),lr=.003)
        start=perf_counter()
        for x,y in batches:
            opt.zero_grad(set_to_none=True)
            loss=F.cross_entropy(m(x),y); loss.backward(); opt.step()
        train_s=perf_counter()-start
        start=perf_counter()
        with torch.no_grad():
            results={}; predictions={}
            for k,(x,y) in inputs.items():
                predictions[k],results[k]=accuracy(m,x,y)
            cp,_=accuracy(m,cx,cy)
            pair=int(((predictions["longer"]==inputs["longer"][1])&(cp==cy)).sum())
        eval_s=perf_counter()-start
        print("N_LATENT",json.dumps(dict(seed=seed,arm=arm,parameters=sum(p.numel() for p in m.parameters()),
             updates=len(batches),train_rows=240*24,train_events=240*24*7,
             panel_digest=digest(panels),exact=results,panel_n=192,counterfactual_both=pair,
             loss=float(loss.detach()),train_s=train_s,eval_s=eval_s,actual_weights=False)),flush=True)

if __name__=="__main__":main()
