"""Matched synthetic cooperation screen. No private data or model access."""
import copy
import json
import time
import resource
import torch
from torch.nn import functional as F
from .cooperation import Toy

SEEDS=(13,29,47,61,79)
MODES=("off","self","cross")
def task(a,b,t):
    if t == 0:
        return (a+b)%7
    if t == 1:
        return (a*b)%7
    return ((a+b)*a)%7

def panels():
    # Held-out operand pairs are excluded across ALL tasks. Distinct task 2
    # is taught only on training pairs; no generated labels in prompt tokens.
    tr=[(a,b) for a in range(7) for b in range(7) if (a+2*b)%4 != 0]
    te=[(a,b) for a in range(7) for b in range(7) if (a+2*b)%4 == 0]
    def pack(pairs,types):
        rows=[(t,a,b) for t in types for a,b in pairs]
        return torch.tensor([[7+t,a,b] for t,a,b in rows]),torch.tensor([task(a,b,t) for t,a,b in rows])
    return pack(tr,[0]),pack(tr,[1,2]),pack(te,[0]),pack(te,[1]),pack(te,[2])

def compare():
    old,new,ret,transfer,compose=panels()
    result={"scope":"synthetic_single_answer_token","promotion":False,"seeds":[]}
    def score(m,mode):
        with torch.no_grad():
            return [(m(x,mode).argmax(-1)==y).tolist() for x,y in (ret,transfer,compose)]
    def update(m,opt,x,y,mode):
        opt.zero_grad(set_to_none=True)
        loss=F.cross_entropy(m(x,mode),y)
        if not torch.isfinite(loss):
            raise ValueError("nonfinite loss")
        loss.backward()
        opt.step()
    start=time.monotonic()
    for seed in SEEDS:
        torch.manual_seed(seed)
        m=Toy()
        opt=torch.optim.AdamW(m.parameters(),lr=.01,foreach=False,fused=False)
        for _ in range(100):
            update(m,opt,*old,"off")
        parent=copy.deepcopy(m.state_dict())
        base=score(m,"off")
        g=torch.Generator().manual_seed(seed+1000)
        draws=[(torch.randint(len(new[0]),(16,),generator=g),torch.randint(len(old[0]),(16,),generator=g)) for _ in range(120)]
        record={"seed":seed,"parent":[sum(a) for a in base],"n":[len(a) for a in base],"arms":{}}
        for mode in MODES:
            m.load_state_dict(parent,strict=True)
            opt=torch.optim.AdamW(m.parameters(),lr=.003,foreach=False,fused=False)
            tic=time.monotonic()
            for ni,oi in draws:
                if time.monotonic()-start>180:
                    raise TimeoutError("bounded fixture")
                x=torch.cat([new[0][ni],old[0][oi]])
                y=torch.cat([new[1][ni],old[1][oi]])
                update(m,opt,x,y,mode)
            outcomes=score(m,mode)
            if mode=="off":
                control=outcomes
            def paired(reference):
                return [{"wins":sum(b and not a for a,b in zip(x,y)),"losses":sum(a and not b for a,b in zip(x,y))} for x,y in zip(reference,outcomes)]
            record["arms"][mode]={"correct":[sum(a) for a in outcomes],"vs_parent":paired(base),"vs_off":paired(control),
                "seconds":time.monotonic()-tic,"parameters":sum(p.numel() for p in m.parameters()),
                "updates":len(draws),"peak_process_rss_bytes":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024}
        result["seeds"].append(record)
    return result

if __name__=="__main__":
    print(json.dumps(compare(),allow_nan=False))
