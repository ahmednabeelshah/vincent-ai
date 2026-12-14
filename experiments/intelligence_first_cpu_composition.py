"""CPU-only compositional mechanism screen, not an LLM capability claim.

Learn four atomic affine comparison functions. Two compositions are excluded
entirely from training; evaluate on new operands and those unseen compositions.
Compare flat neural baseline to an explicit reusable neural operator with
matched or greater baseline capacity. All methods receive identical inputs,
labels, optimizer budgets. Extra intermediate supervision is a separate arm.
No symbolic arithmetic solution is used in neural forward passes.
"""
import argparse, copy, hashlib, itertools, json, random, time
import torch
from torch import nn
from torch.nn import functional as F

SEEDS=(21,22,23,24,25)
# Operations applied to scalar state and fresh operand. The encoded op identity
# is all models receive; target generation alone knows these coefficients.
COEFS=((1,1),(1,-1),(2,1),(1,2))
HELD=((0,2),(2,0),(1,3),(3,1))
SEEN=tuple(p for p in itertools.product(range(4),repeat=2) if p not in HELD)
ARMS=("flat","flat_process","shared","shared_process","unshared")
STEPS=500
BATCH=64

def rows(pairs,n,seed,shift=False):
    rng=random.Random(seed)
    result=[]
    for op1,op2 in pairs:
        for label in range(3):
            seen=set()
            while len(seen)<n:
                a,b,c,d=(rng.randint(-20,20) if shift else rng.randint(-8,8) for _ in range(4))
                if shift and max(abs(a),abs(b),abs(c),abs(d))<=8:
                    continue
                u,v=COEFS[op1]; w,z=COEFS[op2]
                mid=u*a+v*b
                end=w*mid+z*c-d
                if int(end>0)-int(end<0)+1!=label:
                    continue
                key=(op1,op2,a,b,c,d)
                if key in seen: continue
                seen.add(key)
                result.append((*key,label,mid,end))
    rng.shuffle(result)
    return result

def encode(r):
    x=torch.tensor([[float(o==j) for j in range(4)]+[float(p==j) for j in range(4)]+
                    [a/8,b/8,c/8,d/8] for o,p,a,b,c,d,y,m,e in r])
    y=torch.tensor([q[-3] for q in r])
    aux=torch.tensor([[q[-2]/8,q[-1]/8] for q in r])
    return x,y,aux

def split(seed):
    tr=rows(SEEN,36,seed)
    keys={q[:6] for q in tr}
    seen_test=[q for q in rows(SEEN,55,seed+100) if q[:6] not in keys]
    held=rows(HELD,90,seed+200)
    shifted=rows(HELD,90,seed+300,True)
    parts=[tr,seen_test,held,shifted]
    sets=[{q[:6] for q in r} for r in parts]
    assert all(len(r)==len(s) for r,s in zip(parts,sets))
    assert all(not a&b for i,a in enumerate(sets) for b in sets[i+1:])
    assert {q[:2] for q in tr}==set(SEEN)
    assert {q[:2] for q in held}==set(HELD)
    return [encode(r) for r in parts],[{"rows":len(r),"sha256":hashlib.sha256(json.dumps(r).encode()).hexdigest()} for r in parts]

class Flat(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(12,64),nn.SiLU(),nn.Linear(64,64),nn.SiLU(),nn.Linear(64,5))
    def forward(self,x):
        z=self.net(x)
        return z[:,:3],z[:,3:]

class Cell(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(6,24),nn.SiLU(),nn.Linear(24,24),nn.SiLU(),nn.Linear(24,1))
    def forward(self,op,a,b):
        return self.net(torch.cat((op,a,b),dim=1))

class Compose(nn.Module):
    def __init__(self,shared):
        super().__init__()
        self.first=Cell()
        self.second=None if shared else Cell()
        self.head=nn.Sequential(nn.Linear(2,24),nn.SiLU(),nn.Linear(24,3))
        self.aux=nn.Linear(2,2)
    def forward(self,x):
        a,b,c,d=x[:,8:9],x[:,9:10],x[:,10:11],x[:,11:12]
        mid=self.first(x[:,:4],a,b)
        end=(self.first if self.second is None else self.second)(x[:,4:8],mid,c)
        # Learned readout receives final state and comparison operand.
        # Process targets supervise the actual intermediate scalar, not an
        # unrelated prediction; final auxiliary uses learned readout.
        logits=self.head(torch.cat((end,d),dim=1))
        final=self.aux(torch.cat((end,d),dim=1))[:,1:2]
        return logits,torch.cat((mid,final),dim=1)

def make(arm,seed):
    torch.manual_seed(seed)
    if arm.startswith("flat"): return Flat()
    return Compose(arm!="unshared")

@torch.no_grad()
def evaluate(m,data):
    x,y,aux=data
    logits,p=m(x)
    vec=logits.argmax(-1)==y
    return vec, float(F.mse_loss(p,aux))

def run(seed):
    start=time.monotonic()
    parts,meta=split(seed)
    x,y,aux=parts[0]
    gen=torch.Generator().manual_seed(seed+1)
    stream=[torch.randint(len(y),(BATCH,),generator=gen) for _ in range(STEPS)]
    results={}; vectors={}
    for arm in ARMS:
        m=make(arm,seed+2)
        params=sum(p.numel() for p in m.parameters())
        opt=torch.optim.AdamW(m.parameters(),lr=.003)
        t=time.monotonic()
        for ids in stream:
            logits,inter=m(x[ids])
            loss=F.cross_entropy(logits,y[ids])
            if arm.endswith("process"):
                loss=loss+.1*F.smooth_l1_loss(inter,aux[ids])
            opt.zero_grad(set_to_none=True)
            assert torch.isfinite(loss)
            loss.backward()
            nn.utils.clip_grad_norm_(m.parameters(),2)
            opt.step()
        seconds=time.monotonic()-t
        m.eval()
        ev=[evaluate(m,p) for p in parts[1:]]
        vectors[arm]=[v for v,_ in ev]
        results[arm]={"parameters":params,"seconds":seconds,"updates":STEPS,
                      "correct":[int(v.sum()) for v,_ in ev],"aux_mse":[s for _,s in ev]}
    assert results["flat"]["parameters"]>=results["unshared"]["parameters"]>=results["shared"]["parameters"]
    for a,vs in vectors.items():
        results[a]["paired_vs_flat"]=[{"wins":int((v&~b).sum()),"losses":int((~v&b).sum())}
                                     for v,b in zip(vs,vectors["flat"])]
    return {"seed":seed,"partitions":meta,"arms":results,"elapsed_seconds":time.monotonic()-start}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out",required=True)
    a=p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    runs=[run(s) for s in SEEDS]
    def acc(r,arm,k): return r["arms"][arm]["correct"][k]/r["partitions"][k+1]["rows"]
    summary={}
    for arm in ARMS:
        summary[arm]={"mean_accuracy":[sum(acc(r,arm,k) for r in runs)/len(runs) for k in range(3)],
                      "per_seed_held":[acc(r,arm,1) for r in runs],
                      "parameters":runs[0]["arms"][arm]["parameters"],
                      "total_train_seconds":sum(r["arms"][arm]["seconds"] for r in runs)}
    # Require held-composition gain in every seed and no material drop on
    # seen compositions or range-shift. Extra supervision comparison uses
    # the equally supervised flat arm; shared vs unshared isolates reuse.
    gates={}
    for arm,base in (("shared","flat"),("shared_process","flat_process"),("shared","unshared")):
        diff=[[acc(r,arm,k)-acc(r,base,k) for k in range(3)] for r in runs]
        gates[arm+"_vs_"+base]={"per_seed_deltas":diff,"pass":all(d[1]>=.03 and d[0]>=-.02 and d[2]>=-.02 for d in diff)}
    out={"schema":"vincent.synthetic.compositional_cpu.v1","runs":runs,"summary":summary,"gates":gates,
         "seen_pairs":SEEN,"held_pairs":HELD,"metric_order":["seen_composition","held_composition","held_range_shift"],
         "production_acceptance":False}
    with open(a.out,"x") as f: json.dump(out,f,indent=2,allow_nan=False)
    print("CPU_COMPOSITION_RESULT",json.dumps(out,allow_nan=False))

if __name__=="__main__":
    main()
