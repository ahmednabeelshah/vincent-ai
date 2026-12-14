"""Five-track CPU research. Real expert blocks are bounded, not full LLMs.
No private checkpoints, hosted inference, or production promotion.
"""
import argparse, copy, hashlib, itertools, json, math, random, sys, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import torch
from torch import nn
from torch.nn import functional as F
from intelligence_parallel_batch import evidence, counts
import intelligence_first_cpu_composition as comp

def digest(t):
    return hashlib.sha256(bytes(t.detach().contiguous().view(torch.uint8).reshape(-1).tolist())).hexdigest()

def emit(path,result):
    path.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print("NEXT_BATCH_RESULT",json.dumps(result,allow_nan=False))

def acquire(native,prior_path):
    sys.path.insert(0,str(native))
    from vincent.neural_fusion.all_peer_expansion import retained, verified_prior, load_m2, M2, GLM_HASHES
    from vincent.neural_fusion.real_glm_expansion import load_new_expert
    old,names=evidence(native)
    expected={(e["repo"],e["revision"]):e["source_hashes"] for e in old["report"]["source_evidence"]
              if e.get("kind")=="swiglu_expert" and e.get("source_hashes")}
    rows=retained()
    p=verified_prior(prior_path)
    fam=next(f for f in p["families"] if f["layer"]==61 and f["expert"]==1 and {s["repo"] for s in f["sources"]}==M2)
    by={s["repo"]:s for s in fam["sources"]}
    ids=sorted(GLM_HASHES)+sorted(M2)
    def one(repo):
        if repo in GLM_HASHES:
            s,w,r=load_new_expert(repo)
        else:
            ss,ww,rr=load_m2(rows[repo],by[repo])
            s=ss[0]; w=ww[(repo,s["block_id"])]; r=rr[0]
        assert r["source_hashes"]==expected[(repo,r["revision"])]
        # Restrict input/output to a fixed 12-dimensional subspace. Project
        # large gate/up/down tensors once; subsequent trainable maps are small.
        gen=torch.Generator().manual_seed(791)
        h=w["gate_proj.weight"].shape[1]
        q=torch.linalg.qr(torch.randn(h,12,generator=gen),mode="reduced")[0]
        g=w["gate_proj.weight"]@q; u=w["up_proj.weight"]@q; d=q.T@w["down_proj.weight"]
        # Normalize each projected matrix by its RMS to avoid source scale
        # collapse; this is a transformed feature probe, not native parity.
        mats=tuple(t/t.square().mean().sqrt().clamp_min(1e-8) for t in (g,u,d))
        assert all(torch.isfinite(t).all() for t in mats)
        return repo,mats,r
    with ThreadPoolExecutor(max_workers=2) as pool:
        acquired=list(pool.map(one,ids))
    return acquired

class Stage(nn.Module):
    def __init__(self,mats,kind,seed):
        super().__init__()
        torch.manual_seed(seed)
        self.kind=kind
        self.a=nn.Linear(12,12); self.b=nn.Linear(12,12)
        self.gain=nn.Parameter(torch.tensor(.1))
        if mats is not None:
            g,u,d=mats
            if kind=="scrambled":
                gen=torch.Generator().manual_seed(seed+9)
                u=u[torch.randperm(len(u),generator=gen)]
            for name,t in zip(("g","u","d"),(g,u,d)):
                self.register_buffer(name,t)
    def forward(self,x):
        z=self.a(x)
        if self.kind=="identity":
            y=F.silu(z)
        else:
            y=(F.silu(z@self.g.T/math.sqrt(12))*(z@self.u.T/math.sqrt(12)))@self.d.T/math.sqrt(self.g.shape[0])
            y=F.layer_norm(y,(12,))
        return x+self.gain*self.b(y)

class Chain(nn.Module):
    def __init__(self,bank,kind,seed):
        super().__init__()
        self.stages=nn.ModuleList(Stage(m,kind,seed+i) for i,m in enumerate(bank))
        torch.manual_seed(seed+100)
        self.head=nn.Linear(12,3)
    def forward(self,x):
        for s in self.stages: x=s(x)
        return self.head(x)

def real_tracks(native,prior):
    start=time.monotonic()
    loaded=acquire(native,prior)
    bank=[v[1] for v in loaded]
    # Same tensors reused across all depths, seeds and controls.
    frozen=[[digest(t) for t in b] for b in bank]
    comp.HELD=((0,1),(1,0),(2,3),(3,2))
    comp.SEEN=tuple(p for p in itertools.product(range(4),repeat=2) if p not in comp.HELD)
    runs=[]
    for seed in (41,42,43):
        parts,meta=comp.split(seed)
        x,y,_=parts[0]
        gen=torch.Generator().manual_seed(seed+1)
        batches=[torch.randint(len(y),(32,),generator=gen) for _ in range(240)]
        arms={}
        for depth in (2,3,5):
            for kind in ("real","scrambled","identity"):
                m=Chain(bank[:depth],kind,seed+200)
                opt=torch.optim.AdamW(m.parameters(),lr=.005)
                t=time.monotonic()
                for ids in batches:
                    logits=m(x[ids])
                    loss=F.cross_entropy(logits,y[ids])
                    opt.zero_grad(set_to_none=True);loss.backward()
                    nn.utils.clip_grad_norm_(m.parameters(),2);opt.step()
                with torch.no_grad():
                    correct=[int((m(a).argmax(-1)==b).sum()) for a,b,_ in parts[1:]]
                    grad=[float(s.a.weight.grad.norm()) for s in m.stages]
                    gains=[float(s.gain) for s in m.stages]
                arms[f"{depth}_{kind}"]={"correct":correct,"trainable":counts(m),"seconds":time.monotonic()-t,"bridge_grad_norm":grad,"gains":gains}
            assert len({arms[f"{depth}_{k}"]["trainable"] for k in ("real","scrambled","identity")})==1
        runs.append({"seed":seed,"partitions":meta,"arms":arms})
    assert frozen==[[digest(t) for t in b] for b in bank]
    def acc(r,key,i): return r["arms"][key]["correct"][i]/r["partitions"][i+1]["rows"]
    summary={k:[sum(acc(r,k,i) for r in runs)/len(runs) for i in range(3)] for k in runs[0]["arms"]}
    gates={}
    for depth in (2,3,5):
        real=f"{depth}_real"
        gates[str(depth)]={"pass":all(acc(r,real,1)-acc(r,f"{depth}_{c}",1)>=.03 and acc(r,real,2)-acc(r,f"{depth}_{c}",2)>=-.02 and acc(r,real,0)-acc(r,f"{depth}_{c}",0)>=-.02 for r in runs for c in ("identity","scrambled"))}
    return {"scope":"five sampled real expert cores, fixed subspace and trainable stage-specific maps, synthetic task; no native language transfer",
            "source_records":[r for _,_,r in loaded],"source_elements":sum(r["decoded_elements"] for _,_,r in loaded),
            "source_bytes":sum(r["source_bytes"] for _,_,r in loaded),"projected_frozen_unchanged":True,
            "depth_order":[repo for repo,_,_ in loaded],"runs":runs,"summary":summary,"gates":gates,
            "metric_order":["seen","held_composition","shift"],"elapsed":time.monotonic()-start}

# Generated wording with independently held-out templates and synonyms.
DOMAINS=("arithmetic","logic","coding","finance","science","regulatory")
WORDS=(
    (("add","multiply","divide"),("sum","product","quotient")),
    (("deduce","infer","contradiction"),("entailment","syllogism","consistency")),
    (("debug","function","loop"),("trace","recursion","algorithm")),
    (("margin","funding","profit"),("collateral","leverage","return")),
    (("experiment","molecule","hypothesis"),("assay","reaction","mechanism")),
    (("submission","compliance","approval"),("authorization","dossier","guideline")),
)
def route_data(test):
    # Held synonyms unseen in training, but paired with shared anchor terms.
    templates=("please {} the {} problem","explain {} for {}","help with {} in {}") if not test else ("how would you {} this {} question","I need a {} analysis about {}")
    rows=[]
    for i,name in enumerate(DOMAINS):
        for word in WORDS[i][int(test)]:
            for fmt in templates:
                for suffix in ("carefully","with evidence","briefly","step by step"):
                    rows.append((fmt.format(word,name)+" "+suffix,i))
    return rows
def routing():
    train=route_data(False);test=route_data(True)
    # No explicit route identifiers, but domain-name anchors are deliberately
    # present; a stricter implicit-intent panel removes those anchors.
    implicit=[(s.replace(DOMAINS[y],"this topic"),y) for s,y in test]
    ood=["write a birthday poem","find a restaurant nearby","play a song","what is the weather","tell me a joke","draw a cat"]
    def feats(s):
        v=torch.zeros(512)
        text=" "+s.lower()+" "
        for n in (2,3,4):
            for i in range(len(text)-n+1):
                k=int.from_bytes(hashlib.sha256(text[i:i+n].encode()).digest()[:4],"little")%512
                v[k]+=1
        return F.normalize(v,dim=0)
    def encode(rows):return torch.stack([feats(s) for s,y in rows]),torch.tensor([y for s,y in rows])
    x,y=encode(train);hx,hy=encode(test);ix,iy=encode(implicit)
    torch.manual_seed(701)
    m=nn.Linear(512,6);opt=torch.optim.AdamW(m.parameters(),lr=.03)
    for _ in range(150):
        loss=F.cross_entropy(m(x),y);opt.zero_grad(set_to_none=True);loss.backward();opt.step()
    def score(x,y):
        p=m(x).softmax(-1);conf,pred=p.max(-1);accept=conf>=.8
        return {"total":len(y),"correct":int((pred==y).sum()),"accepted":int(accept.sum()),"wrong_accepted":int(((pred!=y)&accept).sum())}
    with torch.no_grad():
        return {"scope":"six synthetic text intent classes; not 27 model specialization labels",
                "anchored":score(hx,hy),"implicit_unseen_synonym":score(ix,iy),
                "ood_total":len(ood),"ood_accepted":int((m(torch.stack([feats(s) for s in ood])).softmax(-1).max(-1).values>=.8).sum()),
                "threshold":.8,"train_rows":len(train)}

def quality():
    # New Boolean compositional task, independent of previous arithmetic task.
    # Two operators with stage-specific neural weights vs shared and matched flat.
    truth=lambda op,a,b: (a&b,a|b,a^b,1-(a&b))[op]
    held={(0,2),(2,0),(1,3),(3,1)}
    data=[]
    for a,b,c,o,p in itertools.product(range(2),range(2),range(2),range(4),range(4)):
        data.append((a,b,c,o,p,truth(p,truth(o,a,b),c)))
    def encode(rows):
        return torch.tensor([[a,b,c]+[float(o==i) for i in range(4)]+[float(p==i) for i in range(4)] for a,b,c,o,p,y in rows],dtype=torch.float32),torch.tensor([r[-1] for r in rows])
    tr=encode([r for r in data if r[3:5] not in held]);te=encode([r for r in data if r[3:5] in held])
    class Net(nn.Module):
        def __init__(self,kind):
            super().__init__();self.kind=kind
            if kind=="flat":self.flat=nn.Sequential(nn.Linear(11,24),nn.Tanh(),nn.Linear(24,24),nn.Tanh(),nn.Linear(24,2))
            else:
                self.first=nn.Sequential(nn.Linear(6,16),nn.Tanh(),nn.Linear(16,1))
                self.second=copy.deepcopy(self.first) if kind=="unshared" else self.first
                self.head=nn.Linear(1,2)
        def forward(self,x):
            if self.kind=="flat":return self.flat(x)
            mid=self.first(torch.cat((x[:,:2],x[:,3:7]),-1))
            end=self.second(torch.cat((mid,x[:,2:3],x[:,7:11]),-1))
            return self.head(end)
    out=[]
    for seed in (61,62,63,64,65):
        row={}
        for k in ("flat","shared","unshared"):
            torch.manual_seed(seed);m=Net(k);opt=torch.optim.AdamW(m.parameters(),lr=.01)
            for _ in range(400):
                loss=F.cross_entropy(m(tr[0]),tr[1]);opt.zero_grad(set_to_none=True);loss.backward();opt.step()
            with torch.no_grad():row[k]={"train_correct":int((m(tr[0]).argmax(-1)==tr[1]).sum()),"held_correct":int((m(te[0]).argmax(-1)==te[1]).sum()),"parameters":counts(m)}
        out.append(row)
    return {"scope":"exhaustive toy Boolean composition, no frontier scores","train_total":len(tr[1]),"held_total":len(te[1]),"runs":out,
            "held_mean":{k:sum(r[k]["held_correct"] for r in out)/(len(out)*len(te[1])) for k in out[0]}}

def scale(native):
    a,names=evidence(native)
    # Synthetic sparse chain execution with real registry identities only.
    # Each of 27 distinct operators has its own parameters; all registered
    # identities retained. Ordered paths and inactive gradients tested.
    torch.manual_seed(810)
    bank=nn.ModuleList(nn.Linear(8,8,bias=False) for _ in names)
    x=torch.randn(1,8);checks={}
    for depth in (2,3,5,27):
        path=list(range(depth));bank.zero_grad(set_to_none=True)
        z=x
        for i in path:z=bank[i](z)
        z.square().mean().backward()
        active=[i for i,b in enumerate(bank) if b.weight.grad is not None and b.weight.grad.abs().sum()>0]
        inactive=[i for i,b in enumerate(bank) if b.weight.grad is None]
        assert active==path and inactive==list(range(depth,27))
        import io
        buf=io.BytesIO();torch.save(bank.state_dict(),buf);buf.seek(0)
        clone=nn.ModuleList(nn.Linear(8,8,bias=False) for _ in names)
        clone.load_state_dict(torch.load(buf,weights_only=True))
        with torch.no_grad():
            restored=x
            for i in path:restored=clone[i](restored)
            assert torch.equal(z.detach(),restored)
        checks[str(depth)]={"active_gradients":len(active),"inactive":len(inactive),"exact_reload":True}
    return {"scope":"synthetic sparse path mechanics, existing real registry only","source_identities":len(names),
            "prior_real_blocks":a["report"]["blocks_verified"],"checks":checks,"all_27_real_weight_training":False}
def main():
    p=argparse.ArgumentParser();p.add_argument("--mode",choices=["real_tracks","routing","quality","scale"],required=True)
    p.add_argument("--native",type=Path,required=True);p.add_argument("--prior",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    f={"real_tracks":lambda:real_tracks(a.native,a.prior),"routing":routing,"quality":quality,"scale":lambda:scale(a.native)}
    emit(a.out,{"mode":a.mode,"production_acceptance":False,"result":f[a.mode]()})
if __name__=="__main__":main()
