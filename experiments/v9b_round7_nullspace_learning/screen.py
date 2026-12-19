"""Fresh native-topology fixture learning, not private V9B.
Frozen backbone; compare input-subspace protection to equally sized controls.
"""
import os,sys,time,json,random
from experiments.v9b_engine.resources import enter,memory,require
if os.environ.get("GITHUB_ACTIONS")!="true" or os.environ.get("VINCENT_CPU_PROFILE")!="github-public":
    raise PermissionError("public hosted fixture only")
admission=enter(threads=2,limit=4*1024**3)
import torch
from torch import nn
from torch.nn import functional as F
from experiments.v9b_round5.fixture import synthetic
from experiments.v9b_round7_revision.retention import panels
from experiments.v9b_round7_native.screen import batch
from experiments.v9b_round7_learning.retention_screen import score
from experiments.v9b_round7_next.subspace import replay_basis,ReplayNullResidual
from experiments.v9b_engine.workload import tensors

WARM=160
STEPS=80
RANK=8
SEEDS=(801,812,823,834)

class Adapter(nn.Module):
    def __init__(self,parent,basis,mode):
        super().__init__()
        self.parent=parent.eval().requires_grad_(False)
        self.mode=mode
        d=parent.d_model
        if mode=="plain":
            self.down=nn.Linear(d,RANK,bias=False)
            self.up=nn.Linear(RANK,d,bias=False)
            nn.init.zeros_(self.up.weight)
        else:
            self.residual=ReplayNullResidual(basis,d,rank=RANK)
    def delta(self,h):
        if self.mode=="plain":return self.up(self.down(h))
        return self.residual(h)
    def transform(self,h):
        return h+self.delta(h)
    def forward(self,x):
        self.parent.eval()
        with torch.no_grad():h=self.parent(x)["hidden"]
        return {"logits":self.parent.lm_head(self.transform(h))}

def paired(a,b):
    return [dict(n=len(x),correct=sum(y),wins=sum(v and not u for u,v in zip(x,y,strict=True)),
                 losses=sum(u and not v for u,v in zip(x,y,strict=True))) for x,y in zip(a,b,strict=True)]

def run(seed):
    start=time.monotonic()
    def guard():
        if time.monotonic()-start>240:raise TimeoutError("public seed bound")
    m,tok,_=synthetic(seed)
    old,replay,new,qual,tests=panels(tok,seed)
    rng=random.Random(seed+300)
    opt=torch.optim.AdamW(m.parameters(),lr=.003,foreach=False,fused=False)
    for _ in range(WARM):
        guard()
        rows=[rng.choice(pool) for domain in old for pool in domain]
        x,y=batch(tok,rows);m.train();opt.zero_grad(set_to_none=True)
        loss=m(x,labels=y)["loss"];require(torch.isfinite(loss),"warm finite")
        loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.,foreach=False,error_if_nonfinite=True);opt.step()
    q=[score(m,tok,p) for p in qual]
    rec=dict(seed=seed,qualification=[sum(x) for x in q],qualification_n=[len(x) for x in q],arms={})
    if not all(all(x) for x in q):
        rec["status"]="HOLD_PARENT_QUALIFICATION";return rec
    # Deterministically draw 4 training-only anchors per old family from mastered
    # replay, plus independent training draws. No final-panel activation used.
    pools=[[r for r,ok in zip(d,score(m,tok,d),strict=True) if ok] for d in replay]
    rec["replay_mastered"]=[len(p) for p in pools]
    if min(map(len,pools))<8:
        rec["status"]="HOLD_REPLAY";return rec
    anchors=[rng.sample(p,4) for p in pools]
    anchor_rows=anchors[0]+anchors[1]
    # Include every supervised causal position for the 8 anchors, including EOS.
    m.eval().requires_grad_(False)
    x,y=batch(tok,anchor_rows)
    with torch.no_grad():h=m(x)["hidden"]
    mask=y[:,1:].ne(-100)
    protected=h[:,:-1][mask].detach().contiguous()
    rec["protected_positions"]=len(protected)
    try:q=replay_basis(protected,max_rank=64)
    except ValueError:
        rec["status"]="HOLD_SUBSPACE_CAPACITY";return rec
    rec["basis_rank"]=q.shape[1];rec["ambient_dimension"]=q.shape[0]
    # Rank-matched random projector controls the capacity reduction.
    gen=torch.Generator().manual_seed(seed+901)
    random_basis=torch.linalg.qr(torch.randn(q.shape,generator=gen,dtype=torch.float64),mode="reduced").Q
    draws=[rng.sample(new,4)+rng.sample(pools[0],2)+rng.sample(pools[1],2) for _ in range(STEPS)]
    # No model gradients are needed through the frozen backbone. Cache only
    # training-only hidden states at causal supervised positions.
    cached=[]
    with torch.no_grad():
        for rows in draws:
            guard();x,y=batch(tok,rows);hidden=m(x)["hidden"][:,:-1];labels=y[:,1:];mask=labels.ne(-100)
            cached.append((hidden[mask].clone(),labels[mask].clone()))
    base=[score(m,tok,p) for p in tests]
    rec["parent"]=[sum(v) for v in base];rec["n"]=[len(v) for v in base]
    frozen=tensors(m.state_dict().items())
    outputs={}
    x0,_=batch(tok,draws[0])
    with torch.no_grad():base_logits=m(x0)["logits"]
    for mode,basis in (("plain",None),("random",random_basis),("protected",q)):
        guard();torch.manual_seed(seed+600);a=Adapter(m,basis,mode)
        pars=[p for p in a.parameters() if p.requires_grad]
        require(sum(p.numel() for p in pars)==2*m.d_model*RANK,"matched adapter count")
        with torch.no_grad():require(torch.equal(a(x0)["logits"],base_logits),"zero init parity")
        opt=torch.optim.AdamW(pars,lr=.003,foreach=False,fused=False)
        losses=[];tic=time.monotonic()
        for hidden,labels in cached:
            guard();opt.zero_grad(set_to_none=True)
            logits=m.lm_head(a.transform(hidden));loss=F.cross_entropy(logits,labels)
            require(torch.isfinite(loss),"finite adapter loss")
            losses.append(float(loss.detach()));loss.backward()
            require(all(p.grad is not None and torch.isfinite(p.grad).all() for p in pars),"complete adapter gradients")
            torch.nn.utils.clip_grad_norm_(pars,1.,foreach=False,error_if_nonfinite=True);opt.step()
        train_s=time.monotonic()-tic
        with torch.no_grad():
            anchor_delta=float(a.delta(protected).abs().max())
            if mode=="protected":require(anchor_delta<=1e-6,"anchor subspace drift")
        got=[score(a,tok,p) for p in tests]
        anchor_bits=score(a,tok,anchor_rows)
        require(tensors(m.state_dict().items())==frozen,"frozen parent drift")
        outputs[mode]=got
        rec["arms"][mode]=dict(correct=[sum(v) for v in got],vs_parent=paired(base,got),
            vs_plain=paired(outputs["plain"],got),anchor_correct=sum(anchor_bits),
            anchor_residual_max=anchor_delta,parameters=sum(p.numel() for p in pars),
            first_10_ce=sum(losses[:10])/10,last_10_ce=sum(losses[-10:])/10,training_seconds=train_s,
            zero_init_exact=True,parent_unchanged=True)
        if mode=="protected":rec["arms"][mode]["vs_random"]=paired(outputs["random"],got)
    protected_arm=rec["arms"]["protected"]
    # Must gain transfer vs parent and both controls, without a lost retained
    # or composition case. No statistical/general capability claim at this n.
    rec["gate"]=all(all(v[i]["losses"]==0 for i in (0,1,3)) and v[2]["wins"]>v[2]["losses"]
                    for v in (protected_arm["vs_parent"],protected_arm["vs_plain"],protected_arm["vs_random"]))
    rec.update(status="COMPLETE",seconds=time.monotonic()-start)
    return rec

if __name__=="__main__":
    seed=int(sys.argv[1]);require(seed in SEEDS,"predeclared seed")
    t=time.monotonic()
    result=run(seed)
    print("R7_NULL_LEARN "+json.dumps(dict(seed=seed,admission=admission,result=result,
        actual_model=False,promotion_allowed=False,warm_steps=WARM,learning_steps=STEPS,
        seconds=time.monotonic()-t,peak_rss_bytes=memory()["peak_rss"]),sort_keys=True,allow_nan=False),flush=True)
