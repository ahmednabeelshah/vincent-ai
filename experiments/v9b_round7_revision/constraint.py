"""Two-anchor analytic half-space projection with positive inward margin.
Transactional moment rollback for exact-zero rejected updates. Experimental only."""
import copy, math
import torch
from experiments.v9b_round7_learning.protection import dot,grads

@torch.no_grad()
def project(raw,anchors):
    if len(anchors)!=2:raise ValueError("two domains")
    # Unit normals permit scale-invariant constraint checks. Positive margin
    # avoids rounded FP32 displacement landing just outside a boundary.
    norms=[math.sqrt(dot(a,a)) for a in anchors]
    radius=math.sqrt(dot(raw,raw))
    if not radius:return [d.clone() for d in raw]
    active=[[x/n for x in a] for a,n in zip(anchors,norms) if n>1e-20]
    if not active:return [d.clone() for d in raw]
    target=-radius*1e-4
    ds=[dot(raw,a) for a in active]
    gram=[[dot(a,b) for b in active] for a in active]
    candidates=[]
    sets=[[]]+[[i] for i in range(len(active))]
    if len(active)==2:sets.append([0,1])
    for ix in sets:
        if not ix:lam=[]
        elif len(ix)==1:lam=[(ds[ix[0]]-target)/gram[ix[0]][ix[0]]]
        else:
            a,b=gram[0];c,d=gram[1];det=a*d-b*c
            if det<=1e-10:continue
            u,v=ds[0]-target,ds[1]-target
            lam=[(d*u-b*v)/det,(a*v-c*u)/det]
        if any(l<0 for l in lam):continue
        if any(ds[j]-sum(l*gram[j][i] for i,l in zip(ix,lam))>target+radius*1e-8 for j in range(len(active))):continue
        cost=sum(l*k*gram[i][j] for i,l in zip(ix,lam) for j,k in zip(ix,lam))
        candidates.append((cost,ix,lam))
    if not candidates:return [torch.zeros_like(x) for x in raw]
    _,ix,lam=min(candidates,key=lambda v:v[0])
    out=[x.clone() for x in raw]
    for i,l in zip(ix,lam):
        for x,a in zip(out,active[i],strict=True):x.add_(a,alpha=-l)
    return out

def step(m,opt,batches,mode,skip=False):
    p=list(m.parameters())
    def loss(b):return m(b[0],labels=b[1])["loss"]
    opt.zero_grad(set_to_none=True)
    anchors=[grads(loss(b),p) for b in batches[1:]]
    cur=grads(loss(batches[0]),p)
    before=[x.detach().clone() for x in p]
    # Snapshot only the candidate and matched skip arms; no zero-step drift.
    state=copy.deepcopy(opt.state_dict()) if mode!="control" else None
    for x,g,a,b in zip(p,cur,*anchors,strict=True):x.grad=(2*g+a+b)/4
    torch.nn.utils.clip_grad_norm_(p,1.,foreach=False,error_if_nonfinite=True)
    opt.step()
    raw=[x.detach()-b for x,b in zip(p,before,strict=True)]
    with torch.no_grad():
        if mode=="project":
            proposed=project(raw,anchors)
            for x,b,d in zip(p,before,proposed,strict=True):x.copy_(b+d)
            actual=[x.detach()-b for x,b in zip(p,before,strict=True)]
            skip=any(dot(actual,a)>1e-10 for a in anchors) or not any(x.any() for x in actual)
        if skip:
            for x,b in zip(p,before,strict=True):x.copy_(b)
            opt.load_state_dict(state)
        actual=[x.detach()-b for x,b in zip(p,before,strict=True)]
    return dict(skipped=int(skip),violations=sum(dot(actual,a)>1e-10 for a in anchors),
                raw_violations=sum(dot(raw,a)>1e-10 for a in anchors),
                raw_norm=math.sqrt(dot(raw,raw)),actual_norm=math.sqrt(dot(actual,actual)),
                old_conflict=int(dot(*anchors)<0),current_conflicts=sum(dot(cur,a)<0 for a in anchors))
