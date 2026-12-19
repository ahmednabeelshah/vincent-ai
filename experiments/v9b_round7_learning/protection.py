"""Experimental global AdamW displacement constraints for multiple replay domains.
No change to native R6 guard. Reference moments are retained after projection.
"""
import torch

def dot(a,b):
    return sum(float(torch.dot(x.double().flatten(),y.double().flatten())) for x,y in zip(a,b,strict=True))

@torch.no_grad()
def constrain(delta,anchors,cycles=4):
    if not anchors or cycles<1 or any(len(a)!=len(delta) for a in anchors):
        raise ValueError("anchor layout")
    out=[d.clone() for d in delta]
    norms=[dot(a,a) for a in anchors]
    for _ in range(cycles):
        for a,n in zip(anchors,norms):
            d=dot(out,a)
            if d>0 and n>0:
                for x,g in zip(out,a):
                    x.add_(g,alpha=-d/n)
    # Conservative fallback is preferable to claiming a violated constraint.
    if any(dot(out,a)>1e-10 for a in anchors):
        out=[torch.zeros_like(x) for x in out]
    return out

def grads(loss,params):
    return [g.detach().clone() if g is not None else torch.zeros_like(p)
            for p,g in zip(params,torch.autograd.grad(loss,params,allow_unused=True),strict=True)]

def step(model,opt,batches,mode):
    """Same two replay domains and current examples for every arm. Equal row counts.
    The nonlinear arm backtracks against the two training replay losses, not eval.
    """
    if mode not in ("control","pooled","multi","backtrack"): raise ValueError("mode")
    params=list(model.parameters())
    def loss(b):
        x,y=b
        return model(x,labels=y)["loss"]
    opt.zero_grad(set_to_none=True)
    anchors=[grads(loss(b),params) for b in batches[1:]]
    cur=grads(loss(batches[0]),params)
    before=[p.detach().clone() for p in params]
    for p,g,a,b in zip(params,cur,*anchors,strict=True):
        p.grad=(2*g+a+b)/4
    torch.nn.utils.clip_grad_norm_(params,1.,foreach=False,error_if_nonfinite=True)
    opt.step()
    raw=[p.detach()-q for p,q in zip(params,before,strict=True)]
    pooled=[(a+b)/2 for a,b in zip(*anchors,strict=True)]
    delta=raw if mode=="control" else constrain(raw,[pooled] if mode=="pooled" else anchors)
    with torch.no_grad():
        def place(d,f):
            for p,q,x in zip(params,before,d,strict=True):
                p.copy_(q+f*x)
        factor=1.
        if mode=="backtrack":
            place(delta,0.)
            base=[float(loss(b)) for b in batches[1:]]
            for factor in (1.,.5,.25,.125,0.):
                place(delta,factor)
                after=[float(loss(b)) for b in batches[1:]]
                if all(y<=x+1e-7 for x,y in zip(base,after)):
                    break
        else:
            place(delta,1.)
        actual=[p.detach()-q for p,q in zip(params,before,strict=True)]
        violations=sum(dot(actual,a)>1e-10 for a in anchors)
        # Check actual rounded FP32 parameter values, not the mathematical proposal.
        if mode in ("multi","backtrack") and violations:
            place(delta,0.)
            factor=0.
            violations=0
    return dict(conflict=dot(anchors[0],anchors[1])<0,
                current_conflicts=sum(dot(cur,a)<0 for a in anchors),
                raw_violations=sum(dot(raw,a)>1e-10 for a in anchors),
                final_violations=violations,zero=int(factor==0 or all(not x.any() for x in delta)),factor=factor)
