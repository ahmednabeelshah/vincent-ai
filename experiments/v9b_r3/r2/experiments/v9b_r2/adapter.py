"""Budget-identical cached-feature residual probes. Only down/up arrays change."""
import numpy as np
from gates import require

ARMS=("selective","gold_only","all_traces","shuffled","scratch","kd_only")
POSITIVE_ARMS=ARMS+("trace_match",)
SEEDS=(127,131,137)
STEPS=64
RANK=8
BATCH=64

def softmax(z):
    require(np.isfinite(z).all(),"nonfinite logits")
    z=np.exp(z-z.max(axis=1,keepdims=True))
    return z/z.sum(axis=1,keepdims=True)

def init(width,seed,rank=RANK):
    rng=np.random.default_rng(seed)
    return [rng.normal(size=(width,rank))/np.sqrt(width),np.zeros((rank,width))]

def residual(h,params,enabled=True,scratch=False):
    if not enabled:
        return h
    a,b=params
    return (0. if scratch else h)+np.tanh(h@a)@b

def objective(params,h,W,target,weights,scratch=False):
    a,b=params
    hidden=np.tanh(h@a)
    logits=((0. if scratch else h)+hidden@b)@W
    prob=softmax(logits)
    # -target log p is KL plus a parameter-independent teacher entropy.
    loss=-(target*np.log(np.maximum(prob,1e-300))).sum(axis=1)@weights
    dy=((prob-target)*weights[:,None])@W.T
    da=h.T@((dy@b.T)*(1.-hidden**2))
    db=hidden.T@dy
    return loss,[da,db]

def fit(h,W,y,role,eligible,teacher,arm,seed,guard=lambda:None,steps=STEPS):
    """role 0 direct, 1 verified trace, 2 independently correct replay.
    Teacher logits or None (verified sequence-level labels). Same-vocabulary only.
    eligibility is decided solely from training examples before adapter fitting.
    """
    require(arm in (POSITIVE_ARMS if teacher is not None else ARMS) and h.ndim==W.ndim==2 and h.shape[1]==W.shape[0] and
            len(h)==len(y)==len(role)==len(eligible) and role.shape==eligible.shape==y.shape==(len(h),)
            and h.dtype.kind=="f" and W.dtype.kind=="f" and y.dtype.kind in "iu" and eligible.dtype==bool and set(role)=={0,1,2}
            and (y>=0).all() and (y<W.shape[1]).all() and np.isfinite(h).all() and np.isfinite(W).all(),
            "training contract")
    require(teacher is None or (teacher.shape==(len(y),W.shape[1]) and np.isfinite(teacher).all()),
            "teacher shape")
    direct,trace,replay=[np.flatnonzero(role==i) for i in range(3)]
    require(eligible[trace].any(),"no verified auxiliary sequence")
    rng=np.random.default_rng(seed+70)
    x=h.copy()
    # Within-role derangement. Keep verified replay intact for every arm.
    if arm=="shuffled":
        for ids in (direct,trace):
            require(len(ids)>1,"derangement")
            order=rng.permutation(ids)
            x[order]=h[np.roll(order,1)]
    parent=h@W
    require((parent[replay].argmax(1)==y[replay]).all(),"incorrect replay")
    kd=np.zeros(len(y),dtype=bool)
    if teacher is not None:
        kd=(role==0)&eligible&(teacher.argmax(1)==y)&(softmax(teacher)[np.arange(len(y)),y]>
                                                        softmax(parent)[np.arange(len(y)),y]+.02)
        require(kd.sum()>=8,"insufficient token transfer evidence")
    rng=np.random.default_rng(seed+89)
    params=init(h.shape[1],seed)
    m=[np.zeros_like(k) for k in params]; v=[np.zeros_like(k) for k in params]
    losses=[]; counts=[0,0,0]; selected_tokens=0; kd_seen=0
    alternate=np.random.default_rng(seed+149)
    for step in range(1,steps+1):
        guard()
        ix=np.concatenate([rng.choice(ids,n) for ids,n in zip([direct,trace,replay],[32,16,16])])
        if arm=="gold_only":
            ix[32:48]=alternate.choice(direct,16)
        target=np.zeros((BATCH,W.shape[1]),dtype=h.dtype)
        target[np.arange(BATCH),y[ix]]=1
        valid=eligible[ix]
        mask=kd[ix]
        # Every arm computes the same teacher cache and replay targets.
        q=softmax((parent if teacher is None else teacher)[ix])
        mix=.35 if arm in ("selective","shuffled") else 1. if arm=="kd_only" else 0.
        target[mask]=(1-mix)*target[mask]+mix*q[mask]
        target[48:]=softmax(parent[ix[48:]])
        weights=np.full(BATCH,1./32)
        weights[32:48]=.5/16
        weights[48:]=1./16
        if arm not in ("all_traces","gold_only"):
            weights[32:48]*=valid[32:48]
        if arm=="kd_only":
            weights[:32]*=mask[:32]
        selected_tokens+=int(np.count_nonzero(weights[32:48])) if arm!="gold_only" else 0
        kd_seen+=int(mask[:32].sum()) if mix else 0
        counts=[c+n for c,n in zip(counts,((48,0,16) if arm=="gold_only" else (32,16,16)))]
        loss,grads=objective(params,x[ix],W,target,weights,arm=="scratch")
        norm=np.sqrt(sum(np.sum(g*g) for g in grads))
        require(np.isfinite(loss+norm),"unstable update")
        for j,g in enumerate(grads):
            g=g/max(1.,norm)
            m[j]=.9*m[j]+.1*g; v[j]=.999*v[j]+.001*g*g
            params[j]-=.005*(m[j]/(1-.9**step))/(np.sqrt(v[j]/(1-.999**step))+1e-8)
        losses.append(float(loss))
    require(not (teacher is not None and arm in ("selective","kd_only","shuffled") and kd_seen==0),"empty KD budget")
    require(all(np.isfinite(p).all() for p in params) and any(np.any(p) for p in params[1:]),"no update")
    return params,dict(trainable=sum(p.size for p in params),updates=steps,token_slots=counts,
                       active_trace_slots=selected_tokens,kd_slots=kd_seen,
                       first=losses[0],last=losses[-1],scratch=arm=="scratch")
