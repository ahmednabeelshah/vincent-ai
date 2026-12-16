"""Development-only optimization comparison. Native layers, disjoint token streams."""
import json
import time
from pathlib import Path
import sys
from .resources import enter, memory, require

CASES=(('full','ram'),('rotate','ram'),('thaw','ram'),('blocks','ram'),('full','sgd'))
SEEDS=(47,53,59)


def data(seed):
    from .workload import stress
    # Fixed cyclic process. Exclude overlaps by entire (start, increment) identity.
    import torch
    x,y=(torch.cat(parts) for parts in zip(*(stress(64,24,1800+4*seed+i) for i in range(4))))
    rows=list(dict.fromkeys(tuple(v) for v in x.tolist()))
    selected=[x.tolist().index(list(k)) for k in rows[:64]]
    require(len(selected)==64,'distinct sequences')
    return (x[selected[:48]],y[selected[:48]]),(x[selected[48:]],y[selected[48:]])


def probe(m,groups,x,y):
    """Recompute a deferred group's gradient at fixed data and successive model states."""
    import torch
    values=dict(m.named_parameters())
    leaves=[values[n] for n in groups[-1]]
    prior=[p.requires_grad for p in leaves]
    for p in leaves:
        p.requires_grad_(True)
    try:
        loss=m(x,labels=y)['loss']
        g=torch.autograd.grad(loss,leaves)
        return torch.cat([v.reshape(-1) for v in g])
    finally:
        for p,flag in zip(leaves,prior):
            p.requires_grad_(flag)


def run(seed,schedule,storage,steps=24):
    from .workload import fixture,tensors,digest
    from .train import Policy,Trainer
    import torch
    (x,y),(dev,labels)=data(seed)
    def evaluate():
        with torch.inference_mode():
            res=m(dev,labels=labels)
            selected=labels[:,1:]!=-100
            accuracy=(res['logits'][:,:-1].argmax(-1)[selected]==labels[:,1:][selected]).sum()
            return dict(ce=float(res['ce_loss']),hits=int(accuracy),supervised=int(selected.sum()))
    m,_=fixture(.06,seed)
    start=tensors(m.state_dict().items())
    frozen=tensors(m.named_buffers())
    batches=[list(range(4*(i%12),4*(i%12)+4)) for i in range(steps)]
    initial=evaluate()
    policy=Policy('native',schedule=schedule,optimizer=storage,lr=.0003,micro=4)
    drift=[]
    losses=[]
    changes=set()
    nonzero=set()
    duration=0
    first=None
    with Trainer(m,policy) as trainer:
        if schedule in ('blocks','rotate'):
            first=probe(m,trainer.groups,x[:4],y[:4])
        for i,ix in enumerate(batches):
            # Keep the same exposure order across all policies, including the repeats.
            out=trainer.update(x[ix],y[ix],audit=i<len(trainer.groups))
            duration+=out['seconds']
            losses.append(out['loss'])
            changes.update(out.get('changed',[]))
            nonzero.update(out.get('nonzero',[]))
            if first is not None and i+1<len(trainer.groups):
                fresh=probe(m,trainer.groups,x[:4],y[:4])
                drift.append(dict(after=i+1,cosine=float(torch.nn.functional.cosine_similarity(first,fresh,dim=0)),
                                  relative=float((fresh-first).norm()/fresh.norm().clamp_min(1e-12))))
        counts=trainer.opt.count
        require(set(counts)==set(trainer.params) and frozen==tensors(m.named_buffers()),'incomplete coverage')
        result=dict(seed=seed,case=schedule+'_'+storage,steps=steps,rows=4*steps,stream=digest([x.tolist(),batches]),
                    start=start,initial=initial,heldout=evaluate(),losses=losses,
                    first_cycle_changed=len(changes),first_cycle_nonzero=len(nonzero),
                    tensors=len(counts),min_updates=min(counts.values()),max_updates=max(counts.values()),
                    forward_stale_gradients=0,stale_if_reused=drift,total_tensor_updates=sum(counts.values()),
                    optimizer_bytes=trainer.opt.resident,training_seconds_including_audit=duration)
    return result


if __name__=='__main__':
    env=enter(1)
    path=Path(sys.argv[1])
    require(not path.exists(),'new receipt')
    trials=[]
    for seed in SEEDS:
        items=[run(seed,*case) for case in CASES]
        require(len({(r['start'],r['stream']) for r in items})==1,'mismatched trials')
        trials.extend(items)
        print(seed,[(r['case'],round(r['heldout']['ce'],4),r['first_cycle_changed']) for r in items],flush=True)
    with path.open('x') as f:
        json.dump(dict(env=env,source='scaled synthetic VincentNativeLM',scale=.06,
                       trials=trials,memory=memory()),f,indent=1,allow_nan=False)
