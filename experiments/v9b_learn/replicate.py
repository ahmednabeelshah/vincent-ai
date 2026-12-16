"""New six-name validation of the within-batch address objective. No hyperparameter search."""
from itertools import product
from pathlib import Path
import json,random,sys,time
import torch
from experiments.v9b_next.common import cpu,check,digest
from experiments.v9b_next.panels import excluded
from .tasks import Row
from .native import fixture,forward,batch,score,generate,ZERO,END,fingerprint
from .binding import STEPS,step
from .ground import bind_loss
from .match import MODES,cross_loss
from evaluation import block_overlap

FRESH=(307,311,313)

def rows(train):
    keys='GHJKLM'
    return tuple(Row('repeat' if train else 'novel','lookup',a+b,s,z,'',v)
                 for a,b in product(keys,repeat=2)
                 if a!=b and ((a in 'GHJ')!=(b in 'GHJ'))==train
                 for s,z,v in product(range(2),range(4),range(4)))

@torch.inference_mode()
def causal(m,held,layer,pos,self_donor):
    # Two query directions side by side on each fixed context.
    items=[]
    by_prompt={r.prompt:r for r in held}
    for r in held:
        if r.side or r.value==r.distractor:
            continue
        items.extend([r,by_prompt[r.prompt[:5]+r.keys[1]]])
    def swap(mod,args,ret):
        states=ret[0].clone()
        indices=torch.arange(len(states))
        if not self_donor:
            indices=indices^1
        states[:,pos]=ret[0][indices,pos]
        return states,*ret[1:]
    hook=m.layers[layer].register_forward_hook(swap)
    try:
        out=generate(m,items,size=96)
    finally:
        hook.remove()
    return dict(n=len(items),own=sum(g==[r.answer+ZERO,END] for g,r in zip(out,items)),
                donor=sum(g==[r.distractor+ZERO,END] for g,r in zip(out,items)),hash=digest(out))

def run(seed,mode,a,b):
    m=fixture(seed)
    initial=fingerprint(m)
    rng=random.Random(seed)
    perm=random.Random(500+seed)
    opt=torch.optim.AdamW(m.parameters(),lr=.004,foreach=True)
    t=time.monotonic()
    for _ in range(STEPS):
        group=rng.sample(a,32)
        ids=perm.sample(range(32),32)
        opt.zero_grad(set_to_none=True)
        x,y=batch(group)
        o=forward(m,x,y)
        loss=o['corrected']+bind_loss(m,o['states'],group,ids,'aligned')
        loss=loss+.5*cross_loss(m,o['states'][0],x,ids,mode)
        step(m,opt,loss)
    fit,novel=score(m,a),score(m,b)
    print(seed,mode,fit['correct'],novel['correct'],novel['pairs'],flush=True)
    state=fingerprint(m)
    probes={name:causal(m,b,1,p,self_donor) for name,p,self_donor in
            [('self',7,True),('swap',7,False),('earlier',6,False)]}
    check(probes['self']==probes['earlier'] and state==fingerprint(m),'invalid donor control')
    return dict(fit=fit,novel=novel,initial=initial,final=state,intervention=probes,
                seconds=time.monotonic()-t)

if __name__=='__main__':
    cpu()
    seed,root=int(sys.argv[1]),Path(sys.argv[2])
    check(seed in FRESH,'seed')
    a,b=rows(True),rows(False)
    check(len(a)==576 and len(b)==384 and not {r.keys for r in a}&{r.keys for r in b},'edges')
    block_overlap([r.prompt for r in a+b],excluded())
    data={'before':dict(novel=score(fixture(seed),b)), 'split':digest([r.prompt for r in a+b])}
    for mode in MODES:
        data[mode]=run(seed,mode,a,b)
    check(len({data[m]['initial'] for m in MODES})==1,'initial')
    with (root/f'repeat-{seed}.json').open('x') as f:
        json.dump(data,f,sort_keys=True,allow_nan=False)
