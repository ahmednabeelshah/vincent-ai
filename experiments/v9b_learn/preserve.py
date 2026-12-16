"""Hold the binding layers constant using existing parameters only."""
import copy, json, random, sys, time
from pathlib import Path
import torch
from experiments.v9b_next.common import cpu,check,digest
from .tasks import panel,SEEDS,sample
from .native import fingerprint,fixture,score
from .binding import step,source,checkpoint,restore
from .match import parent
from .skills import STEPS,loss_terms,identity,eligible

def key(seed,index):
    return digest([identity(seed,'replay'),index,source(('preserve.py',))])

def select(m,index):
    check(index in (0,2),'location')
    m.requires_grad_(False)
    m.layers[index].requires_grad_(True)
    m.final_norm.requires_grad_(True)
    m.lm_head.requires_grad_(True)
    return [p for p in m.parameters() if p.requires_grad]

def study(t,seed,index,root):
    rng=random.Random(seed+30)
    m=copy.deepcopy(t).train()
    params=select(m,index)
    opt=torch.optim.AdamW(params,lr=.0025,foreach=True)
    start=time.monotonic()
    losses=[]
    for i in range(STEPS):
        rows=rng.sample(panel('primitive'),24)+rng.sample(panel('lookup'),8)
        opt.zero_grad(set_to_none=True)
        ce,_,kl,_,_=loss_terms(m,t,rows)
        loss=ce+4.*kl
        losses.append(float(loss.detach()))
        step(m,opt,loss)
    frozen=[p for (k,p) in m.named_parameters() if not p.requires_grad]
    base=dict(t.named_parameters())
    check(all(torch.equal(p,base[k]) for k,p in m.named_parameters() if not p.requires_grad),'frozen drift')
    fit=score(m,sample('primitive',groups=4))
    novel=score(m,sample('single',groups=4))
    retained=score(m,panel('names'))
    print(seed,index,fit['correct'],novel['correct'],novel['pairs'],retained['correct'],flush=True)
    return dict(fit=fit,novel=novel,retained=retained,index=index,trace=digest(losses),
                trainable=sum(p.numel() for p in params),fixed=sum(p.numel() for p in frozen),
                seconds=time.monotonic()-start,
                checkpoint=checkpoint(root/f'protect-{seed}-{index}.pt',m,key(seed,index)))

def protected(seed,root):
    for s in SEEDS:
        result=json.loads((root/f'protect-{s}.json').read_text())['last']
        check(eligible(result) and result['checkpoint']['identity']==key(s,2),'protected parent')
    receipt=json.loads((root/f'protect-{seed}.json').read_text())['last']['checkpoint']
    return restore(root/f'protect-{seed}-2.pt',fixture(seed),receipt,key(seed,2))

if __name__=='__main__':
    cpu()
    seed,root=int(sys.argv[1]),Path(sys.argv[2])
    check(seed in SEEDS,'seed')
    t=parent(seed,root).eval().requires_grad_(False)
    before=fingerprint(t)
    data=dict(last=study(t,seed,2,root),first=study(t,seed,0,root))
    check(before==fingerprint(t),'teacher drift')
    with (root/f'protect-{seed}.json').open('x') as f:
        json.dump(data,f,sort_keys=True,allow_nan=False)
