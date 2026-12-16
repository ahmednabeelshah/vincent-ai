"""Rehearse the binding relation while fitting new single-step tasks."""
import copy,json,random,sys,time
from pathlib import Path
import torch
import torch.nn.functional as F
from experiments.v9b_next.common import cpu,check,digest
from vincent.neural_fusion.v9_retention import distill
from .tasks import SEEDS,panel,sample
from .native import forward,batch,fixture,score,fingerprint
from .binding import step,source,checkpoint,restore
from .ground import bind_loss
from .match import parent,cross_loss
from .skills import STEPS,identity,eligible

MODES=('cross','rate','shuffle')

def key(seed,mode):
    return digest([identity(seed,'replay'),mode,source(('anchor.py',))])

def optimizer(m,lr=.0025):
    slow=list(m.layers[:2].parameters())
    ids=set(map(id,slow))
    fast=[p for p in m.parameters() if id(p) not in ids]
    return torch.optim.AdamW([dict(params=slow,lr=.1*lr),dict(params=fast,lr=lr)],foreach=True)

def keep(m,states,x,rows,ids,mode):
    a=bind_loss(m,states,rows,ids,'aligned')
    b=cross_loss(m,states[0],x,ids,'shuffle' if mode=='shuffle' else 'cross')
    return (a+.5*b)*(0. if mode=='rate' else 1.)

def run(t,seed,mode,root):
    check(mode in MODES,'mode')
    rng=random.Random(seed+30)
    other=random.Random(seed+50)
    m=copy.deepcopy(t).requires_grad_(True).train()
    opt=optimizer(m)
    start=time.monotonic()
    losses=[]
    for i in range(STEPS):
        rows=rng.sample(panel('primitive'),24)+rng.sample(panel('lookup'),8)
        opt.zero_grad(set_to_none=True)
        x,y=batch(rows)
        o=forward(m,x,y)
        with torch.no_grad():
            teacher=t(x)['logits']
        kl=distill(o['logits'][24:],teacher[24:],y[24:])
        last=F.cross_entropy(o['logits'][:24,8],y[:24,11])
        loss=o['corrected']+.5*last+4.*kl+keep(m,o['states'],x,rows,other.sample(range(32),32),mode)
        losses.append(float(loss.detach()))
        step(m,opt,loss)
    fit=score(m,sample('primitive',groups=4))
    novel=score(m,sample('single',groups=4))
    old=score(m,panel('names'))
    print(seed,mode,fit['correct'],novel['correct'],novel['pairs'],old['correct'],flush=True)
    return dict(fit=fit,novel=novel,retained=old,seconds=time.monotonic()-start,trace=digest(losses),
                checkpoint=checkpoint(root/f'anchor-{seed}-{mode}.pt',m,key(seed,mode)))

def reference(root,seed,mode):
    check(mode in ('cross','rate'),'reference')
    for s in SEEDS:
        r=json.loads((root/f'anchor-{s}.json').read_text())[mode]
        check(eligible(r) and r['checkpoint']['identity']==key(s,mode),'anchor competence')
    receipt=json.loads((root/f'anchor-{seed}.json').read_text())[mode]['checkpoint']
    return restore(root/f'anchor-{seed}-{mode}.pt',fixture(seed),receipt,key(seed,mode))

if __name__=='__main__':
    cpu()
    seed,root=int(sys.argv[1]),Path(sys.argv[2])
    check(seed in SEEDS,'seed')
    t=parent(seed,root).eval().requires_grad_(False)
    before=fingerprint(t)
    data={mode:run(t,seed,mode,root) for mode in MODES}
    check(before==fingerprint(t),'teacher drift')
    with (root/f'anchor-{seed}.json').open('x') as f:
        json.dump(data,f,sort_keys=True,allow_nan=False)
