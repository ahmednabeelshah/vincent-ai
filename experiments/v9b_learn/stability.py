"""Fixed consolidation experiment. No checkpoint selection by validation."""
import json,random,sys,time
from pathlib import Path
import torch
import torch.nn.functional as F
from experiments.v9b_next.common import check,cpu,digest
from vincent.neural_fusion.v9_retention import distill
from . import anchor
from .match import parent
from .tasks import SEEDS,panel,sample
from .native import fixture,score,fingerprint,batch,forward
from .binding import checkpoint,restore,step,source
from .skills import eligible

def key(seed,n):
    return digest([anchor.key(seed,'cross'),n,source(('stability.py',))])

def run(t,root,seed,n):
    check(n in (16,24),'mixture')
    prior=json.loads((root/f'anchor-{seed}.json').read_text())['cross']['checkpoint']
    m=restore(root/f'anchor-{seed}-cross.pt',fixture(seed),prior,anchor.key(seed,'cross')).train()
    rng=random.Random(seed+60)
    opt=anchor.optimizer(m,.001)
    t0=time.monotonic()
    trace=[]
    for i in range(256):
        rows=rng.sample(panel('primitive'),n)+rng.sample(panel('lookup'),32-n)
        x,y=batch(rows)
        opt.zero_grad(set_to_none=True)
        o=forward(m,x,y)
        with torch.no_grad():
            target=forward(t,x,y)
        kl=distill(o['logits'][n:],target['logits'][n:],y[n:])
        stable=1-F.cosine_similarity(o['states'][1][:,7],target['states'][1][:,7],dim=-1).mean()
        loss=(o['corrected']+.5*F.cross_entropy(o['logits'][:n,8],y[:n,11])+4*kl+stable+
              anchor.keep(m,o['states'],x,rows,list(range(32)),'cross'))
        trace.append(float(loss.detach()))
        step(m,opt,loss)
    fit=score(m,sample('primitive',groups=4))
    novel=score(m,sample('single',groups=4))
    old=score(m,panel('names'))
    print(seed,n,fit['correct'],novel['correct'],novel['pairs'],old['correct'],flush=True)
    return dict(fit=fit,novel=novel,retained=old,seconds=time.monotonic()-t0,trace=digest(trace),
                checkpoint=checkpoint(root/f'stable-{seed}-{n}.pt',m,key(seed,n)))

def reference(root,seed,n):
    for s in SEEDS:
        r=json.loads((root/f'stable-{s}.json').read_text())[str(n)]
        check(eligible(r) and r['checkpoint']['identity']==key(s,n),'consolidation gate')
    rec=json.loads((root/f'stable-{seed}.json').read_text())[str(n)]['checkpoint']
    return restore(root/f'stable-{seed}-{n}.pt',fixture(seed),rec,key(seed,n))

if __name__=='__main__':
    cpu()
    seed,root=int(sys.argv[1]),Path(sys.argv[2])
    check(seed in SEEDS,'seed')
    t=parent(seed,root).eval().requires_grad_(False)
    before=fingerprint(t)
    data={str(n):run(t,root,seed,n) for n in (16,24)}
    check(before==fingerprint(t),'teacher drift')
    with (root/f'stable-{seed}.json').open('x') as f:
        json.dump(data,f,sort_keys=True,allow_nan=False)
