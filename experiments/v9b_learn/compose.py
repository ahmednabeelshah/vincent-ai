"""Learn ordered operations without teacher forcing any intermediate at inference."""
import copy,json,random,sys,time
from pathlib import Path
import torch
import torch.nn.functional as F
from vincent.neural_fusion.v9_retention import distill
from experiments.v9b_next.common import check,cpu,digest
from . import stability,anchor
from .tasks import SEEDS,panel,sample
from .native import score,batch,forward,ZERO,fingerprint
from .binding import step,source,checkpoint
from .curriculum import Schedule,balance

MODES=('direct','credit','miscredit','mine')

def panels(fold):
    return {'retained':panel('names'),'single':sample('single',groups=4),
            **{k:sample(k,fold,4 if k in ('compose','joint') else 1)
               for k in ('double','compose','joint','deep','seen')}}

def evaluate(m,fold):
    return {k:score(m,r) for k,r in panels(fold).items()}

def objective(m,t,schedule,i,mode,permutation):
    check(mode in MODES,'mode')
    new,old=schedule.sample(i,mode=='mine')
    n=len(new)
    rows=new+old
    x,y=batch(rows)
    out=forward(m,x,y)
    with torch.no_grad():
        target=t(x)['logits']
    kl=distill(out['logits'][n:],target[n:],y[n:])
    # Challenge the first prediction before either answer or next operator is visible.
    prefix=torch.tensor([ZERO+r.trace[1] for r in new])
    indices=permutation.sample(range(n),n)
    if mode=='miscredit':
        prefix=prefix[indices]
    mid=F.cross_entropy(out['logits'][:n,8],prefix)
    answers=y[:n,12]
    check(answers.tolist()==[ZERO+r.answer for r in new],'terminal shift')
    terminal=F.cross_entropy(out['logits'][:n,11],answers,reduction='none')
    schedule.feedback(new,terminal.detach().tolist())
    weight=balance(terminal.mean(),mid,[m.lm_head.weight,m.layers[2].attn.o_proj.weight])
    keep=anchor.keep(m,out['states'],x,rows,list(range(32)),'cross')
    base=out['corrected']+4*kl+keep+.5*F.cross_entropy(out['logits'][:n,9],answers)
    return base+(.5*weight if mode!='direct' else 0.)*mid,weight

def run(t,seed,root,n,fold,mode):
    m=copy.deepcopy(t).requires_grad_(True).train()
    opt=anchor.optimizer(m,.0015)
    schedule=Schedule(seed,fold)
    rng=random.Random(2030+seed)
    trace=[]
    start=time.monotonic()
    for i in range(320):
        opt.zero_grad(set_to_none=True)
        loss,weight=objective(m,t,schedule,i,mode,rng)
        step(m,opt,loss)
        trace.append([float(loss.detach()),weight])
    result=evaluate(m,fold)
    result.update(seconds=time.monotonic()-start,train_hash=digest(trace),
                  mean_balance=sum(v for _,v in trace)/len(trace),schedule=schedule.report())
    result['checkpoint']=checkpoint(root/f'compose-{fold}-{seed}-{mode}.pt',m,
        digest([stability.key(seed,n),fold,mode,source(('compose.py','curriculum.py'))]))
    print(seed,mode,[(k,result[k]['correct'],result[k]['pairs']) for k in panels(fold)],flush=True)
    return result

if __name__=='__main__':
    cpu()
    seed,root,n,fold=int(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4])
    check(seed in SEEDS and n in (16,24) and fold in (0,1),'args')
    t=stability.reference(root,seed,n).eval().requires_grad_(False)
    base=fingerprint(t)
    data=dict(before=evaluate(t,fold),start=base,mix=n,fold=fold)
    for mode in MODES:
        data[mode]=run(t,seed,root,n,fold,mode)
        check(base==fingerprint(t),'teacher changed')
    check(len({data[k]['schedule']['stream'] for k in MODES[:-1]})==1,'unmatched')
    with (root/f'compose-{fold}-{seed}.json').open('x') as f:
        json.dump(data,f,sort_keys=True,allow_nan=False)
