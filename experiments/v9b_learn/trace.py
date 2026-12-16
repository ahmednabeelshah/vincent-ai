"""Unassisted autoregressive state and opcode generation. Controls change one label."""
from collections import Counter
from functools import lru_cache
from pathlib import Path
import copy,json,random,sys,time
import torch
from torch.nn import functional as F
from vincent.neural_fusion.v9_retention import distill
from vincent.neural_fusion.vincent_native.training_and_datasets import _collate_batch
from experiments.v9b_next.common import check,cpu,digest
from . import anchor,stability
from .native import encode,score,forward,TOK,ZERO,END,fingerprint
from .tasks import panel,sample,SEEDS
from .curriculum import Schedule
from .binding import step,source,checkpoint

MODES=('state','copy','shuffle')

@lru_cache(maxsize=30000)
def trace_row(row,first):
    check(row.split=='double' and len(row.ops)==2,'train only')
    text=str(first)+row.ops[1]+str(row.answer)
    data=TOK.encode_chat([dict(role='user',content=row.prompt),dict(role='assistant',content=text)],
                         max_length=64)
    check(data['labels'][12:]==TOK.encode(text)+[END,TOK.eos_token_id],'trace boundary')
    return data

def collate(new,old,mode,rng):
    check(mode in MODES and all(r.split in ('lookup','primitive') for r in old),'replay')
    first=[r.value if mode=='copy' else r.trace[1] for r in new]
    if mode=='shuffle':
        rng.shuffle(first)
    return _collate_batch([trace_row(r,v) for r,v in zip(new,first)]+[encode(r) for r in old],
                          TOK.pad_token_id)

@torch.inference_mode()
def greedy(m,texts):
    x=torch.tensor([TOK.encode(TOK.render_chat([dict(role='user',content=text)],
                                               add_generation_prompt=True)) for text in texts])
    check(x.shape[1]==12,'trace context')
    for _ in range(4):
        logits=m(x)['logits'][:,-1]
        check(torch.isfinite(logits).all(),'nonfinite prediction')
        x=torch.cat((x,logits.argmax(-1,keepdim=True)),1)
    return x[:,-4:].tolist()

def evaluate(m,rows):
    m.eval()
    raw=[]
    for i in range(0,len(rows),80):
        raw.extend(greedy(m,[r.prompt for r in rows[i:i+80]]))
    stop={END,TOK.eos_token_id}
    valid=[not any(v in stop for v in out[:3]) and out[3]==END for out in raw]
    ok=[int(v and g[2]==ZERO+r.answer) for r,g,v in zip(rows,raw,valid)]
    return dict(n=len(rows),correct=sum(ok),mask=''.join(map(str,ok)),terminated=sum(valid),
                pairs=sum(a*b for a,b in zip(ok[::2],ok[1::2])),
                first_state=sum(g[0]==ZERO+r.trace[1] for r,g in zip(rows,raw)),
                opcode=sum(g[1]==TOK.encode(r.ops[1])[0] for r,g in zip(rows,raw)),
                semantic_trace=sum(g==[ZERO+r.trace[1],TOK.encode(r.ops[1])[0],ZERO+r.answer,END]
                                   for r,g in zip(rows,raw)),
                domains=dict(Counter(r.domain for r,v in zip(rows,ok) if v)),generated=digest(raw))

def run(t,seed,root,mode):
    start=time.monotonic()
    m=copy.deepcopy(t).requires_grad_(True).train()
    opt=anchor.optimizer(m,.0015)
    schedule=Schedule(seed)
    rng=random.Random(607+seed)
    losses=[]
    for i in range(384):
        new,old=schedule.sample(i,False)
        n=len(new)
        x,y=collate(new,old,mode,rng)
        opt.zero_grad(set_to_none=True)
        out=forward(m,x,y)
        with torch.no_grad():
            target=t(x[n:])['logits']
        kl=distill(out['logits'][n:],target,y[n:])
        roles=anchor.keep(m,out['states'],x,new+old,list(range(32)),'cross')
        extra=F.cross_entropy(out['logits'][:n,11:14].flatten(0,1),y[:n,12:15].flatten())
        loss=out['corrected']+roles+4*kl+.5*extra
        losses.append(float(loss.detach()))
        step(m,opt,loss)
    result={k:evaluate(m,sample(k,groups=1 if k=='double' else 4)) for k in ('double','compose','joint')}
    result.update(retained=score(m,panel('names')),single=score(m,sample('single',groups=4)),
                  seconds=time.monotonic()-start,train_hash=digest(losses),stream=schedule.report()['stream'])
    result['checkpoint']=checkpoint(root/f'trace-{seed}-{mode}.pt',m,
        digest([stability.key(seed,16),mode,source(('trace.py','curriculum.py'))]))
    print(seed,mode,[(k,result[k]['correct']) for k in ('double','compose','joint','retained','single')],
          result['joint']['semantic_trace'],flush=True)
    return result

if __name__=='__main__':
    cpu()
    seed,root=int(sys.argv[1]),Path(sys.argv[2])
    check(seed in SEEDS,'seed')
    t=stability.reference(root,seed,16).eval().requires_grad_(False)
    initial=fingerprint(t)
    result={'before':dict(retained=score(t,panel('names')),single=score(t,sample('single',groups=4))),
            'start':initial}
    for mode in MODES:
        result[mode]=run(t,seed,root,mode)
        check(fingerprint(t)==initial,'teacher changed')
    check(len({result[k]['stream'] for k in MODES})==1,'unmatched')
    with (root/f'trace-{seed}.json').open('x') as f:
        json.dump(result,f,sort_keys=True,allow_nan=False)
