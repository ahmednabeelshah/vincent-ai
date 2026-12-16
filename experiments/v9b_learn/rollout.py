"""Schema-assisted state carry probe. Prediction receives only short input strings."""
from collections import Counter
from pathlib import Path
from typing import NamedTuple
import json,sys,time
from experiments.v9b_next.common import check,cpu,digest
from .native import generate,score,END,ZERO,fingerprint
from .tasks import SEEDS,panel,sample,apply
from .stability import reference

class Input(NamedTuple):
    prompt: str

MODES=('carry','detached','other','reverse','direct')

def predict(m,texts,mode):
    check(mode in MODES and len(set(map(len,texts)))==1,'mode or batch length')
    depth=len(texts[0])-6
    check(depth in (1,2,3),'depth')
    states=[]
    for text in texts:
        check(text[4]==':' and text[5] in text[:4:2] and text[0]!=text[2],'syntax')
        slot=1 if text[5]==text[0] else 3
        states.append([text[:6],slot,text[6:][::-1] if mode=='reverse' else text[6:],[]])
    for i in range(1 if mode=='direct' else depth):
        queries=[Input(s+(ops if mode=='direct' else ops[i])) for s,_,ops,_ in states]
        outputs=generate(m,queries)
        check(len(outputs)==len(states),'missing output')
        for state,(token,stop) in zip(states,outputs):
            s,slot,ops,generated=state
            value=token-ZERO
            valid=stop==END and 0<=value<=3
            generated.append(value if valid else None)
            if mode=='other':
                slot=4-slot
            if valid and mode not in ('direct','detached'):
                state[0]=s[:slot]+str(value)+s[slot+1:]
    return [g for *_,g in states]

def measure(rows,predictions,mode):
    check(len(rows)==len(predictions),'unaligned')
    valid=[None not in g for g in predictions]
    ok=[int(v and r.answer==g[-1]) for v,r,g in zip(valid,rows,predictions)]
    strict=None if mode=='direct' else sum(g==r.trace[1:] for g,r in zip(predictions,rows))
    sensitive=[]
    for v,r in zip(ok,rows):
        x=r.value
        for op in reversed(r.ops):
            x=apply(op,x)
            if not 0<=x<=3:
                break
        else:
            if x!=r.answer:
                sensitive.append(v)
    return dict(n=len(ok),correct=sum(ok),mask=''.join(map(str,ok)),all_steps=strict,
                invalid=valid.count(False),pairs=sum(x*y for x,y in zip(ok[::2],ok[1::2])),
                order_sensitive=[sum(sensitive),len(sensitive)],generated=digest(predictions),
                domains=dict(Counter(r.domain for r,k in zip(rows,ok) if k)))

def test_rows(fold):
    return {'joint':panel('joint',fold),'deep':sample('deep',fold,2)}

def run(seed,root):
    m=reference(root,seed,16).eval().requires_grad_(False)
    initial=fingerprint(m)
    prior=dict(retained=score(m,panel('names')),single=score(m,sample('single',groups=4)))
    results=[]
    for fold in (0,1):
        data={'before':prior}
        for mode in MODES:
            start=time.monotonic()
            report={}
            for name,rows in test_rows(fold).items():
                raw=predict(m,[r.prompt for r in rows],mode)
                report[name]=measure(rows,raw,mode)
            report['seconds']=time.monotonic()-start
            # Old tasks pass through the same code path as any one-operation program.
            singles=sample('single',groups=4)
            pred=measure(singles,predict(m,[r.prompt for r in singles],mode),mode)
            old=score(m,panel('names'))
            check(old==prior['retained'] and pred['mask']==prior['single']['mask']
                  and initial==fingerprint(m),'old drift')
            report.update(single=pred,retained=old)
            data[mode]=report
            print(seed,fold,mode,report['joint']['correct'],report['joint']['pairs'],
                  report['deep']['correct'],flush=True)
        results.append(data)
    with (root/f'rollout-{seed}.json').open('x') as f:
        json.dump(dict(seed=seed,initial=initial,folds=results),f,sort_keys=True,allow_nan=False)

if __name__=='__main__':
    cpu()
    root=Path(sys.argv[1])
    for seed in SEEDS:
        run(seed,root)
