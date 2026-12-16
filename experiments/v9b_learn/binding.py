"""Trainability prerequisite and strictly label-shuffled negative control."""
import json, random, sys, time
from pathlib import Path
import torch
from experiments.v9b_next.common import check, cpu, digest, catalog, sha
from .native import batch, fixture, score, fingerprint, forward
from .tasks import panel, SEEDS, manifest

STEPS=320
HERE=Path(__file__).parent
CORE=('native.py','tasks.py','binding.py')

def source(names=CORE):
    return digest({n:sha((HERE/n).read_bytes()) for n in names})

def checkpoint(dest,m,identity):
    check(not dest.exists(), 'existing checkpoint')
    state=m.state_dict()
    with dest.open('xb') as f:
        torch.save(dict(model=state,identity=identity),f)
    return dict(identity=identity,payload=sha(dest.read_bytes()),state=fingerprint(m))

def restore(dest,m,receipt,identity):
    from io import BytesIO
    b=dest.read_bytes()
    check(receipt['identity']==identity and sha(b)==receipt['payload'],'checkpoint identity')
    data=torch.load(BytesIO(b),map_location='cpu',weights_only=True)
    check(data['identity']==identity,'wrong run')
    m.load_state_dict(data['model'],strict=True)
    check(fingerprint(m)==receipt['state'],'model drift')
    return m

def step(m,opt,loss):
    check(torch.isfinite(loss),'loss')
    loss.backward()
    torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
    opt.step()

def compact(row):
    return {k:v for k,v in row.items() if k!='mask'}

def train(seed,shuffled,root):
    m=fixture(seed)
    before=fingerprint(m)
    rng=random.Random(seed)
    perm=random.Random(500+seed)
    a,b=panel('lookup'),panel('names')
    opt=torch.optim.AdamW(m.parameters(),lr=.004,foreach=True)
    curves=[]
    start=time.monotonic()
    for i in range(STEPS+1):
        if i in (0,80,160,STEPS):
            curves.append(dict(step=i,fit=score(m,a),novel=score(m,b)))
            print(seed,shuffled,i,curves[-1]['fit']['correct'],curves[-1]['novel']['correct'],flush=True)
        if i==STEPS:
            break
        m.train()
        opt.zero_grad(set_to_none=True)
        x,y=batch(rng.sample(a,32))
        if shuffled:
            # Swap entire assistant suffixes within each batch on every update.
            take=perm.sample(range(len(x)),len(x))
            x[:,-3:]=x[take,-3:]
            y[:,-3:]=y[take,-3:]
        out=forward(m,x,y)
        loss=out['corrected']
        if i in (0,79,159,319):
            curves[-1]['ce_example']=float(out['ce_loss'].detach())
        step(m,opt,loss)
    passed=curves[-1]['fit']['correct']>=.9*len(a) and curves[-1]['novel']['correct']>=.8*len(b)
    result=dict(initial=before,curve=curves,seconds=time.monotonic()-start,passed=passed,
                final=fingerprint(m))
    if not shuffled:
        dest=root/f'lookup-{seed}.pt'
        result['checkpoint']=checkpoint(dest,m,identity(seed))
        check(fingerprint(restore(dest,fixture(seed),result['checkpoint'],identity(seed)))==fingerprint(m),
              'reload')
    return result

def identity(seed):
    return digest([seed,source(),manifest()['lookup'],STEPS,catalog()['inventory']])

def load_lookup(seed,root):
    data=json.loads((root/f'lookup-{seed}.json').read_text())
    check(data['passed'] and data['seed']==seed and data['source']==source(),'unqualified parent')
    return restore(root/f'lookup-{seed}.pt',fixture(seed),data['clean']['checkpoint'],identity(seed))

def main(seed,root):
    cpu()
    check(seed in SEEDS and root.is_dir(),'run context')
    dest=root/f'lookup-{seed}.json'
    check(not dest.exists() and not (root/f'lookup-{seed}.pt').exists(),'already run')
    clean=train(seed,False,root)
    neg=train(seed,True,root)
    check(clean['initial']==neg['initial'],'unmatched initialization')
    with dest.open('x') as f:
        json.dump(dict(seed=seed,source=source(),clean=clean,negative=neg,
                       passed=clean['passed'] and not neg['passed']),f,sort_keys=True)

if __name__=='__main__':
    main(int(sys.argv[1]),Path(sys.argv[2]))
