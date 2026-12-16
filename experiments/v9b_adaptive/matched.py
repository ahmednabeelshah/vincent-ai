"""Repeat negative controls with exactly the winning retention recipe's context noise."""
import json
from pathlib import Path
import random
import sys
import time
import torch
from experiments.v9b_next.common import cpu, catalog, check, digest, sha
from experiments.v9b_learn.native import batch, fixture, fingerprint
from experiments.v9b_learn.binding import step, checkpoint, restore
from . import feedback, parents, refine
from .measure import grade, lost
from .worlds import panel, fold

ARMS = ('off','shuffled','flat')


def identity(seed,arm):
    return digest([refine.identity(seed,'decorrelate'),arm,sha(Path(__file__).read_bytes())])


def train(root,seed,arm):
    check(arm in ARMS,'control')
    f = fold(seed)
    initial = parents.load(root,seed)
    start_state = fingerprint(initial)
    m = initial.train()
    cfg = feedback.config(arm)
    for mod in (m.layers[-1],m.final_norm,m.lm_head):
        mod.requires_grad_(True)
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad],lr=.004,foreach=True)
    rng = random.Random(seed+910)
    shuf = random.Random(seed+70)
    noise = torch.Generator().manual_seed(seed+1600)
    stream, trace = [], []
    t = time.perf_counter()
    for _ in range(feedback.STEPS):
        rows = rng.sample(panel('train',f),24)+rng.sample(panel('base',f),8)
        stream.append([r.prompt for r in rows])
        x,y = batch(rows)
        order = torch.cat((torch.randperm(24,generator=noise),
                           24+torch.randperm(8,generator=noise)))
        mask = torch.rand((*x.shape,1),generator=noise) < .5
        mask[:,:8] = False
        control = list(range(32))
        if arm == 'shuffled':
            control = shuf.sample(range(24),24)+shuf.sample(range(24,32),8)
        opt.zero_grad(set_to_none=True)
        handle,calls = refine.perturb(m,'decorrelate',mask,order)
        try:
            loss = feedback.teaching(m,x,feedback.targets(x,y,rows),cfg,control)
        finally:
            handle.remove()
        check(len(calls)==2,'stem')
        step(m,opt,loss)
        trace.append(float(loss.detach()))
    elapsed = time.perf_counter()-t
    path = root/f'matched-{seed}-{arm}.pt'
    key = identity(seed,arm)
    receipt = checkpoint(path,m,key)
    m = restore(path,fixture(seed),receipt,key).eval().requires_grad_(False)
    d = dict(seed=seed,arm=arm,steps=feedback.STEPS,initial=start_state,
             stream=digest(stream),trace=digest(trace),seconds=elapsed,checkpoint=receipt)
    d.update({k:grade(m,panel(k,f),cfg,feedback.recurrent) for k in ('old','single','joint','deep')})
    before = json.loads((root/f'bind-{seed}-cross.json').read_text())['old']
    d['original_lost'] = lost(before,d['old'])
    check(fingerprint(m)==receipt['state'],'state drift')
    with path.with_suffix('.json').open('x') as file:
        json.dump(d,file,allow_nan=False)
    print(seed,arm,d['joint']['correct'],d['joint']['pairs'],d['original_lost'],flush=True)


if __name__=='__main__':
    cpu()
    catalog()
    train(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3])
