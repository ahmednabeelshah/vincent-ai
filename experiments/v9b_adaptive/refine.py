"""Train-only context perturbation. Generation is identical to feedback.native."""
from pathlib import Path
import json
import random
import sys
import time
import torch
from experiments.v9b_next.common import cpu, catalog, check, digest, sha
from experiments.v9b_learn.native import batch, fixture, fingerprint
from experiments.v9b_learn.binding import step, checkpoint, restore
from . import feedback, parents
from .worlds import panel, fold

ARMS = ('decorrelate','drop')


def identity(seed, arm):
    return digest([feedback.identity(seed,'native'), arm, sha(Path(__file__).read_bytes())])


def load(root,seed,arm):
    path = root/f'refine-{seed}-{arm}.pt'
    d = json.loads(path.with_suffix('.json').read_text())
    return restore(path,fixture(seed),d['checkpoint'],identity(seed,arm)).eval().requires_grad_(False)


def perturb(m, arm, mask, order):
    # Last moe_norm is called first to mix context into the stem, then to process messages.
    # One hook limited to the first call, removed on success and failure.
    calls = []
    def alter(module, args, ctx):
        calls.append(1)
        if len(calls) > 1:
            return ctx
        alternate = ctx[order] if arm == 'decorrelate' else torch.zeros_like(ctx)
        return torch.where(mask,alternate,ctx)
    return m.layers[-1].moe_norm.register_forward_hook(alter), calls


def train(root,seed,arm):
    check(arm in ARMS, 'treatment')
    f = fold(seed)
    m = parents.load(root,seed)
    initial = fingerprint(m)
    for mod in (m.layers[-1],m.final_norm,m.lm_head):
        mod.requires_grad_(True)
    m.train()
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad],lr=.004,foreach=True)
    rng = random.Random(seed+910)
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
        opt.zero_grad(set_to_none=True)
        handle, calls = perturb(m,arm,mask,order)
        try:
            loss = feedback.teaching(m,x,feedback.targets(x,y,rows),feedback.config('native'),
                                     list(range(len(rows))))
        finally:
            handle.remove()
        check(len(calls)==2, 'unexpected stem')
        step(m,opt,loss)
        trace.append(float(loss.detach()))
    elapsed = time.perf_counter()-t
    path = root/f'refine-{seed}-{arm}.pt'
    key = identity(seed,arm)
    receipt = checkpoint(path,m,key)
    restore(path,fixture(seed),receipt,key)
    with path.with_suffix('.json').open('x') as output:
        json.dump(dict(seed=seed, arm=arm, steps=feedback.STEPS, initial=initial,
                       stream=digest(stream),trace=digest(trace), final_loss=trace[-1],
                       seconds=elapsed,checkpoint=receipt), output, allow_nan=False)
    print(seed,arm,round(elapsed,2),round(trace[-1],4),flush=True)


if __name__ == '__main__':
    cpu()
    catalog()
    train(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3])
