"""Matched one-step acquisition. The teacher is always the same frozen binding model."""
import copy
import json
import random
import sys
import time
from pathlib import Path
import torch
import torch.nn.functional as F
from experiments.v9b_learn.native import batch, TOK, fixture, fingerprint, ZERO
from experiments.v9b_learn.binding import step, restore, checkpoint
from experiments.v9b_learn.anchor import optimizer
from experiments.v9b_next.common import cpu, catalog, check, digest, sha
from . import parents, fusion
from .fusion import run, Route, supervision
from .worlds import fold, panel

POLICIES = ('all', 'none', 'replay', 'selective', 'correct')
STEPS = 512


def key(seed, arm):
    return digest([parents.identity(seed, 'cross'), arm, sha(Path(__file__).read_bytes()),
                   sha(Path(fusion.__file__).read_bytes())])


def acquire(root, seed, arm):
    check(arm in POLICIES, 'treatment')
    f = fold(seed)
    t = parents.load(root, seed)
    initial = fingerprint(t)
    m = copy.deepcopy(t).requires_grad_(True).train()
    opt = optimizer(m)
    rng = random.Random(seed+80)
    stream, losses, audit = [], [], []
    start = time.perf_counter()
    for i in range(STEPS):
        rows = rng.sample(panel('train', f), 24) + rng.sample(panel('base', f), 8)
        stream.append([r.prompt for r in rows])
        x, y = batch(rows)
        opt.zero_grad(set_to_none=True)
        out = run(m, x, TOK.pad_token_id, y=y)
        with torch.no_grad():
            target = t(x)['logits']
        logits = out['logits']
        replay = torch.arange(len(x)) >= 24
        kl, agreement, k = supervision(logits, target, y, replay, arm)
        credit = F.cross_entropy(logits[:24, 8], y[:24, 11])
        if i in (15, 127, 255, 511):
            params = [m.lm_head.weight, m.layers[-1].router.weight,
                      m.layers[-1].attn.o_proj.weight]
            def grad(loss):
                return torch.cat([g.flatten() for g in
                                  torch.autograd.grad(loss, params, retain_graph=True)])
            g = grad(F.cross_entropy(logits[:24, 10], y[:24, 11]))
            h = grad(k[:24].mean())
            audit.append(dict(step=i+1, agree_new=int(agreement[:24].sum()),
                              agree_old=int(agreement[24:].sum()), ce=float(g.norm()),
                              kd=float(h.norm()), cosine=float(F.cosine_similarity(g,h,dim=0))))
        loss = out['ce'] + .01*out['aux'] + .5*credit + 4*kl
        step(m, opt, loss)
        losses.append(float(loss.detach()))
    seconds = time.perf_counter()-start
    check(initial == fingerprint(t), 'teacher changed')
    path = root/f'skill-{seed}-{arm}.pt'
    receipt = checkpoint(path, m, key(seed, arm))
    restore(path, fixture(seed), receipt, key(seed, arm))
    with path.with_suffix('.json').open('x') as stream_file:
        json.dump(dict(seed=seed, arm=arm, steps=STEPS, initial=initial, checkpoint=receipt,
                       stream=digest(stream), trace=digest(losses), conflicts=audit,
                       seconds=seconds), stream_file, allow_nan=False)
    print(seed, arm, round(seconds, 2), flush=True)


def load(root, seed, arm):
    path = root/f'skill-{seed}-{arm}.pt'
    d = json.loads(path.with_suffix('.json').read_text())
    return restore(path, fixture(seed), d['checkpoint'], key(seed, arm)).eval().requires_grad_(False)


if __name__ == '__main__':
    cpu()
    catalog()
    acquire(Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3])
