"""Single-site exchange and order-sensitive tests, disjoint from fitting."""
from dataclasses import replace
from pathlib import Path
import json
import sys
import torch
from experiments.v9b_next.common import cpu, check, digest
from experiments.v9b_learn.native import END, ZERO, TOK, fingerprint
from . import feedback, refine
from .measure import decode
from .worlds import fold, subset, panel


def candidate(root,seed,arm):
    if arm in refine.ARMS:
        return refine.load(root,seed,arm), feedback.config('native')
    return feedback.load(root,seed,arm), feedback.config(arm)


def exchange(m, rows, cfg, site, self_swap):
    """Exchange one internal message. Intercept neither the graded answer nor stop."""
    def swap(model, x, pad, config):
        check(0 <= site < x.shape[1]-1 and x.shape[0] % 2 == 0, 'site')
        count = []
        def patch(_, args, logits):
            pos = len(count)
            count.append(1)
            if pos == site:
                idx = torch.arange(len(x))
                return logits[idx if self_swap else idx^1]
        h = model.lm_head.register_forward_hook(patch)
        try:
            out = feedback.recurrent(model,x,pad,config)
        finally:
            h.remove()
        check(len(count)==x.shape[1], 'wrong exchange site')
        return out
    raw,_ = decode(m,[r.prompt for r in rows],cfg,swap)
    return dict(n=len(raw),own=sum(v==[rows[i].answer+ZERO, END] for i,v in enumerate(raw)),
                donor=sum(v==[rows[i^1].answer+ZERO, END] for i,v in enumerate(raw)),
                raw=digest(raw))


def order(m, f, cfg):
    pairs = []
    for r in panel('joint',f):
        b = replace(r,ops=r.ops[::-1])
        if all(0<=v<=3 for v in b.trace) and r.answer != b.answer:
            pairs.extend((r,b))
    raw,_ = decode(m,[r.prompt for r in pairs],cfg,feedback.recurrent)
    good = [v==[r.answer+ZERO,END] for r,v in zip(pairs,raw)]
    return dict(n=len(pairs),correct=sum(good),pairs=sum(a and b for a,b in zip(good[::2],good[1::2])),
                raw=digest(raw))


def audit(root,seed,arm):
    m,cfg = candidate(root,seed,arm)
    state = fingerprint(m)
    f = fold(seed)
    rows = subset('joint',f,4)
    stats = {k:exchange(m,rows,cfg,pos,k=='self')
             for k,pos in [('self',7),('earlier',6),('query',7),('first',8)]}
    stats.update(order=order(m,f,cfg),seed=seed,arm=arm,state=state)
    check(state==fingerprint(m),'state drift')
    with (root/f'exchange-{seed}-{arm}.json').open('x') as target:
        json.dump(stats,target)
    print(seed,arm,stats['self']['own'],stats['earlier']['own'],
          stats['query']['donor'],stats['first']['donor'],stats['order']['pairs'],flush=True)


if __name__ == '__main__':
    cpu()
    audit(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3])
