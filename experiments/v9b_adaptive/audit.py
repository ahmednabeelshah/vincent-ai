"""Independent objective check and finite causal tests on competent, restored fixtures."""
import json
from pathlib import Path
import sys
import torch
import torch.nn.functional as F
from experiments.v9b_learn.native import batch, TOK, fingerprint, forward
from experiments.v9b_next.common import cpu, check
from . import skills
from .worlds import subset, panel, fold
from .fusion import run, Route
from .cooperate import utility
from .measure import grade, lost

PAD = TOK.pad_token_id


def padding(m, rows):
    x,y = batch(rows)
    m.requires_grad_(True)
    params = [l.router.weight for l in m.layers]

    def compare(x, y):
        def grad(v):
            return torch.cat([g.flatten() for g in torch.autograd.grad(v, params)])
        ref = m(x, labels=y)
        hooked = forward(m,x,y)
        new = run(m,x,PAD,y=y)
        check(torch.equal(new['logits'], ref['logits']), 'dense forward mismatch')
        return (grad(ref['aux_loss']), grad(hooked['masked_aux']), grad(new['aux']),
                float(new['ce'].detach()))
    old, hook, now, ce = compare(x,y)
    on = compare(F.pad(x,(0,11),value=PAD), F.pad(y,(0,11),value=-100))
    full = compare(*batch([r for r in rows if r.ops]))
    result = dict(native_delta=float((old-on[0]).norm()),
                  repaired_delta=float((now-on[2]).norm()), ce_delta=abs(ce-on[3]),
                  vs_hook=float((hook-now).norm()), unpadded=float((full[0]-full[2]).norm()))
    check(result['native_delta'] > .01 and max(v for k,v in result.items()
          if k != 'native_delta') < 2e-5, 'mask audit')
    m.requires_grad_(False)
    return result


@torch.no_grad()
def relations(m, rows):
    x,y = batch(rows)
    x = x[:,:11]
    out = run(m,x,PAD)
    h = out['states'][-1][:,-1]
    parts = torch.stack([v[:,-1] for v in out['parts']],1)
    _, singles, both, cosine, i, j = utility(m, h, parts, y[:,11])
    # A positive drop means intact was better. Joint omissions keep other weights fixed.
    a, b = singles[:,i], singles[:,j]
    eps = .01
    pairs = {}
    for k,(u,v) in enumerate(zip(i.tolist(),j.tolist())):
        stats = dict(opposed=((a>eps)&(b<-eps))|((a<-eps)&(b>eps)),
                     redundant=(a.abs()<eps)&(b.abs()<eps)&(both>2*eps),
                     complementary=(a>eps)&(b>eps)&(both>a+b+eps),
                     incompatible=cosine<-.2)
        pairs[f'{u+18},{v+18}'] = {name:int(z[:,k].sum()) for name,z in stats.items()}
    return dict(rows=len(rows), pairs=pairs, threshold_nats=eps)


def causal(m, rows):
    m.requires_grad_(True)
    x,y = batch(rows)
    result = run(m,x,PAD,y=y)
    banks = [b for _,b in m.iter_peers()]
    actors = banks+[b for p in banks for b in p.blocks]
    grads = torch.autograd.grad(F.cross_entropy(result['logits'][:,10], y[:,11]),
                                [a.in_bridge.weight for a in actors])
    m.requires_grad_(False)
    baseline = grade(m, rows)
    stats = []
    for i, (branch,g) in enumerate(zip(actors,grads)):
        hook = branch.register_forward_hook(lambda module, args, v: torch.zeros_like(v))
        try:
            score = grade(m, rows)
        finally:
            hook.remove()
        stats.append(dict(id=i, grad=float(g.norm()), losses=lost(baseline,score),
                          rescues=lost(score,baseline), correct=score['correct']))
    check(grade(m,rows)['raw'] == baseline['raw'], 'failed restoration')
    return dict(before=baseline, actors=stats)


if __name__ == '__main__':
    cpu()
    root, seed = Path(sys.argv[1]), int(sys.argv[2])
    m = skills.load(root, seed, 'selective')
    f = fold(seed)
    state = fingerprint(m)
    mixed = panel('base',f)[:7]+panel('train',f)[::213][:9]
    result = dict(seed=seed, state=state, padding=padding(m,mixed),
                  counterfactual=causal(m,subset('single',f,2)),
                  relations=relations(m, panel('single',f)))
    check(state == fingerprint(m), 'model mutation')
    print(seed, result['padding'], flush=True)
    with (root/f'audit-{seed}.json').open('x') as file:
        json.dump(result, file, allow_nan=False)
