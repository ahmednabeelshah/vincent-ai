"""A restored model must preserve each previously correct item. Every seed is retained."""
import json
from pathlib import Path
import sys
import torch
from experiments.v9b_learn.native import TOK, fingerprint
from experiments.v9b_next.common import cpu, check
from . import cooperate
from .fusion import run
from .measure import encode, grade, lost, diagnose
from .worlds import panel, subset, fold


@torch.inference_mode()
def distribution(m, cfg, rows, forward=run):
    x = torch.tensor([encode(r.prompt) for r in rows])
    out = forward(m, x, TOK.pad_token_id, cfg)
    result = []
    for g in out['gates']:
        p = g[:,-1]
        groups = [p[[r.domain == d for r in rows]].mean(0)
                  for d in sorted({r.domain for r in rows})]
        domains = torch.stack(groups)
        mass = p.mean(0)
        result.append(dict(mean=mass.tolist(), min=float(p.min()),
                           effective=float((-(mass*mass.clamp_min(1e-10).log()).sum()).exp()),
                           between_domains=float(torch.pdist(domains, p=1).max()/2),
                           top1=p.argmax(1).bincount(minlength=p.size(-1)).tolist()))
    return result


def evaluate(root, seed, arm, model, cfg, forward=run, prefix='result'):
    f = fold(seed)
    prior = json.loads((root/f'grade-{seed}-selective.json').read_text())
    original = json.loads((root/f'bind-{seed}-cross.json').read_text())['old']
    before = fingerprint(model)
    d = {k: grade(model, panel(k,f), cfg, forward) for k in ('old','single','joint','deep')}
    d.update(seed=seed, arm=arm, state=before,
             lost={k:lost(prior[k],d[k]) for k in ('old','single')},
             original_lost=lost(original, d['old']),
             routes=diagnose(model, subset('joint', f), cfg, forward),
             mass=distribution(model,cfg,subset('joint',f),forward))
    check(before == fingerprint(model), 'intervention leaked')
    with (root/f'{prefix}-{seed}-{arm}.json').open('x') as file:
        json.dump(d, file, allow_nan=False)
    print(seed, arm, d['joint']['correct'], d['joint']['pairs'], d['deep']['correct'],
          d['lost'], d['original_lost'], flush=True)


if __name__ == '__main__':
    cpu()
    root, seed, arm = Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    evaluate(root, seed, arm, cooperate.load(root, seed, arm), cooperate.config(arm))
