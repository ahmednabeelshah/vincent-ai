"""Free-running feedback and post-fit knockouts on identical examples."""
from dataclasses import replace
from pathlib import Path
import json
import sys
import torch
from experiments.v9b_learn.native import TOK, ZERO, fingerprint
from experiments.v9b_next.common import cpu, check, digest
from .feedback import load, recurrent, config
from .measure import grade, lost, encode
from .worlds import fold, panel, subset
from .validate import distribution


@torch.inference_mode()
def trajectory(m, rows, cfg):
    # State outputs are read after a single, unassisted prompt run.
    x = torch.tensor([encode(r.prompt) for r in rows])
    logits = recurrent(m,x,TOK.pad_token_id,cfg)['logits']
    gold = torch.tensor([r.trace for r in rows])+ZERO
    good = logits[:,7:7+gold.shape[1]].argmax(-1) == gold
    return dict(n=len(rows), correct=good.sum(0).tolist(), all=int(good.all(1).sum()))


def test(root, seed, arm):
    from . import refine
    if arm in refine.ARMS:
        m, f, cfg = refine.load(root,seed,arm), fold(seed), config('native')
    else:
        m, f, cfg = load(root,seed,arm), fold(seed), config(arm)
    state = fingerprint(m)
    base = json.loads((root/f'bind-{seed}-cross.json').read_text())['old']
    scores = {part:grade(m,panel(part,f),cfg,recurrent)
              for part in ('old','single','joint','deep')}
    old = lost(base, scores['old'])
    single = root/f'grade-{seed}-selective.json'
    if single.exists():
        reference = json.loads(single.read_text())['single']
        scores['comparison'] = dict(lost=lost(reference,scores['single']),
                                    gains=lost(scores['single'],reference))
    rows = subset('joint',f)
    controls = {}
    for name, variant in [('intact',cfg),('sham',replace(cfg,intervention='self')),
                          ('cut',replace(cfg,connected=False)),
                          ('swap',replace(cfg,swap_state=True)),
                          ('route',replace(cfg,intervention='rotate')),
                          ('flat',replace(cfg,flat=True))]:
        g = grade(m, rows, variant, recurrent)
        controls[name] = {k:g[k] for k in ('n','pairs','correct','raw','seconds')}
    check(controls['sham']['raw'] == controls['intact']['raw'], 'sham')
    scores.update(arm=arm,seed=seed,state=state,original_lost=old,controls=controls,
                  mass=distribution(m,cfg,rows,recurrent),
                  trace=trajectory(m,rows,cfg))
    check(fingerprint(m)==state,'state drift')
    with (root/f'transfer-{seed}-{arm}.json').open('x') as file:
        json.dump(scores, file, allow_nan=False)
    print(seed,arm,scores['old']['correct'],old,scores['single']['correct'],
          scores['joint']['correct'],scores['joint']['pairs'],scores['deep']['correct'],
          [v['pairs'] for v in controls.values()],flush=True)


if __name__ == '__main__':
    cpu()
    test(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3])
