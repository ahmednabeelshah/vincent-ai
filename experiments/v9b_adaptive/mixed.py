"""Final development stress test. No mixture of these domains occurred during training."""
from itertools import product
from pathlib import Path
import json
import random
import sys
from experiments.v9b_next.common import cpu, check, digest
from experiments.v9b_learn.tasks import RULES, Row
from .worlds import fold, panel, PARTS
from .measure import grade
from .intervene import candidate
from .feedback import recurrent

ARMS = ('native','decorrelate','flat','off','shuffled','focus','drop')


def mixed(f, depth):
    check(depth in (2,4), 'depth')
    rng = random.Random(31000+f+depth)
    old = panel('old',f)
    result = []
    for a,b in product(('math','finance','logic'),repeat=2):
        if a == b:
            continue
        for i,j in product(range(4), repeat=2):
            ops = RULES[a][i]+RULES[b][j]
            if depth == 4:
                ops += RULES[a][(j+1)%4]+RULES[b][(i+2)%4]
            # Keep contracts with at least two possible answers and valid ledger states.
            valid = [v for v in range(4) if all(0 <= k < 4 for k in
                     Row('mixed',a,old[0].keys,0,0,ops,v).trace)]
            if len(valid)<2:
                continue
            for side in range(2):
                pool = sorted({(r.keys,r.distractor) for r in old if r.side == side})
                for names,z in rng.sample(pool, 3):
                    for v in rng.sample(valid, 2):
                        result.append(Row('mixed',a+'-'+b,names,side,z,ops,v))
    return tuple(result)


def screen():
    from experiments.v9b_next.panels import excluded, panels, prompt
    from evaluation import block_overlap
    p = excluded()+[prompt(r,m) for bank in panels().values() for r in bank
                    for m in ('both','wrong','retrieve')]
    texts = [r.prompt for f in range(2) for d in (2,4) for r in mixed(f,d)]
    previous = {r.prompt for f in range(2) for k in PARTS for r in panel(k,f)}
    check(len(texts)==len(set(texts)) and not previous.intersection(texts),'overlap')
    block_overlap(texts,p)
    return dict(rows=len(texts),sha=digest(texts),public_only=True)


if __name__ == '__main__':
    cpu()
    root = Path(sys.argv[1])
    if len(sys.argv)==2:
        with (root/'mixed-screen.json').open('x') as file:
            json.dump(screen(),file)
    else:
        seed = int(sys.argv[2])
        for arm in ARMS:
            m,cfg = candidate(root,seed,arm)
            scores = {str(d):grade(m,mixed(fold(seed),d),cfg,recurrent) for d in (2,4)}
            with (root/f'mixed-{seed}-{arm}.json').open('x') as file:
                json.dump(scores,file,allow_nan=False)
            print(seed,arm,[(v['correct'],v['n']) for v in scores.values()],flush=True)
