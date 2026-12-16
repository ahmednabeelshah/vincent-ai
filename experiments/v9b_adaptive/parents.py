"""Fresh binding experiments, shared parents and supervised training-only path checks."""
from pathlib import Path
import json
import sys
import torch
from experiments.v9b_learn.binding import checkpoint, restore, step
from experiments.v9b_learn.native import fixture, batch, forward, score, fingerprint
from experiments.v9b_learn.ground import bind_loss
from experiments.v9b_learn.match import cross_loss
from experiments.v9b_learn.replicate import causal
from experiments.v9b_next.common import cpu, catalog, check, digest, sha
from .worlds import panel, fold
import random
import time

HERE = Path(__file__).parent
BASE = '392092c69206d98e55fa701b90a9ef6f50af0316'


def identity(seed, mode):
    return digest([BASE, seed, mode, sha(Path(__file__).read_bytes()),
                   sha((HERE/'worlds.py').read_bytes())])


def load(root, seed):
    data = json.loads((root/f'bind-{seed}-cross.json').read_text())
    check(data['fit']['correct'] >= .90 * data['fit']['n']
          and data['old']['correct'] >= .85 * data['old']['n'], 'unqualified')
    return restore(root/f'bind-{seed}-cross.pt', fixture(seed), data['checkpoint'],
                   identity(seed, 'cross')).eval().requires_grad_(False)


def run(root, seed, mode):
    f = fold(seed)
    a, b = panel('base', f), panel('old', f)
    m = fixture(seed)
    origin = fingerprint(m)
    rng, shuffle = random.Random(seed), random.Random(seed+500)
    opt = torch.optim.AdamW(m.parameters(), lr=.004, foreach=True)
    started = time.perf_counter()
    for _ in range(320):
        rows = rng.sample(a, 32)
        ids = shuffle.sample(range(32), 32)
        opt.zero_grad(set_to_none=True)
        x, y = batch(rows)
        out = forward(m, x, y)
        loss = out['corrected'] + bind_loss(m, out['states'], rows, ids, 'aligned')
        step(m, opt, loss + .5 * cross_loss(m, out['states'][0], x, ids, mode))
    seconds = time.perf_counter()-started
    key = identity(seed, mode)
    path = root/f'bind-{seed}-{mode}.pt'
    receipt = checkpoint(path, m, key)
    m = restore(path, fixture(seed), receipt, key).eval()
    fit, old = score(m, a), score(m, b)
    interventions = {k: causal(m, b, 1, pos, k == 'sham') for k, pos in
                     [('sham', 7), ('query', 7), ('earlier', 6)]}
    check(interventions['sham'] == interventions['earlier'] and
          fingerprint(m) == receipt['state'], 'state exchange restoration')
    with path.with_suffix('.json').open('x') as stream:
        json.dump(dict(seed=seed, arm=mode, steps=320, initial=origin, checkpoint=receipt,
                       fit=fit, old=old, swap=interventions, seconds=seconds), stream)
    print(seed, mode, fit['correct'], old['correct'], interventions['query']['donor'],
          round(seconds, 2), flush=True)


if __name__ == '__main__':
    cpu()
    catalog()
    run(Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3])
