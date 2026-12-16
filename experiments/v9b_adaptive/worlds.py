"""Ground truth only. The network sees plain token IDs, never this evaluator."""
from functools import lru_cache
from itertools import product
import random
from experiments.v9b_learn.tasks import Row, RULES
from experiments.v9b_next.common import check, digest

SEEDS = ((401, 409, 419), (503, 509, 521))
KEYS = ('EFIN', 'OPQRST')
PARTS = ('base', 'old', 'train', 'single', 'double', 'joint', 'deep')


def fold(seed):
    return next(i for i, seeds in enumerate(SEEDS) if seed in seeds)


def programs(split, f):
    if split in ('base', 'old'):
        yield 'lookup', ''
        return
    for name in ('math', 'finance', 'logic'):
        ops = RULES[name]
        for i, op in enumerate(ops):
            if split in ('train', 'single'):
                yield name, op
                continue
            for j, second in enumerate(ops):
                held = (j-i) % 4 == (1 if f == 0 else 3)
                if split == 'deep':
                    if held:
                        yield name, op + second + ops[(i+2) % 4]
                elif held == (split == 'joint'):
                    yield name, op + second


@lru_cache(None)
def panel(split, f):
    check(f in (0, 1) and split in PARTS, 'invalid panel')
    names = KEYS[f]
    left = names[:len(names)//2]
    seen = split in ('base', 'train', 'double')
    edges = [a+b for a, b in product(names, repeat=2)
             if a != b and ((a in left) != (b in left)) == seen]
    result = []
    for domain, ops in programs(split, f):
        valid = [v for v in range(4) if all(0 <= t <= 3 for t in
                 Row(split, domain, edges[0], 0, 0, ops, v).trace)]
        for k, s, z in product(edges, range(2), range(4)):
            if len(valid) < 2:
                continue
            offset = z % len(valid)
            vs = valid[offset:] + valid[:offset]
            result.extend(Row(split, domain, k, s, z, ops, v)
                          for v in vs[:len(vs)//2*2])
    return tuple(result)


def subset(split, f, pairs=8):
    groups = {}
    rows = panel(split, f)
    for a, b in zip(rows[::2], rows[1::2]):
        groups.setdefault((a.ops, a.side), []).append((a, b))
    rng = random.Random(2051 + f)
    return tuple(r for g in groups.values() for p in rng.sample(g, pairs) for r in p)


def verify(f):
    history, summaries = set(), {}
    for part in PARTS:
        rows = panel(part, f)
        prompts = {r.prompt for r in rows}
        check(len(prompts) == len(rows) and not prompts & history, 'shared prompts')
        history |= prompts
        check(len(rows) % 2 == 0 and all(a.group == b.group and a.answer != b.answer
              for a, b in zip(rows[::2], rows[1::2])), 'counterfactual mismatch')
        summaries[part] = [len(rows), digest([(r.prompt, r.answer) for r in rows])]
    check(not {r.ops for r in panel('double', f)} & {r.ops for r in panel('joint', f)},
          'leaked programs')
    return summaries, history


if __name__ == '__main__':
    import json
    import sys
    from experiments.v9b_next.common import cpu, catalog
    from experiments.v9b_next.panels import excluded, panels, prompt
    from experiments.v9b_learn.tasks import panel as prior, manifest
    from experiments.v9b_learn.replicate import rows
    from evaluation import block_overlap
    cpu()
    p = excluded() + [prompt(r, m) for bank in panels().values()
                      for r in bank for m in ('both', 'retrieve', 'wrong')]
    p.extend({r.prompt for f in range(2) for part in manifest(f) for r in prior(part, f)})
    p.extend(r.prompt for flag in [True, False] for r in rows(flag))
    (a, x), (b, y) = map(verify, range(2))
    check(not x & y, 'replication overlap')
    block_overlap(x | y, p)
    with open(sys.argv[1], 'x') as stream:
        json.dump(dict(inventory=catalog(), splits=[a, b], exposures=len(p),
                       private_clearance=False), stream, indent=2)
