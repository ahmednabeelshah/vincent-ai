"""Bounded synthetic conditional routing. No real market examples or weights."""
import json
from itertools import product
from random import Random
import sys
from time import perf_counter

from experiments.v9b_engine.resources import enter, memory


def examples(split):
    # Two independent flags. Choosing the second reverses the selected bit.
    # Each alias and each bit occurs equally often with either answer.
    # Hold out crossed alias combinations, not just new random row IDs.
    assert split in ("train", "cross", "chain")
    rows = []
    for a,b,flag in product(range(8), range(8), range(2)):
        if (a+b)%2 != int(split != "train"):
            continue
        for query in (0, 1):
            prefix = [1, 50+a, 10, 30+flag, 51+8+b, 11, 30+(1-flag)]
            if split == "chain":
                prefix += [12, 11, 13, 10, 14, 12+query]
                chosen = 1-query
            else:
                prefix += [14, 10+query]
                chosen = query
            rows.append((prefix+[5], [15, 30+(flag ^ chosen), 6]))
    return rows


def score(m, rows):
    import torch
    from .decision import gap
    hits = strict = both = preference = 0
    with torch.inference_mode():
        m.eval()
        for i in range(0, len(rows), 16):
            x, y = map(torch.tensor, zip(*rows[i:i+16]))
            generated = []
            for _ in range(3):
                # Unrestricted greedy vocabulary, never teacher-forced.
                token = m(x)["logits"][:, -1].argmax(-1)
                generated.append(token)
                x = torch.cat([x, token[:, None]], 1)
            pred = torch.stack(generated, 1)
            correct = (pred == y).all(1)
            hits += int((pred[:,1] == y[:,1]).sum())
            strict += int(correct.sum())
            both += int(correct.view(-1,2).all(1).sum())
            z = m(torch.cat([x[:, :-3], y[:, :1]], 1))["logits"][:, -1]
            preference += int((gap(z, y[:,1]).view(-1,2).mean(1)>0).sum())
    return dict(n=len(rows), exact=strict, value=hits, both=both, positive_pairs=preference)


def run(seed, arm, panels):
    import torch
    from experiments.v9b_engine.optimizer import Adam
    from experiments.v9b_engine.workload import fixture
    from .decision import objective
    start = perf_counter()
    m, _ = fixture(.03, seed)
    opt = Adam(m, lr=.001)
    rng = Random(73)
    rows = panels["train"]
    order = list(range(len(rows)//2))
    flips = set(Random(707).sample(order, len(order)//2))
    losses = []
    for epoch in range(4):
        rng.shuffle(order)
        for i in range(0,len(order),4):
            batch = [rows[2*k+j] for k in order[i:i+4] for j in (0,1)]
            x, y = map(torch.tensor, zip(*batch))
            if arm == "shuffled":
                # Half of pairs flipped by identity. All epochs consistent.
                for j, idx in enumerate(order[i:i+4]):
                    if idx in flips:
                        y[2*j:2*j+2] = y[2*j:2*j+2].flip(0)
            z = m(torch.cat([x, y[:,:-1]], 1))["logits"][:, -3:]
            loss = objective(z, y, arm)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(m.parameters()), 1., foreach=False, error_if_nonfinite=True)
            opt.step(list(opt.params))
            losses.append(float(loss.detach()))
    train_s = perf_counter()-start
    opt.close()
    results = {name: score(m, panel) for name,panel in panels.items()}
    return dict(seed=seed, arm=arm, steps=len(losses), train_s=train_s, scores=results,
                end_to_end_s=perf_counter()-start, memory=memory())


if __name__ == "__main__":
    seed = int(sys.argv[1])
    assert seed in (410, 817)
    print("U_ADMISSION",json.dumps(enter(threads=2)),flush=True)
    panels = {k: examples(k) for k in ("train", "cross", "chain")}
    assert all(len(v)==128 for v in panels.values())
    assert len({tuple(q) for v in panels.values() for q,y in v})==384
    arms = ["ce", "paired", "shuffled"]
    for arm in (arms if seed==410 else arms[::-1]):
        print("U_ROUTING", json.dumps(run(seed,arm,panels)), flush=True)
