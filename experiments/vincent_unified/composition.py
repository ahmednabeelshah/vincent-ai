"""Synthetic two-hop experiment. Matched shape, updates and token budget.

The chain requires selecting a pointer and then reading its current value.
All bit assignments and both pointer permutations are balanced in both splits.
"""
from itertools import product
import json
from random import Random
import sys
from time import perf_counter
from experiments.v9b_engine.resources import enter, memory


def cases(panel):
    rows = []
    for a,b,flag,swap,q in product(range(8),range(8),range(2),range(2),range(2)):
        if (a+b)%2 != int(panel != "train"):
            continue
        facts = [[50+a,10,30+flag], [59+b,11,31-flag]]
        pointers = [[12,10+swap], [13,11-swap]]
        direct = panel == "direct"
        if panel == "reordered":
            facts.reverse()
            pointers.reverse()
        x = [1]+sum(facts, [])+sum(pointers, [])+[14, (10 if direct else 12)+q, 5]
        # Independent symbol lookup used to score. No target or intermediate in query.
        lookup = {k:v for k,v in pointers}
        values = {k:v for _,k,v in facts}
        mid = lookup.get(x[-2], x[-2])
        assert values[mid] == 30+(flag ^ q ^ (0 if direct else swap))
        rows.append((x, [mid, values[mid], 6]))
    return rows


def evaluate(m, panel):
    import torch
    counts = dict(n=len(panel), first=0, final_stop=0, pairs=0, oracle_final=0, forced_flip=0)
    m.eval()
    with torch.inference_mode():
        for i in range(0,len(panel),32):
            x,y = map(torch.tensor, zip(*panel[i:i+32]))
            def generate(ids):
                return m(ids)["logits"][:, -1].argmax(-1)
            step = generate(x)
            x1 = torch.cat([x,step[:,None]], 1)
            pred = generate(x1)
            end = generate(torch.cat([x1,pred[:,None]],1))
            good = (pred==y[:,1]) & (end==6)
            counts["first"] += int((step==y[:,0]).sum())
            counts["final_stop"] += int(good.sum())
            counts["pairs"] += int(good.view(-1,2).all(1).sum())
            # Interventions measured separately after unassisted generation.
            oracle = generate(torch.cat([x,y[:,:1]],1))
            wrong = generate(torch.cat([x,21-y[:,:1]],1))
            counts["oracle_final"] += int((oracle==y[:,1]).sum())
            counts["forced_flip"] += int(((oracle==y[:,1]) & (wrong==61-y[:,1])).sum())
    return counts


def trial(seed, arm, panels):
    import torch
    from experiments.v9b_engine.optimizer import Adam
    from experiments.v9b_engine.workload import fixture
    start = perf_counter()
    m,_ = fixture(.03, seed)
    opt = Adam(m, lr=.001)
    rng = Random(99)
    rows = panels["train"]
    order = list(range(len(rows)))
    for epoch in range(12):
        rng.shuffle(order)
        for i in range(0,len(rows),16):
            x,y = map(torch.tensor, zip(*(rows[k] for k in order[i:i+16])))
            if arm == "neutral":
                y[:,0] = 15
            elif arm == "nuisance":
                y[:,0] = 10+(x[:,1]%2)
            else:
                assert arm == "pointer"
            z = m(torch.cat([x,y[:,:2]],1))["logits"][:,-3:]
            loss = torch.nn.functional.cross_entropy(z.reshape(-1,z.size(-1)),y.flatten())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(m.parameters()),1.,foreach=False,error_if_nonfinite=True)
            opt.step(list(opt.params))
    steps = set(opt.count.values())
    assert steps == {192}
    opt.close()
    train = perf_counter()-start
    scores = {k:evaluate(m,v) for k,v in panels.items()}
    return dict(seed=seed, arm=arm, steps=192, train_s=train, elapsed_s=perf_counter()-start,
                memory=memory(), scores=scores)


if __name__ == "__main__":
    seed = int(sys.argv[1])
    assert seed in (410,817)
    print("U_ADMISSION",json.dumps(enter(threads=2)),flush=True)
    panels = {k: cases(k) for k in ("train","cross","reordered","direct")}
    assert all(len(v)==256 for v in panels.values())
    assert len({tuple(x) for v in panels.values() for x,y in v}) == 1024
    arms = ["neutral","nuisance","pointer"]
    for arm in (arms if seed==410 else arms[::-1]):
        print("U_CHAIN",json.dumps(trial(seed,arm,panels)),flush=True)
