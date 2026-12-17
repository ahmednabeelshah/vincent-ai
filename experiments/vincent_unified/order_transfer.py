"""Preregistered follow-up on two new seeds. The double reversal never trains."""
import json
from random import Random
import sys
from time import perf_counter
from experiments.v9b_engine.resources import enter, memory
from .composition import cases, evaluate


def reorder(x, order):
    # Each (alias, key, value) and (pointer, key) stays intact.
    out = x[:]
    if order & 1:
        out[1:7] = x[4:7]+x[1:4]
    if order & 2:
        out[7:11] = x[9:11]+x[7:9]
    return out


def panels():
    source = cases("cross")
    result = {k:[(reorder(x,i),y) for x,y in source]
              for i,k in enumerate(("canonical","facts","pointers","both"))}
    assert result["both"] == cases("reordered")
    result["direct"] = cases("direct")
    for rows in result.values():
        for x,y in rows:
            values = {x[2]:x[3],x[5]:x[6]}
            pointers = {x[7]:x[8],x[9]:x[10]}
            key = pointers.get(x[-2],x[-2])
            assert y == [key,values[key],6]
    return result


def schedule(arm):
    base = cases("train")
    rng = Random(99)
    order = list(range(len(base)))
    for epoch in range(12):
        rng.shuffle(order)
        for i in range(0,len(base),16):
            batch = []
            for k in order[i:i+16]:
                x,y = base[k]
                layout = (epoch+k//2)%3 if arm != "fixed" else 0
                x = reorder(x,layout)
                if arm == "mixed" and (epoch+k//2)%4 == 3:
                    # Direct replay asks for a key, rather than its pointer.
                    # Preserve the desired intermediate and value labels.
                    x[-2] = y[0]
                batch.append((x,y))
            yield batch


def run(seed, arm, panels):
    import torch
    from experiments.v9b_engine.optimizer import Adam
    from experiments.v9b_engine.workload import fixture
    started = perf_counter()
    model,_ = fixture(.03,seed)
    opt = Adam(model,lr=.001)
    forbidden = {tuple(x) for rows in panels.values() for x,y in rows}
    for batch in schedule(arm):
        assert all(tuple(x) not in forbidden for x,y in batch)
        x,y = map(torch.tensor,zip(*batch))
        out = model(torch.cat([x,y[:,:2]],1))
        z = out["logits"][:,-3:]
        loss = torch.nn.functional.cross_entropy(z.reshape(-1,z.size(-1)),y.flatten())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(model.parameters()),1.,foreach=False,error_if_nonfinite=True)
        opt.step(list(opt.params))
    assert set(opt.count.values()) == {192}
    opt.close()
    train_s = perf_counter()-started
    scores = {k:evaluate(model,rows) for k,rows in panels.items()}
    return dict(arm=arm,seed=seed,steps=192,train_s=train_s,elapsed_s=perf_counter()-started,
                scores=scores,memory=memory())


if __name__ == "__main__":
    seed = int(sys.argv[1])
    assert seed in (1211,991)
    print("U_ADMISSION",json.dumps(enter(threads=2)),flush=True)
    tasks = panels()
    arms = ["fixed","varied","mixed"]
    for arm in (arms if seed==1211 else arms[::-1]):
        print("U_ORDER",json.dumps(run(seed,arm,tasks)),flush=True)
