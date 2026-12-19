"""Paired rollout on a restricted Markov lookup task, synthetic only.

A fresh query uses the previous prediction as the state. No graph traversal,
oracle value classification or forced length in either neural decoder.
"""
import json
import sys
from itertools import combinations
from random import Random
from time import perf_counter
from experiments.v9b_engine.resources import enter, memory
from .depth_transfer import build, render, KEYS
from .termination import model_for
from .continuation_screen import fresh


def third_panel(old):
    previous = fresh(old)
    def graph(x):
        return tuple(sorted((x[j],x[j+1]) for j in (2,5,7,9)))
    deny = {graph(x) for rows in (old[1],previous[1]) for x,y in rows}
    assert len(deny)==256
    tests = {d:[] for d in range(1,5)}
    rng = Random(2304)
    for keys in combinations(KEYS,4):
        if sum(keys)%2==0:
            continue
        for v in range(30,34):
            for _ in range(64):
                a,b,c,d = rng.sample(keys,4)
                edges = [(a,b),(b,c),(c,d),(d,v)]
                if tuple(sorted(edges)) not in deny:
                    break
            else:
                raise ValueError("graph capacity")
            deny.add(tuple(sorted(edges)))
            rng.shuffle(edges)
            for depth,q in enumerate((d,c,b,a),1):
                tests[depth].append(render(edges,q))
    assert len(deny)==384
    return tests


def decode(model,rows,stationary):
    import torch
    from collections import Counter
    counts = Counter()
    hits = []
    with torch.inference_mode():
        for i in range(0,len(rows),32):
            x,y = map(torch.tensor,zip(*rows[i:i+32]))
            query = x
            steps = []
            for _ in range(5):
                pick = model(query)["logits"][:,-1].argmax(-1,keepdim=True)
                steps.append(pick)
                if stationary:
                    query = torch.cat((x[:,:12],pick,x[:,13:14]),1)
                else:
                    query = torch.cat((query,pick),1)
            pred = torch.cat(steps,1)
            for target,answer in zip(y.tolist(),pred.tolist(),strict=True):
                error = next((j for j,t in enumerate(target) if answer[j]!=t),None)
                counts["n"] += 1
                hits.append(error is None)
                if error is None:
                    counts["exact"] += 1
                    continue
                p = answer[error]
                counts["first_error_step_"+str(error+1)] += 1
                # Post-hoc failure categories only. No decisions depend on these.
                if p==6:
                    counts["stop_first"] += 1
                elif 30<=p<34 and error<len(target)-2:
                    counts["premature_value_first"] += 1
                elif p in KEYS:
                    counts["wrong_key_first"] += 1
                else:
                    counts["other_first"] += 1
                if 6 in answer[:len(target)-1]:
                    counts["any_early_stop"] += 1
    return dict(counts),hits


def run(seed):
    import torch
    from experiments.v9b_engine.optimizer import Adam
    from experiments.v9b_engine.workload import tensors
    batches,old = build()
    tests = third_panel(old)
    m = model_for(seed,True)
    opt = Adam(m,lr=.001)
    start = perf_counter()
    for batch in batches:
        x,targets = zip(*batch)
        y = torch.tensor([v+[-100]*(3-len(v)) for v in targets])
        inp = torch.cat((torch.tensor(x),y[:,:2]),1)
        z = m(inp)["logits"][:,13:]
        loss = torch.nn.functional.cross_entropy(z.reshape(-1,z.size(-1)),y.flatten())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(m.parameters()),1.,foreach=False,error_if_nonfinite=True)
        opt.step(list(opt.params))
    assert set(opt.count.values())=={192}
    opt.close()
    train_s = perf_counter()-start
    m.eval()
    pin = tensors(m.state_dict().items())
    scores = {}
    for d,rows in tests.items():
        ref,a = decode(m,rows,False)
        new,b = decode(m,rows,True)
        assert ref["n"]==new["n"]==128
        scores[d] = dict(reference=ref,stationary=new,
                         wins=sum(y and not x for x,y in zip(a,b,strict=True)),
                         losses=sum(x and not y for x,y in zip(a,b,strict=True)))
    assert tensors(m.state_dict().items())==pin
    return dict(seed=seed,steps=192,train_s=train_s,synthetic_state=pin,scores=scores,
                elapsed_s=perf_counter()-start,memory=memory())


if __name__=="__main__":
    seed = int(sys.argv[1])
    assert seed in (1481,1567)
    print("U_ADMISSION",json.dumps(enter(threads=2)),flush=True)
    print("U_STATE",json.dumps(run(seed)),flush=True)
