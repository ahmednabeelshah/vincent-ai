"""Research-only decoding screen. Unmodified reference remains authoritative.

Identical trained weights, same raw logits. Test whether early halting reflects
binary probability or competition with many individually unlikely symbols.
No length rule, threshold search, known terminal IDs besides the stop token,
forced continuation, symbolic decoding or modification of the evaluator.
"""
import json
from random import Random
from itertools import combinations
import sys
from time import perf_counter
from experiments.v9b_engine.resources import enter, memory
from .termination import model_for
from .depth_transfer import build, render, evaluate, KEYS


def fresh(previous):
    # Deny even edge-order permutations of previously evaluated graphs.
    def identity(x):
        return tuple(sorted((x[i],x[i+1]) for i in (2,5,7,9)))
    denied = {identity(x) for x,y in previous[1]}
    panels = {d:[] for d in range(1,5)}
    rng = Random(61743)
    for keys in combinations(KEYS,4):
        if sum(keys)%2 == 0:
            continue
        for terminal in range(30,34):
            for _ in range(64):
                a,b,c,d = rng.sample(keys,4)
                edges = [(a,b),(b,c),(c,d),(d,terminal)]
                if tuple(sorted(edges)) not in denied:
                    break
            else:
                raise ValueError("graph capacity")
            denied.add(tuple(sorted(edges)))
            rng.shuffle(edges)
            for depth,key in enumerate((d,c,b,a),1):
                x,y = render(edges,key)
                assert len(y)==depth+1
                panels[depth].append((x,y))
    assert len(denied)==256 and all(len(rows)==128 for rows in panels.values())
    return panels


def run(seed,batches,tests):
    import torch
    from experiments.v9b_engine.optimizer import Adam
    from experiments.v9b_engine.workload import tensors

    class BinaryDecision(torch.nn.Module):
        def __init__(self,student):
            super().__init__()
            self.student = student

        def forward(self,ids):
            native = self.student(ids)["logits"]
            z = native[:,13:]
            other = torch.cat((z[:,:,:6],z[:,:,7:]),-1)
            # Stop iff its log-odds beat zero, else take the highest-scored
            # continuation. This returns decision scores, not calibrated logits.
            odds = z[:,:,6:7]-torch.logsumexp(other,-1,keepdim=True)
            score = other.amax(-1,keepdim=True)+odds
            out = torch.cat((z[:,:,:6],score,z[:,:,7:]),-1)
            # Prefix positions are never scored. Preserve native logits there.
            return {"logits":torch.cat((native[:,:13],out),1)}

    m = model_for(seed,True)
    opt = Adam(m,lr=.001)
    start = perf_counter()
    for batch in batches:
        x,labels = zip(*batch)
        y = torch.tensor([v+[-100]*(3-len(v)) for v in labels])
        inp = torch.cat((torch.tensor(x),y[:,:2]),1)
        z = m(inp)["logits"][:,13:]
        loss = torch.nn.functional.cross_entropy(z.reshape(-1,z.size(-1)),y.flatten())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(m.parameters()),1.,foreach=False,error_if_nonfinite=True)
        opt.step(list(opt.params))
    assert set(opt.count.values())=={192}
    opt.close()
    train_s = perf_counter()-start
    pin = tensors(m.state_dict().items())
    outputs = {}
    for policy,net in (("joint_argmax",m),("binary_then_content",BinaryDecision(m))):
        outputs[policy] = {d:evaluate(net,v) for d,v in tests.items()}
        assert tensors(m.state_dict().items())==pin
    return dict(seed=seed,steps=192,train_s=train_s,synthetic_state=pin,scores=outputs,
                elapsed_s=perf_counter()-start,memory=memory())


if __name__=="__main__":
    seed = int(sys.argv[1])
    assert seed in (1103,1327)
    print("U_ADMISSION",json.dumps(enter(threads=2)),flush=True)
    batches,old = build()
    print("U_BINARY",json.dumps(run(seed,batches,fresh(old))),flush=True)
