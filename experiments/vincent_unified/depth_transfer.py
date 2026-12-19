"""Variable-length generation on unseen graph topologies, no depth hint.

Four edges, four distinct keys. Training graphs have two disjoint length-two
chains. Evaluation graphs have one length-four chain. Keys are split by
unordered set before drawing edge order. No output mask or supplied stop.
"""
import json
import sys
from itertools import combinations
from random import Random
from time import perf_counter

from experiments.v9b_engine.resources import enter, memory
from .role_transfer import KEYS


def render(edges, query):
    mapping = dict(edges)
    original = query
    targets = []
    while query in mapping:
        query = mapping[query]
        targets.append(query)
        assert len(targets) <= 4
    a,b,c,d = edges
    return [1,50,*a,51,*b,*c,*d,14,original,5], targets+[6]


def build():
    sets = list(combinations(KEYS,4))
    training = [s for s in sets if sum(s)%2==0]
    rng = Random(602)
    batches = []
    for _ in range(192):
        batch = []
        for s in rng.sample(training,4):
            a,b,c,d = rng.sample(s,4)
            x,y = rng.sample(range(30,34),2)
            edges = [(a,b),(b,x),(c,d),(d,y)]
            rng.shuffle(edges)
            batch.extend(render(edges,q) for q in s)
        batches.append(batch)
    rng = Random(809)
    tests = {d:[] for d in range(1,5)}
    seen = set()
    for s in sets:
        if s in training:
            continue
        for i in range(4):
            a,b,c,d = rng.sample(s,4)
            edges = [(a,b),(b,c),(c,d),(d,30+i)]
            rng.shuffle(edges)
            for depth,q in enumerate((d,c,b,a),1):
                x,y = render(edges,q)
                assert len(y)==depth+1 and x[-2]==q and tuple(x) not in seen
                seen.add(tuple(x))
                tests[depth].append((x,y))
    assert len(seen)==512 and all(tuple(x) not in seen and len(y)<=3
                                  for batch in batches for x,y in batch)
    return batches,tests


def attach(model, uniform):
    import torch
    from torch import nn
    d = model.d_model
    key = nn.Linear(d,d//2,bias=False)
    value = nn.Linear(d,d,bias=False)
    model.add_module("record_key",key)
    model.add_module("record_value",value)
    def attend(mod,args,h):
        # No terminal-class feature. Same projection at every answer step.
        query = torch.cat((h[:,12:13],h[:,14:]),1)
        q,k = [nn.functional.normalize(key(t),dim=-1)
               for t in (query,h[:,[2,5,7,9]])]
        w = (6*(q@k.transpose(-1,-2))).softmax(-1)
        if uniform:
            w = w*0+.25
        read = w @ value(h[:,[3,6,8,10]])
        return torch.cat((h[:,:13],h[:,13:]+read),1)
    model.embed.register_forward_hook(attend)


def evaluate(m,rows):
    import torch
    m.eval()
    total = dict(n=len(rows),first=0,path=0,exact=0,early_stop=0,late_stop=0,
                 correct_path_wrong_stop=0,teacher_path=0)
    with torch.inference_mode():
        for i in range(0,len(rows),32):
            x,y = map(torch.tensor,zip(*rows[i:i+32]))
            # Decode a constant five positions for every graph. Stop is
            # the first 6. A correct suffix after an early stop cannot count.
            ids = x
            for _ in range(5):
                ids = torch.cat((ids,m(ids)["logits"][:,-1].argmax(-1,keepdim=True)),1)
            pred = ids[:,14:14+y.size(1)]
            path = (pred[:,:-1]==y[:,:-1]).all(1)
            early = (pred[:,:-1]==6).any(1)
            late = ~early & (pred[:,-1]!=6)
            forced = m(torch.cat((x,y[:,:-1]),1))["logits"][:,13:-1].argmax(-1)
            total["first"] += int((pred[:,0]==y[:,0]).sum())
            total["path"] += int(path.sum())
            total["exact"] += int((pred==y).all(1).sum())
            total["early_stop"] += int(early.sum())
            total["late_stop"] += int(late.sum())
            total["correct_path_wrong_stop"] += int((path & late).sum())
            total["teacher_path"] += int((forced==y[:,:-1]).all(1).sum())
    return total


def run(seed,uniform,batches,tests):
    import torch
    from experiments.v9b_engine.optimizer import Adam
    from experiments.v9b_engine.workload import fixture,tensors
    m,_ = fixture(.03,seed)
    attach(m,uniform)
    initial = tensors(m.state_dict().items())
    opt = Adam(m,lr=.001)
    start = perf_counter()
    for i,batch in enumerate(batches):
        x,labels = zip(*batch)
        y = torch.tensor([v+[-100]*(3-len(v)) for v in labels])
        inp = torch.cat((torch.tensor(x),y[:,:2]),1)
        z = m(inp)["logits"][:,13:]
        if i==0:
            with torch.no_grad():
                for n in (1,2):
                    other = inp.clone()
                    other[:,13+n:] = 44
                    assert torch.equal(z[:,:n],m(other)["logits"][:,13:13+n])
        loss = torch.nn.functional.cross_entropy(z.reshape(-1,z.size(-1)),y.flatten())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(m.parameters()),1.,foreach=False,error_if_nonfinite=True)
        opt.step(list(opt.params))
    assert set(opt.count.values()) == {192}
    opt.close()
    train = perf_counter()-start
    return dict(seed=seed,uniform=uniform,initial=initial,train_s=train,steps=192,
                scores={k:evaluate(m,v) for k,v in tests.items()},
                elapsed_s=perf_counter()-start,memory=memory())


if __name__ == "__main__":
    seed = int(sys.argv[1])
    assert seed in (319,871)
    print("U_ADMISSION",json.dumps(enter(threads=2)),flush=True)
    batches,tests = build()
    results = []
    for uniform in ((True,False) if seed==319 else (False,True)):
        result = run(seed,uniform,batches,tests)
        print("U_DEPTH",json.dumps(result),flush=True)
        results.append(result)
    assert results[0]["initial"] == results[1]["initial"]
