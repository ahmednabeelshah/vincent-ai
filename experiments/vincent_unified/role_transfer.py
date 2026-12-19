"""Public synthetic challenge with disjoint sets and changing symbol roles.

Two matched arms. At equal initialization both gates interpolate at 0.5.
Only the context arm receives learned attention mass by record type.
No teacher token used for generation. No real data or persistence.
"""
from itertools import combinations
import json
from random import Random
import sys
import time
from experiments.v9b_engine.resources import enter, memory

KEYS = tuple(range(16, 24))


def sample(keys, rng, *, equal=False):
    a,b,c,d = rng.sample(keys,4)
    v,w = rng.sample(range(30,34),2)
    facts = [(a,v), (b,v if equal else w)]
    targets = rng.sample([a,b],2)
    links = [(c,targets[0]),(d,targets[0] if equal else targets[1])]
    prefix = [1,50,*facts[0],51,*facts[1],*links[0],*links[1],14]
    # Labels are computed by a symbolic oracle only in the data generator.
    return [(prefix+[q,5],[k,dict(facts)[k],6]) for q in (a,b,c,d)
            for k in [dict(links).get(q,q)]]


def split():
    all_sets = list(combinations(KEYS,4))
    train = [s for s in all_sets if sum(s)%2==0]
    held = [s for s in all_sets if sum(s)%2==1]
    assert len(train)==38 and len(held)==32 and not set(train)&set(held)
    rng = Random(8802)
    batches = []
    for _ in range(192):
        batch = [row for s in rng.sample(train,4) for row in sample(s,rng)]
        rng.shuffle(batch)
        batches.append(batch)
    for pos in (2,5,7,9):
        assert {x[pos] for batch in batches for x,y in batch} == set(KEYS)
    tests = {}
    used = set()
    rng = Random(9907)
    for tag in ("permutation","collapsed"):
        groups = []
        for s in held:
            for _ in range(4):
                while True:
                    g = sample(s,rng,equal=tag=="collapsed")
                    prefix = tuple(g[0][0][:-2])
                    if prefix not in used:
                        used.add(prefix)
                        break
                groups.append(g)
        tests[tag] = [row for g in groups for row in g]
    assert all(tuple(x[:-2]) not in used for batch in batches for x,y in batch)
    return batches, tests


def bind(model, contextual):
    import torch
    from torch import nn
    d = model.d_model
    proj = nn.Linear(d,d//2,bias=False)
    value = nn.Linear(d,d,bias=False)
    gate = nn.Linear(d+2,1)
    nn.init.zeros_(gate.weight)
    nn.init.zeros_(gate.bias)
    model.add_module("role_query",proj)
    model.add_module("role_value",value)
    model.add_module("role_gate",gate)

    def attend(mod,args,h):
        assert 14 <= h.size(1) <= 16
        query = torch.cat((h[:,12:13],h[:,14:]),1)
        keys = h[:,[2,5,7,9]]
        q,k = [nn.functional.normalize(proj(x),dim=-1) for x in (query,keys)]
        weights = (6*(q @ k.transpose(-2,-1))).softmax(-1)
        read = weights @ value(h[:,[3,6,8,10]])
        # Same position feature in both arms. Previous generated symbols
        # may have a different role from the initial query.
        first = torch.zeros_like(weights[:,:,:1])
        first[:,0] = 1
        mass = 2*weights[:,:,:2].sum(-1,keepdim=True)-1
        if not contextual:
            mass = mass*0
        skip = gate(torch.cat((query,8*first,8*mass),-1)).sigmoid()
        return torch.cat((h[:,:13], h[:,13:]+torch.lerp(read,value(query),skip)),1)
    model.embed.register_forward_hook(attend)
    return gate


def score(m,rows):
    import torch
    m.eval()
    with torch.inference_mode():
        pieces = []
        for i in range(0,len(rows),32):
            x,y = map(torch.tensor, zip(*rows[i:i+32]))
            for _ in range(3):
                step = m(x)["logits"][:,-1].argmax(-1,keepdim=True)
                x = torch.cat((x,step),1)
            pieces.append(x[:,-3:]==y)
        hit = torch.cat(pieces)
        exact = hit.all(1).reshape(-1,4)
        return dict(n=len(rows),first=int(hit[:,0].sum()),value_stop=int(hit[:,1:].all(1).sum()),
                    exact=int(exact.sum()),direct=int(exact[:,:2].sum()),
                    indirect=int(exact[:,2:].sum()),all_four=int(exact.all(1).sum()))


def trial(seed,contextual,batches,tests):
    import torch
    from experiments.v9b_engine.optimizer import Adam
    from experiments.v9b_engine.workload import fixture, tensors
    m,_ = fixture(.03,seed)
    gate = bind(m,contextual)
    initial = tensors(m.state_dict().items())
    opt = Adam(m,lr=.001)
    start = time.perf_counter()
    for i,batch in enumerate(batches):
        x,y = map(torch.tensor,zip(*batch))
        inp = torch.cat((x,y[:,:2]),1)
        z = m(inp)["logits"][:,-3:]
        if i==0:
            with torch.no_grad():
                for n in (1,2):
                    changed = inp.clone()
                    changed[:,13+n:] = 47
                    assert torch.equal(z[:,:n],m(changed)["logits"][:,-3:][:,:n])
        loss = torch.nn.functional.cross_entropy(z.reshape(-1,z.size(-1)),y.flatten())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(m.parameters()),1.,foreach=False,error_if_nonfinite=True)
        opt.step(list(opt.params))
    assert set(opt.count.values()) == {192}
    opt.close()
    train = time.perf_counter()-start
    result = {k:score(m,v) for k,v in tests.items()}
    # Post-training intervention on the same weights. Never tune against this.
    if contextual:
        with torch.no_grad():
            gate.weight[0,-1] = 0
        ablated = {k:score(m,v) for k,v in tests.items()}
    else:
        ablated = None
    return dict(contextual=contextual,seed=seed,steps=192,initial=initial,train_s=train,
                elapsed_s=time.perf_counter()-start,scores=result,mass_removed=ablated,memory=memory())


if __name__ == "__main__":
    seed = int(sys.argv[1])
    assert seed in (341,913)
    print("U_ADMISSION",json.dumps(enter(threads=2)),flush=True)
    batches,tests = split()
    results = []
    for flag in ((True,False) if seed==341 else (False,True)):
        row = trial(seed,flag,batches,tests)
        print("U_ROLE",json.dumps(row),flush=True)
        results.append(row)
    assert results[0]["initial"]==results[1]["initial"]
