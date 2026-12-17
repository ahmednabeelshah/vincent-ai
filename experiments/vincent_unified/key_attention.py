"""Structured prompts only. Shared neural key/query projection vs pooled control.
The field layout is provided, never an answer, ordering or selected record.
"""
import json
from time import perf_counter
from experiments.v9b_engine.resources import enter, memory
from .order_transfer import panels, schedule
from .composition import evaluate


def bind(model, uniform):
    import torch
    from torch import nn
    d = model.d_model
    proj = nn.Linear(d, d//2, bias=False)
    value = nn.Linear(d, d, bias=False)
    model.add_module("field_projection",proj)
    model.add_module("field_value",value)
    def attend(mod, args, h):
        # All four records are visible before the query. At the first decision
        # use the requested symbol. Later steps use the previous generated token.
        assert 14 <= h.size(1) <= 16
        fields = h[:,[2,5,7,9]]
        content = h[:,[3,6,8,10]]
        query = torch.cat([h[:,12:13],h[:,14:]],1)
        q,k = [torch.nn.functional.normalize(proj(t),dim=-1) for t in (query,fields)]
        weights = (6*(q @ k.transpose(-2,-1))).softmax(-1)
        if uniform:
            weights = weights*0+.25
        output = h[:,13:]+weights @ value(content)
        return torch.cat([h[:,:13],output],1)
    model.embed.register_forward_hook(attend)
    return proj.weight.numel()+value.weight.numel()


def tasks():
    t = panels()
    # Cross assignments unseen in training, without changing the answer rule.
    for name in ("equal_values","equal_pointers","both_equal"):
        out = []
        for x,_ in t["canonical"]:
            x = x[:]
            if name != "equal_pointers":
                x[6] = x[3]
            if name != "equal_values":
                x[10] = x[8]
            mid = {12:x[8],13:x[10]}[x[12]]
            out.append((x,[mid,{10:x[3],11:x[6]}[mid],6]))
        assert len({tuple(x) for x,y in out}) == 256
        t[name] = out
    return t


def run(seed, uniform, tests):
    import torch
    from experiments.v9b_engine.optimizer import Adam
    from experiments.v9b_engine.workload import fixture
    start = perf_counter()
    m,_ = fixture(.03,seed)
    added = bind(m,uniform)
    opt = Adam(m,lr=.001)
    forbidden = {tuple(x) for v in tests.values() for x,y in v}
    for i,batch in enumerate(schedule("mixed")):
        if i >= 96:
            break
        assert all(tuple(x) not in forbidden for x,y in batch)
        x,y = map(torch.tensor,zip(*batch))
        inp = torch.cat((x,y[:,:2]),1)
        z = m(inp)["logits"][:,-3:]
        if not i:
            with torch.no_grad():
                changed = inp.clone()
                changed[:,14:] = 44
                assert torch.equal(z[:,0],m(changed)["logits"][:,-3])
                changed = inp.clone()
                changed[:,15:] = 47
                assert torch.equal(z[:,1],m(changed)["logits"][:,-2])
        loss = torch.nn.functional.cross_entropy(z.reshape(-1,z.size(-1)),y.flatten())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(m.parameters()),1.,foreach=False,error_if_nonfinite=True)
        opt.step(list(opt.params))
    assert set(opt.count.values()) == {96}
    opt.close()
    train_s = perf_counter()-start
    scores = {k:evaluate(m,v) for k,v in tests.items()}
    return dict(seed=seed,uniform=uniform,added=added,steps=96,train_s=train_s,
                elapsed_s=perf_counter()-start,memory=memory(),scores=scores)


if __name__ == "__main__":
    print("U_ADMISSION",json.dumps(enter(threads=2)),flush=True)
    tests = tasks()
    for seed in (174,827):
        for uniform in ((True,False) if seed==174 else (False,True)):
            print("U_KEY",json.dumps(run(seed,uniform,tests)),flush=True)
