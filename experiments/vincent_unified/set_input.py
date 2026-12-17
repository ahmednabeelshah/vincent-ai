"""Experimental structured-input adapter on the same native random graph.

Both arms encode the same fields with the same learned maps. Neither sees
the answer or an oracle ordering. Only the symmetry of aggregation differs.
This schema-specific experiment is never enabled for free-text prompts.
"""
import json
import sys
from time import perf_counter
from experiments.v9b_engine.resources import enter, memory
from .order_transfer import panels, schedule
from .composition import evaluate


def attach(model, invariant):
    import torch
    from torch import nn
    d = model.d_model
    # Two records per group. One shared nonlinear binding per record type.
    # Encode the query and all response tokens normally via the native model.
    encoders = nn.ModuleList([nn.Sequential(nn.Linear(d*k,d),nn.GELU(),
                                           nn.Linear(d,d),nn.LayerNorm(d))
                              for k in (3,2)])
    model.add_module("structured_records",encoders)
    def records(mod, args, h):
        assert 14 <= h.size(1) <= 16
        outputs = [h[:,:1]]
        for fields,k,encode in zip((h[:,1:7],h[:,7:11]),(3,2),encoders,strict=True):
            z = encode(fields.reshape(len(h),2,k*d))
            if invariant:
                z = z.mean(1,keepdim=True).expand(-1,2,-1)
            outputs.append(z.repeat_interleave(k,dim=1))
        outputs.append(h[:,11:])
        return torch.cat(outputs,dim=1)
    model.embed.register_forward_hook(records)
    return sum(p.numel() for p in encoders.parameters())


def run(seed, invariant, tests):
    import torch
    from experiments.v9b_engine.optimizer import Adam
    from experiments.v9b_engine.workload import fixture
    start = perf_counter()
    m,_ = fixture(.03,seed)
    added = attach(m,invariant)
    opt = Adam(m,lr=.001)
    forbidden = {tuple(x) for v in tests.values() for x,y in v}
    for batch in schedule("mixed"):
        assert all(tuple(x) not in forbidden for x,y in batch)
        x,y = map(torch.tensor,zip(*batch))
        logits = m(torch.cat((x,y[:,:2]),1))["logits"][:,-3:]
        loss = torch.nn.functional.cross_entropy(logits.reshape(-1,logits.size(-1)),y.flatten())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(m.parameters()),1.,foreach=False,error_if_nonfinite=True)
        opt.step(list(opt.params))
    assert set(opt.count.values()) == {192}
    opt.close()
    train_s = perf_counter()-start
    scores = {k:evaluate(m,v) for k,v in tests.items()}
    if invariant:
        assert all(scores[k]==scores["canonical"] for k in ("facts","pointers","both"))
        with torch.no_grad():
            for i in range(0,256,16):
                def predict(key):
                    return m(torch.tensor([x for x,y in tests[key][i:i+16]]))["logits"]
                assert torch.equal(predict("canonical"),predict("both"))
    return dict(seed=seed,invariant=invariant,added=added,steps=192,train_s=train_s,
                elapsed_s=perf_counter()-start,memory=memory(),scores=scores)


if __name__ == "__main__":
    seed = int(sys.argv[1])
    assert seed in (363,709)
    print("U_ADMISSION",json.dumps(enter(threads=2)),flush=True)
    tasks = panels()
    # Novel content control. Both keys carry the same bit. A solution using
    # only the first value and assuming its complement will fail these cases.
    equal = []
    for x,y in tasks["canonical"]:
        x = x[:]
        x[6] = x[3]
        equal.append((x,[y[0],x[3],6]))
    tasks["equal_values"] = equal
    for invariant in ((True,False) if seed==363 else (False,True)):
        print("U_SET",json.dumps(run(seed,invariant,tasks)),flush=True)
