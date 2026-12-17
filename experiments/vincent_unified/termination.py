"""Learn continuation locally. No oracle depth, class mask, decoding constraint
or forced stop. Same examples, updates, initial graph and greedy evaluation.
"""
import json
import sys
from time import perf_counter

from experiments.v9b_engine.resources import enter, memory
from .depth_transfer import attach, build, evaluate


def model_for(seed, local):
    import torch
    from torch import nn
    from experiments.v9b_engine.workload import fixture

    class Student(nn.Module):
        def __init__(self):
            super().__init__()
            self.native = fixture(.03,seed)[0]
            attach(self.native,False)
            self.stop = nn.Linear(self.native.d_model,1)
            self.vocab_size = self.native.vocab_size

        def forward(self,ids):
            z = self.native(ids)["logits"]
            # Query at the first answer, then the previous generated symbol.
            # No lookahead. Raw embedding lookup bypasses the record hook.
            tokens = torch.cat([ids[:,12:13],ids[:,14:]],1)
            features = nn.functional.embedding(tokens,self.native.embed.weight)
            halt = self.stop(features)
            ans = z[:,13:]
            other = torch.cat([ans[:,:,:6],ans[:,:,7:]],-1)
            if local:
                # Makes p(stop) = sigmoid(halt), independently of how many
                # continuation tokens are plausible. All logits compete freely.
                score = torch.logsumexp(other,dim=-1,keepdim=True)+halt
            else:
                # Preserve dense baseline while keeping optimizer scope equal.
                score = ans[:,:,6:7]+0*halt
            merged = torch.cat([ans[:,:,:6],score,ans[:,:,7:]],-1)
            return {"logits":torch.cat([z[:,:13],merged],1)}
    return Student()


def train(seed,local,batches,tests):
    import torch
    from experiments.v9b_engine.optimizer import Adam
    from experiments.v9b_engine.workload import tensors
    model = model_for(seed,local)
    initial = tensors(model.state_dict().items())
    opt = Adam(model,lr=.001)
    start = perf_counter()
    for i,batch in enumerate(batches):
        x,labels = zip(*batch)
        y = torch.tensor([v+[-100]*(3-len(v)) for v in labels])
        inp = torch.cat((torch.tensor(x),y[:,:2]),1)
        z = model(inp)["logits"][:,13:]
        if i==0:
            with torch.no_grad():
                for k in (1,2):
                    other = inp.clone()
                    other[:,13+k:] = 47
                    assert torch.equal(z[:,:k],model(other)["logits"][:,13:13+k])
                if local:
                    q = torch.cat([inp[:,12:13],inp[:,14:]],1)
                    p = model.stop(nn_raw(model,q)).sigmoid().squeeze(-1)
                    torch.testing.assert_close(z.softmax(-1)[:,:,6],p,rtol=1e-5,atol=1e-6)
        loss = torch.nn.functional.cross_entropy(z.reshape(-1,z.size(-1)),y.flatten())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(model.parameters()),1.,foreach=False,error_if_nonfinite=True)
        opt.step(list(opt.params))
    assert set(opt.count.values()) == {192}
    opt.close()
    train_s = perf_counter()-start
    scores = {k:evaluate(model,v) for k,v in tests.items()}
    return dict(seed=seed,local=local,initial=initial,train_s=train_s,steps=192,scores=scores,
                elapsed_s=perf_counter()-start,memory=memory())


def nn_raw(model,ids):
    from torch.nn.functional import embedding
    return embedding(ids,model.native.embed.weight)


if __name__ == "__main__":
    seed = int(sys.argv[1])
    assert seed in (401,967)
    print("U_ADMISSION",json.dumps(enter(threads=2)),flush=True)
    batches,tests = build()
    results = []
    for local in ((True,False) if seed==401 else (False,True)):
        result = train(seed,local,batches,tests)
        print("U_STOP",json.dumps(result),flush=True)
        results.append(result)
    assert results[0]["initial"] == results[1]["initial"]
