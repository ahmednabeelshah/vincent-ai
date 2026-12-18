"""Native-shaped, public-only history-dependent reasoning counterexample.

Learned persistent origin-conditioned retrieval vs matched reset control.
No oracle during decoding; initial query and model-generated state only.
All targets and graph construction are synthetic. Not a native-weight claim.
"""
import json
import sys
from itertools import combinations
from random import Random
from time import perf_counter
from experiments.v9b_engine.resources import enter, memory
from experiments.v9b_engine.workload import fixture, tensors, digest

KEYS = tuple(range(16,24))
NEUTRAL, STOP = 15, 6
SEEDS = (1831, 1993)
UPDATES = 128

def graph(keys, depth, rng):
    a,b,c,d,e = rng.sample(keys,5)
    u,v = rng.sample(range(30,34),2)
    chain = [c,d,e][:depth-1]
    fork = chain[-1]
    edges = [(a,NEUTRAL,c),(b,NEUTRAL,c)]
    edges += [(s,NEUTRAL,t) for s,t in zip(chain,chain[1:])]
    edges += [(fork,a,u),(fork,b,v)]
    for unused in [d,e][depth-2:]:
        edges.append((unused,NEUTRAL,rng.randrange(30,34)))
    assert len(edges)==6
    rng.shuffle(edges)
    prefix = [1]+[x for record in edges for x in record]
    return prefix, [(a,chain+[u,STOP]),(b,chain+[v,STOP])]

def split():
    train = [s for s in combinations(KEYS,5) if sum(s)%2==0]
    held = [s for s in combinations(KEYS,5) if sum(s)%2==1]
    assert train and held and not set(train)&set(held)
    r=Random(29031)
    batches=[]
    for _ in range(UPDATES):
        batch=[]
        for s in r.sample(train,3):
            prefix, pairs=graph(s,r.choice((2,3)),r)
            for origin, targets in pairs:
                for state,target in zip([origin]+targets[:-1],targets,strict=True):
                    batch.append((prefix,origin,state,target))
        r.shuffle(batch)
        batches.append(batch)
    panels={2:[],3:[],4:[]}
    r=Random(38331)
    seen=set()
    for depth in panels:
        for s in held:
            for _ in range(2):
                while True:
                    prefix,pairs=graph(s,depth,r)
                    signature=tuple(sorted(tuple(prefix[j:j+3]) for j in range(1,19,3)))
                    if signature not in seen:
                        seen.add(signature)
                        break
                panels[depth].append((prefix,pairs))
    assert all(len(pairs[0][1])==depth+1 for depth,rows in panels.items() for _,pairs in rows)
    return batches,panels

def bind(model, persistent):
    import torch
    from torch import nn
    d=model.d_model
    key=nn.Linear(d,d//2,bias=False)
    tag=nn.Linear(d,d//2,bias=False)
    val=nn.Linear(d,d,bias=False)
    gate=nn.Linear(2*d,1)
    for name,module in (("history_key",key),("history_tag",tag),
                        ("history_value",val),("history_gate",gate)):
        model.add_module(name,module)
    def attend(mod,args,h):
        assert h.shape[1]==22
        norm=lambda x: nn.functional.normalize(x,dim=-1)
        state=h[:,20:21]
        origin=h[:,19:20]
        q,k=norm(key(state)),norm(key(h[:,1:19:3]))
        o,t=norm(tag(origin)),norm(tag(h[:,2:19:3]))
        # All six records compete; no symbolic lookup or oracle masks.
        score=8*(q@k.transpose(-1,-2))+4*(o@t.transpose(-1,-2))
        read=score.softmax(-1)@val(h[:,3:19:3])
        skip=gate(torch.cat((state,origin),-1)).sigmoid()
        return torch.cat((h[:,:21],h[:,21:]+torch.lerp(read,val(state),skip)),1)
    model.embed.register_forward_hook(attend)

def ids(prefix, origin, state, persistent):
    return prefix+[origin if persistent else NEUTRAL,state,5]

def evaluate(model, rows, persistent, swap=False):
    import torch
    model.eval()
    total={"n":0,"exact":0,"path":0,"both":0,"premature_stop":0,
           "fork_value":0,"correct_stop":0,"opposite_fork_value":0}
    examples=[]
    for prefix,pairs in rows:
        for i,(origin,target) in enumerate(pairs):
            # Intervene only on the memory input at the shared fork.
            examples.append((prefix,origin,pairs[1-i][0],target))
    with torch.inference_mode():
        for offset in range(0,len(examples),32):
            batch=examples[offset:offset+32]
            state=[row[1] for row in batch]
            targets=[row[3] for row in batch]
            predictions=[]
            for step in range(5):
                # Intervention time is fixed by the synthetic panel, only
                # in this diagnostic; ordinary generation has no depth hint.
                use_swap=swap and step==len(targets[0])-2
                inputs=torch.tensor([ids(p,other if use_swap else o,s,persistent)
                                     for (p,o,other,_),s in zip(batch,state,strict=True)])
                state=model(inputs)["logits"][:,-1].argmax(-1).tolist()
                predictions.append(state)
            for i,pred in enumerate(zip(*predictions)):
                truth=targets[i]
                pred=pred[:len(truth)]
                hit=list(pred)==truth
                total["n"]+=1
                total["exact"]+=int(hit)
                total["path"]+=int(list(pred[:-1])==truth[:-1])
                total["premature_stop"]+=int(STOP in pred[:-1])
                total["fork_value"]+=int(pred[-2]==truth[-2])
                total["opposite_fork_value"]+=int(pred[-2]==targets[i^1][-2])
                total["correct_stop"]+=int(pred[-1]==STOP)
                if i%2==0:
                    previous=hit
                else:
                    total["both"]+=int(previous and hit)
    return total

def trial(seed,persistent,batches,panels):
    import torch
    from experiments.v9b_engine.optimizer import Adam
    m,_=fixture(.03,seed)
    torch.manual_seed(seed+70000)
    bind(m,persistent)
    initial=tensors(m.state_dict().items())
    opt=Adam(m,lr=.001)
    start=perf_counter()
    tokens=0
    for batch in batches:
        x=torch.tensor([ids(p,o,s,persistent) for p,o,s,_ in batch])
        y=torch.tensor([t for _,_,_,t in batch])
        z=m(x)["logits"][:,-1]
        loss=torch.nn.functional.cross_entropy(z,y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(m.parameters()),1.,foreach=False,error_if_nonfinite=True)
        opt.step(list(opt.params))
        tokens+=x.numel()
    assert set(opt.count.values())=={UPDATES}
    opt.close()
    train_s=perf_counter()-start
    pin=tensors(m.state_dict().items())
    scores={d:evaluate(m,rows,persistent) for d,rows in panels.items()}
    intervention={d:evaluate(m,rows,persistent,swap=True) for d,rows in panels.items()}
    assert tensors(m.state_dict().items())==pin
    # Reset has identical input at convergence, and greedy generation
    # therefore cannot answer both counterfactuals correctly.
    if not persistent:
        assert all(row["both"]==0 for row in scores.values())
    return dict(seed=seed,persistent=persistent,initial=initial,updates=UPDATES,
                input_tokens=tokens,parameters=sum(p.numel() for p in m.parameters()),
                train_s=train_s,scores=scores,swapped=intervention,
                elapsed_s=perf_counter()-start,memory=memory())

if __name__=="__main__":
    seed=int(sys.argv[1])
    assert seed in SEEDS
    print("U_ADMISSION",json.dumps(enter(threads=2)),flush=True)
    batches,panels=split()
    print("U_HISTORY_DATA",digest([batches,panels]),flush=True)
    results=[]
    for arm in ((False,True) if seed==SEEDS[0] else (True,False)):
        result=trial(seed,arm,batches,panels)
        print("U_HISTORY",json.dumps(result),flush=True)
        results.append(result)
    for key in ("initial","updates","input_tokens","parameters"):
        assert results[0][key]==results[1][key],key
