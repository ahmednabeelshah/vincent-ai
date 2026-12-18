"""Bounded public sequential arithmetic transfer diagnostic."""
import json, random, time, os
import torch
from torch.nn import functional as F
from experiments.systematic_generalization import NeuralColumns, encode_inputs, SEEDS
from vincent.factory.contracts import require, process_memory_stats, assert_public_cpu_isolation, stable_digest
from experiments.v9b_engine.resources import ensure

def panel(width, seed, n):
    rng=random.Random(seed)
    rows=set()
    while len(rows)<n:
        rows.add(tuple(sorted((rng.randrange(10**(width-1),10**width),rng.randrange(10**(width-1),10**width)))))
    return sorted(rows)

def tensors(rows,width,sub):
    x=encode_inputs(rows,width)
    if sub: x=x.flip(-1)
    y=torch.tensor([[int(c) for c in str(b-a if sub else a+b).zfill(width+1)[::-1]] for a,b in rows])
    return x,y

@torch.no_grad()
def score(m, data):
    x,y=data
    return float(m(x).argmax(-1).eq(y).all(-1).float().mean())

def run():
    ensure()
    assert_public_cpu_isolation()
    require(os.environ.get("GITHUB_ACTIONS")=="true" and torch.get_num_threads()<=2,"public CI only")
    start=time.monotonic()
    train={}
    fresh={}
    for width in (2,3,4):
        rows=panel(width,82931+width,1280)
        random.Random(38291+width).shuffle(rows)
        train[width]=rows[:1024]
        fresh[width]=rows[1024:]
        require(not set(train[width]) & set(fresh[width]),"overlap")
    results=[]
    for seed in SEEDS:
        for mode in ("two_digit","mixed_length","mixed_replay"):
            m=NeuralColumns("recurrent",seed)
            opt=torch.optim.AdamW(m.parameters(),lr=.003,foreach=False)
            gen=torch.Generator().manual_seed(seed+81)
            pools={(w,s):tensors(train[w],w,s) for w in (2,3) for s in (False,True)}
            positions=0
            for step in range(768):
                sub=step>=512
                width=2 if mode=="two_digit" else 2+step%2
                if mode=="mixed_replay" and sub and step%4==0: sub=False
                x,y=pools[width,sub]
                # Match supervised positions: 12 examples x 3 or 9 x 4.
                idx=torch.randint(len(x),(36//(width+1),),generator=gen)
                opt.zero_grad(set_to_none=True)
                loss=F.cross_entropy(m(x[idx]).flatten(0,1),y[idx].flatten())
                require(bool(torch.isfinite(loss)),"nonfinite")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(),1.)
                opt.step()
                positions+=y[idx].numel()
                if step==511:
                    before={str(w):score(m,tensors(fresh[w],w,False)) for w in (2,3,4)}
                if step%32==0:
                    require(time.monotonic()-start<240 and process_memory_stats()["peak_rss_bytes"]<2**31,"resource cap")
            require(positions==768*36,"position match")
            after={str(w):score(m,tensors(fresh[w],w,False)) for w in (2,3,4)}
            subtraction={str(w):score(m,tensors(fresh[w],w,True)) for w in (2,3,4)}
            results.append(dict(seed=seed,arm=mode,addition_before=before,addition_after=after,subtraction=subtraction,positions=positions))
    print("TRANSFER_RESULT",json.dumps(dict(results=results,updates=4*3*768,positions=4*3*768*36,wall_seconds=time.monotonic()-start,peak_rss_bytes=process_memory_stats()["peak_rss_bytes"],panel_digest=stable_digest(fresh),actual_617m_training=False,private_acceptance=False,auto_promoted=False),sort_keys=True),flush=True)
