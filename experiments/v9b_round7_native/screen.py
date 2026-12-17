"""Fresh native topology (random frozen fixture weights), generated-response screen.
Parent must master old held-out prompts before a paired seed can be evaluated.
No private inputs, checkpoint promotion, or sealed benchmark.
"""
import copy
import json
import random
import resource
import time
import torch
from experiments.v9b_round5.fixture import synthetic
from .exchange import NativeExchange
SEEDS=(13,29,47)
ARMS=("off","self","cross")
WARM=60
STEPS=30

def corpus(tok,seed):
    def row(tag,a,b,op):
        value=a if op.startswith("L") else b
        for c in op[1:]:
            value=1-value if c=="N" else value^b
        q=f"T{tag:02d} {a}{b} {op}?"
        answer="AB"[value]
        enc=tok.encode_chat([dict(role="user",content=q),dict(role="assistant",content=answer)])
        return q,answer,enc
    rng=random.Random(seed)
    tags=list(range(30))
    rng.shuffle(tags)
    train_tags,dev_tags=tags[:20],tags[20:]
    pairs=[(0,0),(0,1),(1,0),(1,1)]
    hold=pairs[seed%4]
    old=[row(t,a,b,"L") for t in train_tags for a,b in pairs]
    current=[row(t,a,b,op) for t in train_tags for a,b in pairs if (a,b)!=hold for op in ("R","LN","LX")]
    retention=[row(t,a,b,"L") for t in dev_tags[:2] for a,b in pairs]
    transfer=[row(t,*hold,op) for t in dev_tags[:2] for op in ("R","LN","LX")]
    composition=[row(t,a,b,"LXN") for t in dev_tags[:2] for a,b in pairs]
    assert not {r[0] for r in old+current}&{r[0] for r in retention+transfer+composition}
    return old,current,retention,transfer,composition

def batch(tok,rows):
    width=max(len(r[2]["input_ids"]) for r in rows)
    x=torch.tensor([r[2]["input_ids"]+[tok.pad_token_id]*(width-len(r[2]["input_ids"])) for r in rows])
    y=torch.tensor([r[2]["labels"]+[-100]*(width-len(r[2]["labels"])) for r in rows])
    return x,y

@torch.no_grad()
def score(m,tok,rows,mode):
    m.eval()
    out=[]
    stop={tok.eos_token_id,tok.special_to_id["<|vincent_end|>"]}
    # Generate without reference answer tokens. Group equal-length prefixes.
    groups={}
    for i,(q,a,enc) in enumerate(rows):
        prefix=tok.encode(tok.render_chat([dict(role="user",content=q)],add_generation_prompt=True))
        assert prefix==enc["input_ids"][:enc["prompt_tokens"]]
        groups.setdefault(len(prefix),[]).append((i,prefix,a))
    bits=[False]*len(rows)
    for group in groups.values():
        x=torch.tensor([g[1] for g in group])
        done=[False]*len(group)
        generated=[[] for _ in group]
        for _ in range(3):
            nxt=m(x,mode=mode)["logits"][:,-1].argmax(-1)
            for i,v in enumerate(nxt.tolist()):
                if not done[i]:
                    done[i]=v in stop
                    if not done[i]:
                        generated[i].append(v)
            x=torch.cat([x,nxt[:,None]],1)
            if all(done):
                break
        for i,(j,_,a) in enumerate(group):
            bits[j]=done[i] and tok.decode(generated[i],skip_special_tokens=True).strip()==a
    return bits

def compare():
    start=time.monotonic()
    report={"scope":"native_topology_synthetic","promotion":False,"warm_updates":WARM,"learning_updates":STEPS,"seeds":[]}
    def guard():
        if time.monotonic()-start>360:
            raise TimeoutError("fixture wall bound")
    for seed in SEEDS:
        guard()
        parent,tok,_=synthetic(seed)
        m=NativeExchange(parent,rank=8)
        old,current,*panels=corpus(tok,seed)
        rng=random.Random(seed+900)
        def draws(pool,n,k):
            return [rng.sample(pool,k) for _ in range(n)]
        warm=draws(old,WARM,8)
        matched=[a+b for a,b in zip(draws(current,STEPS,4),draws(old,STEPS,4))]
        def train(rows,mode,lr):
            m.train()
            opt=torch.optim.AdamW(m.parameters(),lr=lr,foreach=False,fused=False)
            for sample in rows:
                guard()
                x,y=batch(tok,sample)
                opt.zero_grad(set_to_none=True)
                loss=m(x,labels=y,mode=mode)["loss"]
                if not torch.isfinite(loss):
                    raise ValueError("loss")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(),1.,foreach=False,error_if_nonfinite=True)
                opt.step()
        def panel(mode):
            return [score(m,tok,r,mode) for r in panels]
        train(warm,"off",.003)
        before=panel("off")
        record={"seed":seed,"parent":[sum(x) for x in before],"n":[len(x) for x in before],"arms":{}}
        if sum(before[0])!=len(before[0]):
            record["status"]="HOLD_PARENT_NOT_MASTERED"
            report["seeds"].append(record)
            continue
        state=copy.deepcopy(m.state_dict())
        for mode in ARMS:
            m.load_state_dict(state,strict=True)
            tic=time.monotonic()
            train(matched,mode,.001)
            got=panel(mode)
            if mode=="off":
                control=got
            def paired(ref):
                return [dict(wins=sum(b and not a for a,b in zip(x,y)),losses=sum(a and not b for a,b in zip(x,y))) for x,y in zip(ref,got)]
            record["arms"][mode]=dict(correct=[sum(x) for x in got],vs_parent=paired(before),vs_off=paired(control),
                seconds=time.monotonic()-tic,parameters=sum(p.numel() for p in m.parameters()),
                peak_process_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
        record["status"]="COMPLETE"
        report["seeds"].append(record)
    return report
