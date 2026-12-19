"""Distinct native fixture: two mastered old rules, four new rules, domain-wise AdamW constraints."""
import copy,random,time,resource
from collections import Counter
import torch
from experiments.v9b_round5.fixture import synthetic
from experiments.v9b_round7_native.screen import batch
from .protection import step

SEEDS=(17,31,59)
MODES=("control","pooled","multi","backtrack")
WARM=100
STEPS=30

def panels(tok,seed):
    def row(tag,a,b,op):
        v=a if op[0]=="L" else b
        for c in op[1:]:
            v=1-v if c=="N" else v^(b if op[0]=="L" else a)
        q=f"Q{tag:02d} {a}{b} {op}?"
        ans="AB"[v]
        enc=tok.encode_chat([dict(role="user",content=q),dict(role="assistant",content=ans)])
        return q,ans,enc
    rng=random.Random(seed)
    tags=list(range(40));rng.shuffle(tags)
    tr,te=tags[:30],tags[30:33]
    pairs=[(0,0),(0,1),(1,0),(1,1)]
    old=[[row(t,a,b,op) for t in tr for a,b in pairs] for op in ("L","R")]
    hold=pairs[seed%4]
    new=[row(t,a,b,op) for t in tr for a,b in pairs if (a,b)!=hold for op in ("LN","RN","LX","RX")]
    ret=[[row(t,a,b,op) for t in te for a,b in pairs] for op in ("L","R")]
    transfer=[row(t,*hold,op) for t in te for op in ("LN","RN","LX","RX")]
    composition=[row(t,a,b,op) for t in te for a,b in pairs for op in ("LXN","RXN")]
    assert not {r[0] for r in old[0]+old[1]+new}&{r[0] for r in ret[0]+ret[1]+transfer+composition}
    return old,new,ret+[transfer,composition]

@torch.no_grad()
def score(m,tok,rows):
    from experiments.v9b_round7_native.screen import score as generate
    # Reuse only the fixed generation implementation, not the prior experiment.
    class View:
        def eval(self): m.eval()
        def __call__(self,x,mode): return m(x)
    return generate(View(),tok,rows,"off")

def run():
    begin=time.monotonic()
    report=dict(scope="native_topology_synthetic",promotion=False,seeds=[],warm=WARM,steps=STEPS)
    for seed in SEEDS:
        m,tok,_=synthetic(seed)
        old,new,tests=panels(tok,seed)
        rng=random.Random(seed+300)
        opt=torch.optim.AdamW(m.parameters(),lr=.003,foreach=False,fused=False)
        def guard():
            if time.monotonic()-begin>420: raise TimeoutError("fixture bound")
        for _ in range(WARM):
            guard()
            x,y=batch(tok,rng.sample(old[0],4)+rng.sample(old[1],4))
            m.train();opt.zero_grad(set_to_none=True)
            m(x,labels=y)["loss"].backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
        base=[score(m,tok,r) for r in tests]
        rec=dict(seed=seed,parent=[sum(x) for x in base],n=[len(x) for x in base],arms={})
        report["seeds"].append(rec)
        if any(not all(x) for x in base[:2]):
            rec["status"]="HOLD_PARENT_NOT_MASTERED"
            continue
        state=copy.deepcopy(m.state_dict())
        draws=[(rng.sample(new,4),rng.sample(old[0],2),rng.sample(old[1],2)) for _ in range(STEPS)]
        for mode in MODES:
            m.load_state_dict(state,strict=True)
            opt=torch.optim.AdamW(m.parameters(),lr=.001,foreach=False,fused=False)
            tic=time.monotonic(); stats=Counter()
            m.train()
            for draw in draws:
                guard()
                info=step(m,opt,[batch(tok,r) for r in draw],mode)
                stats.update(info)
            got=[score(m,tok,r) for r in tests]
            if mode=="control": control=got
            def paired(ref):
                return [dict(wins=sum(b and not a for a,b in zip(x,y)),losses=sum(a and not b for a,b in zip(x,y))) for x,y in zip(ref,got)]
            rec["arms"][mode]=dict(correct=[sum(x) for x in got],vs_parent=paired(base),vs_control=paired(control),
                stats=dict(stats),seconds=time.monotonic()-tic,peak_process_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
        rec["status"]="COMPLETE"
    return report
