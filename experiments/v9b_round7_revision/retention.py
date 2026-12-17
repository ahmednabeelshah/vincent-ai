"""Seed59 remediation diagnostic and fresh-seed controlled continuation.
Fixed balanced warm schedule; qualification separate from final test tags.
No tuning on final generated answers."""
import copy,random,time,resource
from collections import Counter
import torch
from experiments.v9b_round5.fixture import synthetic
from experiments.v9b_round7_native.screen import batch
from experiments.v9b_round7_learning.retention_screen import score,panels as old_panels
from .constraint import step

SEEDS=(59,71,82,96)
WARM=160
STEPS=30
def panels(tok,seed):
    def row(tag,a,b,op):
        v=a if op[0]=="L" else b
        for c in op[1:]:v=1-v if c=="N" else v^(b if op[0]=="L" else a)
        q=f"Q{tag:02d} {a}{b} {op}?"
        ans="AB"[v]
        return q,ans,tok.encode_chat([dict(role="user",content=q),dict(role="assistant",content=ans)])
    rng=random.Random(seed);tags=list(range(40));rng.shuffle(tags)
    tr,qual,te=tags[:30],tags[33:36],tags[36:39]
    pairs=[(0,0),(0,1),(1,0),(1,1)];hold=pairs[seed%4]
    old=[[[row(t,a,b,op) for t in tr] for a,b in pairs] for op in ("L","R")]
    replay=[[r for pool in domain for r in pool] for domain in old]
    new=[row(t,a,b,op) for t in tr for a,b in pairs if (a,b)!=hold for op in ("LN","RN","LX","RX")]
    def retention(tags):return [[row(t,a,b,op) for t in tags for a,b in pairs] for op in ("L","R")]
    tests=retention(te)+[[row(t,*hold,op) for t in te for op in ("LN","RN","LX","RX")],
                         [row(t,a,b,op) for t in te for a,b in pairs for op in ("LXN","RXN")]]
    return old,replay,new,retention(qual),tests

def run():
    start=time.monotonic()
    def guard():
        if time.monotonic()-start>420:raise TimeoutError("bounded experiment")
    report=dict(scope="native_topology_fresh_retention",promotion=False,warm=WARM,steps=STEPS,seeds=[])
    for seed in SEEDS:
        m,tok,_=synthetic(seed)
        old,replay,new,qual,tests=panels(tok,seed)
        rng=random.Random(seed+300)
        opt=torch.optim.AdamW(m.parameters(),lr=.003,foreach=False,fused=False)
        for i in range(WARM):
            guard()
            rows=[rng.choice(pool) for domain in old for pool in domain]
            x,y=batch(tok,rows)
            m.train();opt.zero_grad(set_to_none=True)
            m(x,labels=y)["loss"].backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.,foreach=False);opt.step()
        q=[score(m,tok,r) for r in qual]
        rec=dict(seed=seed,qualification=[sum(x) for x in q],qualification_n=[len(x) for x in q],arms={})
        report["seeds"].append(rec)
        if seed==59:
            legacy=old_panels(tok,seed)[2][:2]
            rec["old_diagnostic_panel"]=[sum(score(m,tok,r)) for r in legacy]
            rec["status"]="REMEDIATION_DIAGNOSTIC_ONLY"
            continue
        if not all(all(x) for x in q):
            rec["status"]="HOLD_QUALIFICATION_FAILED";continue
        state=copy.deepcopy(m.state_dict())
        draws=[(rng.sample(new,4),rng.sample(replay[0],2),rng.sample(replay[1],2)) for _ in range(STEPS)]
        base=[score(m,tok,r) for r in tests]
        rec["parent"]=[sum(x) for x in base];rec["n"]=[len(x) for x in base]
        skips=[];outputs={}
        for mode in ("control","project","matched_skip"):
            m.load_state_dict(state,strict=True)
            opt=torch.optim.AdamW(m.parameters(),lr=.001,foreach=False,fused=False)
            stats=Counter();tic=time.monotonic();m.train()
            for i,draw in enumerate(draws):
                guard()
                info=step(m,opt,[batch(tok,r) for r in draw],mode,skip=mode=="matched_skip" and skips[i])
                if mode=="project":skips.append(bool(info["skipped"]))
                stats.update(info)
            outputs[mode]=[score(m,tok,r) for r in tests]
            got=outputs[mode]
            def paired(ref):return [dict(wins=sum(b and not a for a,b in zip(x,y)),losses=sum(a and not b for a,b in zip(x,y))) for x,y in zip(ref,got)]
            rec["arms"][mode]=dict(correct=[sum(x) for x in got],vs_parent=paired(base),vs_control=paired(outputs["control"]),
                stats=dict(stats),seconds=time.monotonic()-tic)
        a,b=outputs["matched_skip"],outputs["project"]
        rec["project_vs_matched_skip"]=[dict(wins=sum(y and not x for x,y in zip(r,s)),losses=sum(x and not y for x,y in zip(r,s))) for r,s in zip(a,b)]
        rec["status"]="COMPLETE"
    report["peak_process_rss_bytes"]=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
    return report
