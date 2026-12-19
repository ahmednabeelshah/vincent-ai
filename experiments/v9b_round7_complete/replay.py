"""New hypothesis: retain parent answer distributions using training-only mastered replay.
Matched replay weighting control, no gradient projection and no private data."""
import copy,random,time,resource
from collections import Counter
import torch
import torch.nn.functional as F
from experiments.v9b_round5.fixture import synthetic
from experiments.v9b_round7_native.screen import batch
from experiments.v9b_round7_learning.retention_screen import score
from experiments.v9b_round7_revision.retention import panels

SEEDS=(137,148,159)
WARM=160
STEPS=30

def ce(logits,y):
    return F.cross_entropy(logits[:,:-1].reshape(-1,logits.shape[-1]),y[:,1:].reshape(-1),ignore_index=-100)

def run():
    begin=time.monotonic()
    def guard():
        if time.monotonic()-begin>420:raise TimeoutError("bounded")
    report=dict(scope="native_topology_temperature_margin_distillation",promotion=False,seeds=[],warm=WARM,steps=STEPS)
    for seed in SEEDS:
        m,tok,_=synthetic(seed)
        old,replay,new,qual,tests=panels(tok,seed)
        rng=random.Random(seed+300)
        opt=torch.optim.AdamW(m.parameters(),lr=.003,foreach=False,fused=False)
        for _ in range(WARM):
            guard();m.train();x,y=batch(tok,[rng.choice(pool) for domain in old for pool in domain])
            opt.zero_grad(set_to_none=True);m(x,labels=y)["loss"].backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(),1.,foreach=False,error_if_nonfinite=True);opt.step()
        q=[score(m,tok,r) for r in qual]
        rec=dict(seed=seed,qualification=[sum(x) for x in q],qualification_n=[len(x) for x in q],arms={})
        report["seeds"].append(rec)
        if not all(all(x) for x in q):rec["status"]="HOLD_QUALIFICATION_FAILED";continue
        # Retain only replay examples on which the frozen parent actually
        # produces a correct full answer; this filter is training-only and
        # shared by all arms. No final evaluation prompts enter the cache.
        pool=[[r for r,ok in zip(domain,score(m,tok,domain)) if ok] for domain in replay]
        rec["replay_mastered"]=[len(x) for x in pool]
        if min(map(len,pool))<2:rec["status"]="HOLD_REPLAY_EMPTY";continue
        draws=[(rng.sample(new,4),rng.sample(pool[0],2)+rng.sample(pool[1],2)) for _ in range(STEPS)]
        base=[score(m,tok,r) for r in tests];rec["parent"]=[sum(x) for x in base];rec["n"]=[len(x) for x in base]
        state=copy.deepcopy(m.state_dict())
        # Cache teacher log probabilities at supervised next-token positions only.
        # No gradients or target leakage from any dev panel.
        prepared=[]
        m.eval()
        with torch.no_grad():
            for cur,rep in draws:
                guard();x,y=batch(tok,cur);a,b=batch(tok,rep)
                mask=b[:,1:].ne(-100)
                teacher=m(a)["logits"][:,:-1][mask].detach()
                prepared.append((x,y,a,b,mask,teacher))
        outputs={}
        for mode in ("control","weighted_replay","temperature","margin"):
            m.load_state_dict(state,strict=True);m.train()
            opt=torch.optim.AdamW(m.parameters(),lr=.001,foreach=False,fused=False)
            stats=Counter();tic=time.monotonic()
            for x,y,a,b,mask,teacher in prepared:
                guard();opt.zero_grad(set_to_none=True)
                cz=m(x)["logits"];rz=m(a)["logits"]
                lc,lr=ce(cz,y),ce(rz,b)
                student=rz[:,:-1][mask]
                kl=16*F.kl_div(F.log_softmax(student/4,dim=-1),F.log_softmax(teacher/4,dim=-1),log_target=True,reduction="batchmean")
                truth=b[:,1:][mask]
                foil=teacher.masked_fill(F.one_hot(truth,teacher.shape[-1]).bool(),-torch.inf).argmax(-1)
                ix=torch.arange(len(truth))
                old_gap=teacher[ix,truth]-teacher[ix,foil]
                new_gap=student[ix,truth]-student[ix,foil]
                hinge=F.relu(old_gap-new_gap).mean()
                # Matched row exposure, baseline per-domain mean. Weighted CE
                # controls for extra replay emphasis; KL coefficient fixed.
                loss=(lc+lr)/2
                if mode=="weighted_replay":loss=loss+.5*lr
                elif mode in ("temperature","margin"):loss=loss+.5*kl
                if mode=="margin":loss=loss+.1*hinge
                if not torch.isfinite(loss):raise ValueError("loss")
                loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.,foreach=False,error_if_nonfinite=True);opt.step()
                stats.update(dict(current_ce=float(lc.detach()),replay_ce=float(lr.detach()),replay_kl=float(kl.detach()),margin_penalty=float(hinge.detach())))
            got=[score(m,tok,r) for r in tests];outputs[mode]=got
            def paired(ref):return [dict(wins=sum(b and not a for a,b in zip(x,y)),losses=sum(a and not b for a,b in zip(x,y))) for x,y in zip(ref,got)]
            rec["arms"][mode]=dict(correct=[sum(x) for x in got],vs_parent=paired(base),vs_control=paired(outputs["control"]),stats=dict(stats),seconds=time.monotonic()-tic)
            if mode in ("temperature","margin"):rec["arms"][mode]["vs_weighted"]=paired(outputs["weighted_replay"])
        rec["status"]="COMPLETE"
    report["peak_process_rss_bytes"]=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
    return report
