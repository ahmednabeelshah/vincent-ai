"""Public-only native fixture: structured relational consistency versus matched
unstructured consistency and ordinary replay. No private inputs."""
import copy,json,os,random,resource,time
from collections import defaultdict
from experiments.v9b_round5.hardware import start
from experiments.v9b_engine.resources import require,memory

def run():
    import torch
    import torch.nn.functional as F
    from experiments.v9b_round5.fixture import synthetic
    from experiments.v9b_round7_native.screen import batch
    from experiments.v9b_round7_learning.retention_screen import score
    from experiments.v9b_round7_revision.retention import panels
    begin=time.monotonic()
    def guard():
        if time.monotonic()-begin>420:raise TimeoutError("fixture bound")
    def ce(z,y):
        return F.cross_entropy(z[:,:-1].reshape(-1,z.shape[-1]),y[:,1:].reshape(-1),ignore_index=-100)
    def pair(a,b):
        return [dict(wins=sum(y and not x for x,y in zip(r,s)),losses=sum(x and not y for x,y in zip(r,s))) for r,s in zip(a,b)]
    result=dict(scope="native_fixture_relational_margin",seeds=[],warm=160,steps=30,promotion=False,actual_model=False)
    for seed in (173,184,195):
        guard()
        m,tok,_=synthetic(seed)
        old,replay,new,qual,tests=panels(tok,seed)
        rng=random.Random(seed+300)
        opt=torch.optim.AdamW(m.parameters(),lr=.003,foreach=False,fused=False)
        for _ in range(160):
            guard();m.train()
            x,y=batch(tok,[rng.choice(p) for d in old for p in d])
            opt.zero_grad(set_to_none=True)
            loss=m(x,labels=y)["loss"]
            require(bool(torch.isfinite(loss)),"warm finite")
            loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.,foreach=False,error_if_nonfinite=True);opt.step()
        q=[score(m,tok,p) for p in qual]
        rec=dict(seed=seed,qualification=[sum(x) for x in q],qualification_n=[len(x) for x in q],arms={})
        result["seeds"].append(rec)
        if not all(all(x) for x in q):
            rec["status"]="HOLD_QUALIFICATION_FAILED";continue
        pools=[[r for r,ok in zip(d,score(m,tok,d)) if ok] for d in replay]
        rec["replay_mastered"]=[len(p) for p in pools]
        if min(map(len,pools))<2:
            rec["status"]="HOLD_REPLAY_EMPTY";continue
        groups=defaultdict(list)
        for row in new:
            groups[row[0].rsplit(" ",1)[0]].append(row)
        require(all(len(g)==4 for g in groups.values()),"complete training-only groups")
        group_list=list(groups.values())
        training_prompts={r[0] for d in replay for r in d}|{r[0] for r in new}
        require(not training_prompts & {r[0] for p in qual+tests for r in p},"prompt overlap")
        # Answer tokens at first supervised prediction; verify binary token identities.
        token={}
        for r in new:
            enc=r[2];p=enc["prompt_tokens"];v=enc["labels"][p]
            require(v>=0 and tok.decode([v],skip_special_tokens=True).strip()==r[1],"answer token")
            require(token.setdefault(r[1],v)==v,"answer token identity")
        require(set(token)=={"A","B"} and token["A"]!=token["B"],"binary vocabulary")
        draws=[]
        for _ in range(30):
            g1,g2=rng.sample(group_list,2)
            cur=g1+g2
            rep=rng.sample(pools[0],2)+rng.sample(pools[1],2)
            x,y=batch(tok,cur);a,b=batch(tok,rep)
            pos=torch.tensor([r[2]["prompt_tokens"]-1 for r in cur])
            sign=torch.tensor([1. if r[1]=="A" else -1. for r in cur])
            # Fixed cross-group permutation, identical number of pairwise constraints.
            # Each shuffled group contains two cases from each original group.
            idx=torch.tensor([0,1,4,5,2,3,6,7])
            draws.append((x,y,a,b,pos,sign,idx))
        parent=[score(m,tok,p) for p in tests]
        rec["parent"]=[sum(x) for x in parent];rec["n"]=[len(p) for p in tests]
        state=copy.deepcopy(m.state_dict());outputs={}
        for mode in ("control","shuffled","relational"):
            guard();m.load_state_dict(state,strict=True);m.train()
            opt=torch.optim.AdamW(m.parameters(),lr=.001,foreach=False,fused=False)
            tic=time.monotonic();stats=dict(current_ce=0.,replay_ce=0.,relation=0.)
            for x,y,a,b,pos,sign,idx in draws:
                guard();opt.zero_grad(set_to_none=True)
                z=m(x)["logits"];r=m(a)["logits"];lc=ce(z,y);lr=ce(r,b)
                odds=(z[torch.arange(8),pos,token["A"]]-z[torch.arange(8),pos,token["B"]])*sign
                # Signed margins align certainty across related outputs without
                # changing labels or training on held operands or composed tasks.
                v=(odds[idx] if mode=="shuffled" else odds).reshape(2,4)
                ii,jj=torch.triu_indices(4,4,offset=1)
                rel=F.smooth_l1_loss(v[:,ii],v[:,jj])
                loss=(lc+lr)/2
                if mode!="control":loss=loss+.1*rel
                require(bool(torch.isfinite(loss)),"finite continuation")
                loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.,foreach=False,error_if_nonfinite=True);opt.step()
                stats["current_ce"]+=float(lc.detach());stats["replay_ce"]+=float(lr.detach());stats["relation"]+=float(rel.detach())
            got=[score(m,tok,p) for p in tests];outputs[mode]=got
            rec["arms"][mode]=dict(correct=[sum(x) for x in got],vs_parent=pair(parent,got),vs_control=pair(outputs["control"],got),stats=stats,seconds=time.monotonic()-tic)
            if mode=="relational":rec["arms"][mode]["vs_shuffled"]=pair(outputs["shuffled"],got)
        candidate=rec["arms"]["relational"]
        rec["gate"]=all(all(p["losses"]==0 for p in (v[0],v[1],v[3])) and v[2]["wins"]>v[2]["losses"] for v in (candidate["vs_parent"],candidate["vs_control"],candidate["vs_shuffled"]))
        rec["status"]="COMPLETE"
    result["gate"]=len(result["seeds"])==3 and all(s.get("gate",False) for s in result["seeds"])
    result["peak_process_rss_bytes"]=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
    return result

if __name__=="__main__":
    require(os.getenv("GITHUB_ACTIONS")=="true" and os.getenv("GITHUB_REF")=="refs/heads/research/round7-deep-neural-intelligence" and os.getenv("VINCENT_CPU_PROFILE")=="github-public","public fixture only")
    t=time.monotonic();print("R7REL_HOST",json.dumps(start()),flush=True)
    print("R7REL_RESULT",json.dumps(run(),allow_nan=False),flush=True)
    print("R7REL_COST",json.dumps(dict(seconds=time.monotonic()-t,**memory())),flush=True)
