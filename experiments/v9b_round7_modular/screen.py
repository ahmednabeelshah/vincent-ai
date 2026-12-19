import copy,json,os,random,resource,time
from experiments.v9b_round5.hardware import start
from experiments.v9b_engine.resources import require,memory
def run():
    import torch
    from experiments.v9b_round5.fixture import synthetic
    from experiments.v9b_round7_native.screen import batch
    from experiments.v9b_round7_learning.retention_screen import score
    from experiments.v9b_round7_revision.retention import panels
    from experiments.v9b_round7_modular.adapter import Modular
    from experiments.v9b_engine.workload import tensors
    begin=time.monotonic()
    def guard():
        if time.monotonic()-begin>420:raise TimeoutError("fixture bound")
    def paired(a,b):
        return [dict(wins=sum(y and not x for x,y in zip(r,s)),losses=sum(x and not y for x,y in zip(r,s))) for r,s in zip(a,b)]
    report=dict(scope="native_fixture_parameter_isolation",seeds=[],warm=160,steps=40,actual_model=False,promotion=False)
    for seed in (211,222,233):
        guard()
        m,tok,_=synthetic(seed)
        old,replay,new,qual,tests=panels(tok,seed)
        rng=random.Random(seed+300)
        opt=torch.optim.AdamW(m.parameters(),lr=.003,foreach=False,fused=False)
        for _ in range(160):
            guard();m.train()
            x,y=batch(tok,[rng.choice(p) for d in old for p in d])
            opt.zero_grad(set_to_none=True)
            l=m(x,labels=y)["loss"];require(bool(torch.isfinite(l)),"finite warm")
            l.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.,foreach=False,error_if_nonfinite=True);opt.step()
        q=[score(m,tok,p) for p in qual]
        rec=dict(seed=seed,qualification=[sum(x) for x in q],qualification_n=[len(x) for x in q],arms={});report["seeds"].append(rec)
        if not all(all(x) for x in q):
            rec["status"]="HOLD_QUALIFICATION_FAILED";continue
        pools=[[r for r,ok in zip(d,score(m,tok,d)) if ok] for d in replay]
        if min(map(len,pools))<2:
            rec["status"]="HOLD_REPLAY_EMPTY";continue
        rec["replay_mastered"]=[len(p) for p in pools]
        draws=[rng.sample(new,4)+rng.sample(pools[0],2)+rng.sample(pools[1],2) for _ in range(40)]
        parent=[score(m,tok,p) for p in tests];rec["parent"]=[sum(p) for p in parent];rec["n"]=[len(p) for p in parent]
        frozen=tensors(m.state_dict().items())
        x0,_=batch(tok,draws[0])
        with torch.no_grad():base_logits=m.eval()(x0)["logits"].clone()
        outs={};parameter_count=None
        for mode in ("monolithic","parallel","sequential"):
            guard();torch.manual_seed(seed+600)
            a=Modular(copy.deepcopy(m),mode)
            pars=a.trainable();n=sum(p.numel() for p in pars)
            if parameter_count is None:parameter_count=n
            require(n==parameter_count,"matched trainable count")
            with torch.no_grad():
                require(torch.equal(a(x0)["logits"],base_logits),"zero init parity")
            require([score(a,tok,p) for p in tests]==parent,"zero init generated parity")
            opt=torch.optim.AdamW(pars,lr=.003,foreach=False,fused=False);tic=time.monotonic()
            for rows in draws:
                guard();a.train();x,y=batch(tok,rows);opt.zero_grad(set_to_none=True)
                l=a(x,labels=y)["loss"];require(bool(torch.isfinite(l)),"finite learning")
                l.backward();require(all(p.grad is not None and torch.isfinite(p.grad).all() for p in pars),"adapter gradients")
                torch.nn.utils.clip_grad_norm_(pars,1.,foreach=False,error_if_nonfinite=True);opt.step()
            require(tensors(a.parent.state_dict().items())==frozen,"parent mutation")
            require(len(a.parent.lm_head._forward_pre_hooks)==0,"hook leak")
            got=[score(a,tok,p) for p in tests];outs[mode]=got
            rec["arms"][mode]=dict(correct=[sum(p) for p in got],vs_parent=paired(parent,got),vs_monolithic=paired(outs["monolithic"],got),parameters=n,seconds=time.monotonic()-tic,zero_init_exact=True,parent_unchanged=True)
            if mode=="sequential":rec["arms"][mode]["vs_parallel"]=paired(outs["parallel"],got)
        rec["gate"]=all(all(v[j]["losses"]==0 for j in (0,1,3)) and v[2]["wins"]>v[2]["losses"] for v in (rec["arms"]["sequential"]["vs_parent"],rec["arms"]["sequential"]["vs_monolithic"],rec["arms"]["sequential"]["vs_parallel"]))
        rec["status"]="COMPLETE"
    report["gate"]=all(r.get("gate",False) for r in report["seeds"]) and len(report["seeds"])==3
    report["peak_process_rss_bytes"]=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
    return report
if __name__=="__main__":
    require(os.getenv("GITHUB_ACTIONS")=="true" and os.getenv("GITHUB_REF")=="refs/heads/research/round7-deep-neural-intelligence" and os.getenv("VINCENT_CPU_PROFILE")=="github-public","public fixture only")
    t=time.monotonic();print("R7MOD_HOST",json.dumps(start()),flush=True)
    print("R7MOD_RESULT",json.dumps(run(),allow_nan=False),flush=True)
    print("R7MOD_COST",json.dumps(dict(seconds=time.monotonic()-t,**memory())),flush=True)
