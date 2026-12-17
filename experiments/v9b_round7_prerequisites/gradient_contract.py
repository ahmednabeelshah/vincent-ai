import os,json,time,tempfile
from experiments.v9b_engine.resources import enter,require,memory
require(os.getenv("GITHUB_ACTIONS")=="true" and os.getenv("VINCENT_CPU_PROFILE")=="github-public","public CI")
admission=enter(threads=2,limit=4*1024**3)
import torch
from .gradient import gradient_report,UpdateMeter
from experiments.v9b_round5.fixture import synthetic
from experiments.v9b_round5.learning import objective,ARMS
from experiments.v9b_engine.optimizer import Adam
from experiments.v9b_engine.workload import tensors
from experiments.v9b_round7_foundation_next.rates import RATES

def run(seed,rate,telemetry):
    m,tok,rows=synthetic(seed,.03)
    params=dict(m.named_parameters())
    # Only numerical engineering on fresh random fixture; not a learning screen.
    row=rows.current[0];m.zero_grad(set_to_none=True)
    loss,ce=objective(m,row,ARMS["control"],row.phase,(0,1,2),reference=True);loss.backward()
    raw=tensors((n,p.grad) for n,p in params.items())
    report=gradient_report(params) if telemetry else {}
    require(tensors((n,p.grad) for n,p in params.items())==raw,"telemetry mutated gradient")
    norm=torch.nn.utils.clip_grad_norm_(list(params.values()),1.,foreach=False,error_if_nonfinite=True)
    if telemetry:
        require(abs(sum(a["norm"]**2 for a in report.values())**.5-float(norm))<1e-5*max(1.,float(norm)),"norm parity")
    with tempfile.TemporaryDirectory() as tmp:
        opt=Adam(m,rate,storage="paged",scratch=tmp)
        name="lm_head.weight";p=params[name]
        meter=UpdateMeter()
        if telemetry:meter.begin(name,p)
        try:opt.step(list(params));mom=tensors(opt.items())
        finally:opt.close()
        update=meter.finish(name,p) if telemetry else {}
    return dict(state=tensors(m.state_dict().items()),mom=mom,raw=raw,loss=float(loss.detach()),norm=float(norm)),dict(groups=report,update=update)
if __name__=="__main__":
    t=time.monotonic();out=[]
    for rate in RATES:
        a,_=run(1049,rate,False);b,r=run(1049,rate,True)
        require(a==b and r["update"]["changed"]>0,"telemetry parity")
        out.append(dict(rate=rate,exact=True,**r))
    p=torch.nn.Parameter(torch.ones(3));p.grad=torch.tensor([1.,2.,float("nan")])
    try:gradient_report({"embed.weight":p})
    except ValueError:pass
    else:raise AssertionError("nonfinite accepted")
    print("R7_PREREQ_GRAD "+json.dumps(dict(rates=out,admission=admission,seconds=time.monotonic()-t,peak_rss=memory()["peak_rss"],actual_model=False),allow_nan=False),flush=True)
