"""Bounded public-only compatibility test of exact R8 cache + R7 paged Adam.
No actual private data or quality claim.
"""
import os,time,json,tempfile
from experiments.v9b_engine.resources import require,enter,memory
require(os.getenv("GITHUB_ACTIONS")=="true" and os.getenv("VINCENT_CPU_PROFILE")=="github-public","public hosted only")
admission=enter(threads=2,limit=4*1024**3)
import torch
from experiments.v9b_round5.fixture import synthetic
from experiments.v9b_round5.learning import objective,ARMS
from experiments.v9b_engine.optimizer import Adam
from experiments.v9b_engine.workload import tensors
from experiments.v9b_round8.engine import weights,Plan
from vincent.neural_fusion.paired_checkpoint_eval import batch_greedy
from .rates import schedule

def run(seed,cap):
    m,tok,rows=synthetic(seed,.03)
    report={}
    params=dict(m.named_parameters());start=time.monotonic()
    proof=[]
    frozen=tensors(m.named_buffers())
    with tempfile.TemporaryDirectory() as tmp,weights(m,Plan(cache_bytes=cap),report,512*1024**2):
        opt=Adam(m,1e-4,storage="paged",scratch=tmp)
        try:
            for i,lr in enumerate(schedule(1e-4)[:3]):
                opt.lr=lr;m.train();m.zero_grad(set_to_none=True)
                row=rows.current[i]
                loss,ce=objective(m,row,ARMS["control"],i+row.phase,(0,1,2),reference=True)
                require(torch.isfinite(loss),"finite loss")
                loss.backward()
                raw=tensors((n,p.grad) for n,p in params.items())
                norm=torch.nn.utils.clip_grad_norm_(list(params.values()),1.,foreach=False,error_if_nonfinite=True)
                clipped=tensors((n,p.grad) for n,p in params.items())
                opt.step(list(params))
                require(tensors(m.named_buffers())==frozen,"buffer drift")
                proof.append(dict(loss=float(loss.detach()),ce=float(ce),norm=float(norm),
                    raw=raw,clipped=clipped,weights=tensors(m.state_dict().items()),
                    moments=tensors(opt.items()),rng=tensors([("rng",torch.random.get_rng_state())]),
                    counts=sorted(opt.count.values())))
            with torch.no_grad():
                out=batch_greedy(m.eval(),tok,["2+3?","A1B0?","Toy test."],batch_size=3,max_new_tokens=8)
        finally:opt.close()
    return proof,out,dict(seconds=time.monotonic()-start,weights=report["weights"])
if __name__=="__main__":
    results=[]
    for seed in (943,957):
        a,b,c=run(seed,0);x,y,z=run(seed,64*1024**2)
        require(a==x and b==y,"exact paged trajectory or generation drift")
        require(z["weights"]["hits"]>0,"cache path not exercised")
        results.append(dict(seed=seed,steps=len(a),exact_generations=len(b),exact=True,reference=c,cached=z))
    print("R7_R8_COMPAT "+json.dumps(dict(results=results,admission=admission,peak_rss=memory()["peak_rss"],actual_model=False,promotion_allowed=False),allow_nan=False),flush=True)
