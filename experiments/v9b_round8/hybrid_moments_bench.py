"""Public synthetic benchmark of exact hybrid moment storage, not a private model test."""
import argparse,hashlib,json,os,resource,subprocess,sys,tempfile,time
from pathlib import Path

def worker(mode,seed,scale):
    from experiments.v9b_engine.resources import enter
    host=enter(threads=4,limit=8*1024**3)
    import torch
    from experiments.v9b_engine.optimizer import Adam
    from experiments.v9b_engine.workload import tensors
    from experiments.v9b_round8.hybrid_moments import HybridAdam,choose_hot,pair_hash
    torch.set_num_threads(4);torch.manual_seed(seed)
    # Mixed-size tensors approximate heterogeneous optimizer regions; no private model.
    shapes=[(2048*scale,1024),(1024*scale,1024),(512*scale,1024),(256*scale,1024),(64*scale,1024),(8*scale,1024),(1024,),(64,)]
    m=torch.nn.ParameterList([torch.nn.Parameter(torch.randn(s)) for s in shapes])
    assert choose_hot({"a":8,"b":4,"c":4},12)==(("a","b"),12)
    cap=0 if mode=="paged" else 16*1024**2*scale
    with tempfile.TemporaryDirectory() as tmp:
        opt=Adam(m,3e-4,storage="paged",scratch=tmp) if mode=="paged" else HybridAdam(m,3e-4,scratch=tmp,cap_bytes=cap)
        proofs=[];times=[]
        try:
            for step in range(4):
                for p in m:p.grad=torch.randn_like(p)
                norm=float(torch.nn.utils.clip_grad_norm_(list(m.parameters()),1.,foreach=False,error_if_nonfinite=True))
                t=time.monotonic()
                changed=opt.step(list(opt.params),audit=True)
                times.append(time.monotonic()-t)
                proofs.append(dict(norm=norm,weights=tensors(m.state_dict().items()),moments=tensors(opt.items()),clocks=dict(opt.count),changed=changed,rng=tensors([("rng",torch.random.get_rng_state())])))
            details=opt.report() if mode=="hybrid" else dict(resident_bytes=0)
            assert all(v==4 for v in opt.count.values())
            if mode=="hybrid":
                assert 0<details["resident_bytes"]<=cap and details["hot_reads"]>0
                name=sorted(opt.hot)[0];a,b=opt.moments[name];a.flatten()[0]+=1
                try:opt.read(name)
                except ValueError:pass
                else:raise AssertionError("corrupted resident moment accepted")
            allocated=os.fstat(opt.file.fileno()).st_blocks*512
            print(json.dumps(dict(mode=mode,seed=seed,scale=scale,proofs=proofs,times=times,peak_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,allocated_scratch=allocated,details=details,host=host),default=str),flush=True)
        finally:opt.close()
def main():
    p=argparse.ArgumentParser();p.add_argument("--worker",choices=["paged","hybrid"]);p.add_argument("--seed",type=int,default=13);p.add_argument("--scale",type=int,default=1)
    a=p.parse_args()
    if a.worker:worker(a.worker,a.seed,a.scale);return
    results=[]
    for seed,scale in [(13,1),(47,2)]:
        modes=["paged","hybrid"] if seed==13 else ["hybrid","paged"]
        arms={}
        for mode in modes:
            result=subprocess.run([sys.executable,"-m","experiments.v9b_round8.hybrid_moments_bench","--worker",mode,"--seed",str(seed),"--scale",str(scale)],capture_output=True,text=True,check=True,timeout=120)
            arms[mode]=json.loads(result.stdout.strip().splitlines()[-1])
        assert arms["paged"]["proofs"]==arms["hybrid"]["proofs"],"numerical parity"
        for row in arms.values():row.pop("proofs")
        results.append(dict(seed=seed,scale=scale,exact=True,arms=arms))
    print("HYBRID_MOMENTS_JSON "+json.dumps(results,sort_keys=True),flush=True)
if __name__=="__main__":main()
