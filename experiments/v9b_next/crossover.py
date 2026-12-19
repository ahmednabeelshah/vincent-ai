"""Counterbalanced thread repeats on immutable tensors. Never attach a head to Vincent."""
from .common import cpu, check, digest, save, SEEDS
from .features import train_arm, ARMS, schedule, hash_tensor
from .performance import peak, measure, decision, train_rows
from contextlib import nullcontext
from concurrent.futures import ThreadPoolExecutor
from statistics import median
from time import perf_counter
import torch
from .features import extract

def candidates(cap):
    return [(threads,1) for threads in (1,2,4) if threads<=cap]+([(1,3)] if cap>=3 else [])

def trial(setting,weight,arrays,plan,audit):
    threads,workers=setting
    torch.set_num_threads(threads)
    def task(name):
        check(torch.get_num_threads()==threads,"nested CPU threads")
        res,w=train_arm(name,weight,*arrays,plan,audit=audit)
        if audit:
            # Whole input readback for the tensor workload in addition to the graph decoding probe.
            res["tokens"]=hash_tensor(torch.nn.functional.linear(arrays[1][0],w).argmax(1))
        return res
    with ThreadPoolExecutor(workers) if workers>1 else nullcontext(None) as pool:
        return list(pool.map(task,ARMS)) if pool else list(map(task,ARMS))

def exact_setting(results):
    valid=[s for s,r in results.items() if r["exact"] and r["local_screen"]=="PASS"
           and min(r["per_seed_speedup"])>1.]
    return min(valid,key=lambda s:results[s]["warm"]) if valid else "1x1"

def compare(weight,arrays,cap):
    settings=candidates(cap)
    reports={s:dict(seconds=[],proofs=[],exact=True) for s in settings}
    source=[hash_tensor(x) for x in (weight,*arrays[0],*arrays[1])]
    # Untimed warm-up before measuring in different orders.
    for i,seed in enumerate(SEEDS):
        plan=schedule(*arrays,seed)
        proof=trial((1,1),weight,arrays,plan,True)
        ref=trial((1,1),weight,arrays,plan,False)
        for s in settings:
            candidate=trial(s,weight,arrays,plan,True)
            reports[s]["exact"] &= candidate==proof
            reports[s]["proofs"].append(digest(candidate))
        for rep in range(4):
            # Rotate so every setting occupies every position when four are available.
            shift=(rep+i+1)%len(settings)
            for s in settings[shift:]+settings[:shift]:
                dt,result=measure(lambda:trial(s,weight,arrays,plan,False))
                reports[s]["seconds"].append(dt)
                reports[s]["exact"] &= result==ref
    check(source==[hash_tensor(x) for x in (weight,*arrays[0],*arrays[1])],"source changed")
    torch.set_num_threads(1)
    base=reports[1,1]["seconds"]
    out={}
    for (threads,workers),r in reports.items():
        samples=r["seconds"]
        rates=[median(base[i:i+4])/median(samples[i:i+4]) for i in range(0,12,4)]
        out[f"{threads}x{workers}"]=dict(**r,warm=median(samples),per_seed_speedup=rates)
        out[f"{threads}x{workers}"].update(decision(r["exact"],median(base),median(samples),sum(base),sum(samples)))
    return dict(settings=out,scope_only=exact_setting(out),trials=12,shape=list(weight.shape),
                includes_worker_creation=True,seed_order=SEEDS)

def run():
    start=perf_counter()
    cap=cpu()
    from test_native import fixture
    model,tok=fixture(torch,127)
    ref=tuple(extract(model,tok,b,False) for b in train_rows(tok))
    small=compare(model.lm_head.weight.detach(),ref,cap)
    gen=torch.Generator().manual_seed(261220)
    w=torch.randn((1024,128),generator=gen)/128**.5
    data=tuple((torch.randn(512,128,generator=gen),torch.randint(1024,(512,),generator=gen))
               for _ in range(2))
    large=compare(w,data,cap)
    return dict(small=small,representative=large,peak_kib=peak(),elapsed=perf_counter()-start,
                optimizer_steps_per_arm=64,arms=ARMS,actual_v9b=False,promotion=False)

if __name__=="__main__":
    r=run()
    save("crossover.json",r)
    print(r["elapsed"],r["small"]["scope_only"],r["representative"]["scope_only"])
