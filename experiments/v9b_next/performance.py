"""Local throughput probes only. No scheduled runs or checkpoint writes."""
from time import perf_counter
START=perf_counter()
from .common import BASE, check, frozen, cpu, save, digest
from .features import ARMS, FrozenFeatures, train_arm, replay_decode, hash_tensor, schedule, extract
from .panels import panels, prompt
from concurrent.futures import ThreadPoolExecutor
from statistics import median
from contextlib import nullcontext
import gc, os, resource, sys
import numpy as np
import torch
from threadpoolctl import threadpool_info
from experiments.v9b_r3.cpu_runtime import cache_budget

def peak():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss

def measure(fn):
    t=perf_counter()
    result=fn()
    return perf_counter()-t,result

def decision(parity, ref, candidate, ref_total, candidate_total):
    check(min(ref,candidate,ref_total,candidate_total)>0,"invalid duration")
    gain=ref/candidate
    total=ref_total/candidate_total
    return dict(exact=parity,warm_speedup=gain,total_speedup=total,
                local_screen="PASS" if parity and min(gain,total)>=1.1 else
                ("REJECT_SPEED" if parity else "REJECT_PARITY"), applied_to_parent=False)

def train_rows(tok):
    rows=panels()["cal"]
    encoded=[tok.encode_chat([dict(role="user",content=prompt(r)),
                              dict(role="assistant",content="ANSWER: "+r["answer"])],
                             max_length=512) for r in rows]
    check(len(encoded)==64 and all(encoded),"row coverage")
    return encoded[:32],encoded[32:]

def feature_probe(model,tok,sets):
    key="development-only:"+digest([r["input_ids"] for rows in sets for r in rows])
    def raw(bypass):
        return tuple(extract(model,tok,rows,bypass) for rows in sets)
    def signature(pair):
        return [hash_tensor(t) for group in pair for t in group]
    def warm_read():
        return tuple(c.read(model,tok,rows,key) for rows,c in zip(sets,caches))
    def populate():
        return tuple(c.populate(model,tok,rows,key) for rows,c in zip(sets,caches))
    caches=[FrozenFeatures(4*1024**2) for rows in sets]
    cold,ref=measure(lambda:raw(False))
    truth=signature(ref)
    build,computed=measure(populate)
    check(signature(computed)==truth,"cold cache parity")
    stats={}; records={}
    for tag,fn in [("projected",lambda:raw(False)),("bypass",lambda:raw(True)),("verified_hit",warm_read)]:
        seconds=[]; exact=True
        for _ in range(5):
            dt,out=measure(fn)
            exact &= signature(out)==truth
            seconds.append(dt)
        stats[tag]=dict(seconds=seconds,warm=median(seconds),exact=exact)
    # A repeat is a distinct extraction pass from an independently requested arm.
    # The original training loop already shares its features across the three arms.
    baseline=stats["projected"]["warm"]
    for tag in ("bypass","verified_hit"):
        stat=stats[tag]
        overhead=build if tag=="verified_hit" else 0.
        records[tag]=decision(stat["exact"],baseline,stat["warm"],baseline*5,overhead+stat["warm"]*5)
    for c in caches:
        c.clear()
    return dict(cold_reference=cold,cache_build_with_parity=build,samples=stats,
                reuse_decision=records,scope="five repeat requests on unchanged data",
                payload_bytes=sum(t.numel()*t.element_size() for pair in ref for t in pair),
                supervised_tokens=[len(y) for x,y in ref],digests=truth),ref

def run_training(model,tok,pair,cap):
    weight=model.lm_head.weight.detach()
    fit,rep=pair
    plan=schedule(fit,rep)
    checks=[prompt(r) for r in panels()["A"][::16]]
    def execute(pool,audit=False):
        def task(arm):
            return train_arm(arm,weight,fit,rep,plan,audit=audit)
        return list(pool.map(task,ARMS)) if pool else list(map(task,ARMS))
    timings={}; settings=[(n,1) for n in (1,2,4) if n<=cap]
    if cap>=3:
        settings.append((1,3))
    for threads,workers in settings:
        label=f"threads{threads}_workers{workers}"
        torch.set_num_threads(threads)
        setup=perf_counter()
        with ThreadPoolExecutor(workers) if workers>1 else nullcontext(None) as pool:
            cold=execute(pool)
            first=perf_counter()-setup
            trials=[]; all_repeats=True
            for _ in range(3):
                dt,output=measure(lambda:execute(pool))
                trials.append(dt)
                all_repeats &= [r for r,w in output]==[r for r,w in cold]
            trajectory=execute(pool,True)
            actual=[dict(r,decode=replay_decode(model,tok,w,checks)) for r,w in trajectory]
            all_repeats &= all({**row,"trajectory":None}==cold[i][0] for i,(row,w) in enumerate(trajectory))
            if threads==workers==1:
                reference=actual
                ref_warm=median(trials)
                ref_total=first+sum(trials)
            parity=bool(all_repeats and reference==actual)
            stats=decision(parity,ref_warm,median(trials),ref_total,first+sum(trials))
            timings[label]=dict(cold=first,warm=median(trials),repeats=trials,proof=actual,**stats)
    torch.set_num_threads(1)
    # This only chooses an exact software setting for an identical local fixture.
    choices=[k for k,v in timings.items() if v["local_screen"]=="PASS"]
    local=min(choices,key=lambda k:timings[k]["warm"]) if choices else "threads1_workers1"
    return dict(timings=timings,fixture_setting=local,steps_per_arm=64,examples_per_step=[128,128],
                shape=list(weight.shape),arms=list(ARMS),seed=261220,updates_per_repeat=192,
                audit="every gradient, loss, AdamW moments, update, final weights and four token sequences per arm")

def kernel_probe(cap):
    """Time one fresh compilation per backend, include imports and cold build. Compare tied logits."""
    workers=min(cap,4)
    torch.set_num_threads(workers)
    def eager(x,t):
        return (x>x.gather(1,t[:,None])).sum(1)+1
    def numpy_rank(x,t):
        a=x.numpy(); indices=t.numpy()
        return torch.from_numpy(np.count_nonzero(a>a[np.arange(len(t)),indices,None],axis=1)+1)
    def jit(parallel):
        import numba
        numba.set_num_threads(min(workers,numba.config.NUMBA_NUM_THREADS))
        @numba.njit(fastmath=False,parallel=parallel)
        def rank(x,t):
            out=np.empty(len(t),dtype=np.int64)
            for i in numba.prange(len(t)):
                n=1
                threshold=x[i,t[i]]
                for k in range(x.shape[1]):
                    n+=x[i,k]>threshold
                out[i]=n
            return out
        return lambda x,t:torch.from_numpy(rank(x.numpy(),t.numpy()))
    gen=torch.Generator().manual_seed(261220)
    cases=[(torch.randint(-5,6,(m,n),generator=gen).float(),torch.randint(n,(m,),generator=gen))
           for m,n in ((128,1024),(3,8),(7,17),(1,2))]
    x,t=cases[0]
    targets=[eager(*inputs) for inputs in cases]
    methods={"eager":lambda:eager,"numpy":lambda:numpy_rank,"numba":lambda:jit(False),
             "prange":lambda:jit(True),"torchscript":lambda:torch.jit.trace(eager,(x,t)),
             "inductor":lambda:torch.compile(eager,backend="inductor",fullgraph=True,dynamic=True)}
    reports={}
    for name,build in methods.items():
        try:
            started=perf_counter()
            fn=build()
            observed=fn(x,t)
            first=perf_counter()-started
            check(torch.equal(observed,targets[0]),"cold rank drift")
            trials=[]
            for _ in range(5):
                t0=perf_counter()
                for j in range(140):
                    observed=fn(x,t)
                trials.append((perf_counter()-t0)/140)
                check(torch.equal(observed,targets[0]),"warm rank drift")
            # Shape audit kept separate. Dynamic recompilation is not charged to a fixed shape.
            audit=perf_counter()
            check(all(torch.equal(fn(*a),b) for a,b in zip(cases,targets)),"shape drift")
            extra=perf_counter()-audit
            if name=="eager":
                ref=median(trials)
                gross=first+sum(trials)*140
            reports[name]=dict(first=first,median_seconds=median(trials),trials=trials,
                               other_shape_seconds=extra,peak_kib=peak(),
                               **decision(True,ref,median(trials),gross,first+sum(trials)*140))
        except Exception as e:
            if name=="eager":
                raise
            reports[name]=dict(local_screen="REJECT_ERROR",reason=type(e).__name__)
    torch.set_num_threads(1)
    return reports

def run():
    cap=cpu()
    from test_native import fixture
    setup=perf_counter()-START
    build,(model,tok)=measure(lambda:fixture(torch,127))
    stamp=frozen(model)
    sets=train_rows(tok)
    feature,arrays=feature_probe(model,tok,sets)
    training=run_training(model,tok,arrays,cap)
    check(stamp==frozen(model),"mutated model")
    before=peak()
    ranks=kernel_probe(cap)
    return dict(base=BASE,source="R3 existing CPU fixture, no private weights",native=False,
                applied=False,setup_s=setup,fixture_init_s=build,python=sys.version.split()[0],
                torch=str(torch.__version__),numpy=np.__version__,affinity=len(os.sched_getaffinity(0)),
                thread_cap=cap,onednn=torch.backends.mkldnn.is_available(),
                libraries=[(x["internal_api"],x["num_threads"]) for x in threadpool_info()],
                memory_budget_for_weight_cache=cache_budget(),peak_before_jit_kib=before,peak_kib=peak(),
                features=feature,training=training,ranks=ranks,total_wall_s=perf_counter()-START)

if __name__=="__main__":
    result=run()
    save("performance.json",result)
    print(result["total_wall_s"],result["training"]["fixture_setting"],
          {k:v["local_screen"] for k,v in result["ranks"].items()})
