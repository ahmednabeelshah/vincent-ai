"""Bounded CPU microbenchmark for unified tensor-delta preprocessing.
Synthetic inputs only; not evidence of model quality or full training speed.
"""
import json,os,time,statistics
from concurrent.futures import ThreadPoolExecutor

def run():
    import numpy as np
    from numba import njit
    n=1_048_576
    rng=np.random.default_rng(37)
    base=rng.normal(size=n).astype(np.float32)
    a=base.copy();b=base.copy()
    a[::7]+=np.float32(.125);b[::11]-=np.float32(.25)
    # Explicit fixed FP32 operations, not fastmath or precision reduction.
    def vectorized(x,y,z):
        return x+((y-x)*np.float32(.25)+(z-x)*np.float32(.75))
    @njit(fastmath=False,nogil=True)
    def jit(x,y,z):
        out=np.empty_like(x)
        for i in range(x.size):
            out[i]=x[i]+((y[i]-x[i])*np.float32(.25)+(z[i]-x[i])*np.float32(.75))
        return out
    expected=vectorized(base,a,b)
    t=time.perf_counter();compiled=jit(base,a,b);compile_seconds=time.perf_counter()-t
    def parity(out):
        return bool(np.array_equal(out.view(np.uint32),expected.view(np.uint32)))
    def measure(fn):
        samples=[];valid=True
        for _ in range(5):
            t=time.perf_counter();out=fn();samples.append(time.perf_counter()-t)
            valid=valid and parity(out)
        return {"median_seconds":statistics.median(samples),"bitwise_parity":valid}
    results={"numpy":measure(lambda:vectorized(base,a,b)),"numba":measure(lambda:jit(base,a,b))}
    workers=min(4,os.cpu_count() or 1)
    parts=np.array_split(np.arange(n),workers)
    slices=[slice(int(p[0]),int(p[-1])+1) for p in parts]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results["numba_parallel"]=measure(lambda:np.concatenate(list(pool.map(lambda s:jit(base[s],a[s],b[s]),slices))))
    eligible={k:v for k,v in results.items() if v["bitwise_parity"]}
    if not eligible:raise RuntimeError("No verified backend")
    return {"status":"SYNTHETIC_CPU_MICROBENCHMARK","elements":n,"workers":workers,"numba_compile_and_first_call_seconds":compile_seconds,"first_call_parity":parity(compiled),"backends":results,"fastest_warm_backend":min(eligible,key=lambda k:eligible[k]["median_seconds"]),"cold_start_amortization_required":True,"model_training_performed":False,"gpu_benchmark_performed":False}
if __name__=="__main__":print(json.dumps(run(),indent=2))
